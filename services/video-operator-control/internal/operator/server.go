// Package operator is the lightweight control-plane shell shared by the Video
// operator apps (0 GPU, 0 Kubernetes Role): unified task ledger for UI and MCP,
// MCP self-registered tools, desired_state stop gate, engine monitor proxy
// scoped to the app's own workloads, and the embedded two-tab dashboard.
package operator

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/tela"
	"io"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"strings"
	"time"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/dashboard"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/runtimeengine"
)

// ToolSpec declares one MCP tool owned by the operator.
type ToolSpec struct {
	TaskCancel  bool
	TaskRead    bool
	InputKinds  map[string]string
	Preflight   bool
	Name        string
	Description string
	InputSchema map[string]any
	// Normalize validates arguments and returns the canonical params and input artifact id.
	Normalize func(args map[string]any) (params map[string]any, inputArtifact string, err error)
}

// Profile is the per-operator manifest.
type Profile struct {
	Capabilities       func() any `json:"-"`
	ProjectScopedReads bool       `json:"-"`
	AppID              string     `json:"appId"`
	// AppVersion is the Market appVersion the embedded Studio declaration is
	// exported for (overridable at runtime with VF_APP_VERSION).
	AppVersion string `json:"appVersion"`
	// ServiceName is the Chart control-plane Service (Studio backend + MCP).
	ServiceName string            `json:"serviceName"`
	DisplayName string            `json:"displayName"`
	TaskPrefix  string            `json:"-"`
	MediaKind   string            `json:"mediaKind"`
	StatusTool  string            `json:"statusTool"`
	Tools       []ToolSpec        `json:"-"`
	Workloads   []engine.Workload `json:"workloads"`
	// ArtifactBase is the browser path prefix for project artifact content.
	ArtifactBase string `json:"artifactBase"`
}

// Service returns the control-plane Service name (default <appId>-control).
func (p Profile) Service() string {
	if p.ServiceName != "" {
		return p.ServiceName
	}
	return p.AppID + "-control"
}

// ToolNames lists the MCP tools served by tools/list (operator tools + status).
func (p Profile) ToolNames() []string {
	out := make([]string, 0, len(p.Tools)+1)
	for _, t := range p.Tools {
		out = append(out, t.Name)
	}
	return append(out, p.StatusTool, p.BudgetTool().Name)
}

// StatusToolDescription and StatusToolSchema describe the read-only status tool.
const StatusToolDescription = "Read one task of this operator."

func StatusToolSchema() map[string]any {
	return map[string]any{"type": "object", "properties": map[string]any{"task_id": map[string]any{"type": "string"}}, "required": []string{"task_id"}}
}

// Release returns the Studio publication identity of this profile.
func (p Profile) Release() dashboard.Release {
	return dashboard.Release{AppID: p.AppID, AppVersion: p.AppVersion, ServiceName: p.Service(), Tools: p.ToolNames()}
}

func (p Profile) tool(name string) (ToolSpec, bool) {
	for _, t := range p.Tools {
		if t.Name == name {
			return t, true
		}
	}
	return ToolSpec{}, false
}

func (p Profile) workload(name string) (engine.Workload, bool) {
	for _, w := range p.Workloads {
		if w.Name == name {
			return w, true
		}
	}
	return engine.Workload{}, false
}

// Executor runs a queued task to completion (lease, warm, engine calls).
type Executor interface {
	Execute(ctx context.Context, taskID string)
}

// FailureSnapshot summarizes the latest startup or execution failure observed for a workload.
type FailureSnapshot struct {
	Workload  string `json:"workload"`
	ErrorCode string `json:"error_code"`
	Message   string `json:"message"`
	Stage     string `json:"stage,omitempty"`
	Retryable bool   `json:"retryable"`
	FailedAt  string `json:"failed_at"`
}

// QueueSnapshot is the read-only scheduling view exposed via /api/v1/profile and submit notices.
type QueueSnapshot struct {
	Busy           bool                       `json:"busy"`
	ActiveTaskID   string                     `json:"active_task_id,omitempty"`
	ActiveRoute    string                     `json:"active_route,omitempty"`
	ActiveWorkload string                     `json:"active_workload,omitempty"`
	ActiveStage    string                     `json:"active_stage,omitempty"`
	InFlight       int                        `json:"in_flight"`
	RecentFailures map[string]FailureSnapshot `json:"recent_failures,omitempty"`
}

// RuntimeObserver is optionally implemented by Executor to expose queue and engine health context.
type RuntimeObserver interface {
	QueueSnapshot() QueueSnapshot
}

// WorkloadController implements the ▶ start / ■ scale-to-zero operations.
type WorkloadController interface {
	Start(ctx context.Context, workload string) error
	Stop(ctx context.Context, workload string) error
}

// ProjectVerifier checks caller project access against app-project before task creation.
type ProjectVerifier interface {
	VerifyProject(ctx context.Context, userID, orgID, projectID string) error
}

// ProjectInfo describes one project visible to the caller in Tela.
type ProjectInfo struct {
	ProjectID string `json:"projectId"`
	Name      string `json:"name"`
	Category  string `json:"category,omitempty"`
}

// ProjectLister lists projects readable by the caller.
type ProjectLister interface {
	ListProjects(ctx context.Context, userID, orgID string) ([]ProjectInfo, error)
}

// AppProjectVerifier calls app-project /internal/v1/project/open to enforce pre-admission ACL.
type AppProjectVerifier struct {
	BaseURL      string
	ServiceToken string
	Client       *http.Client
}

func NewAppProjectVerifierFromEnv(getenv func(string) string) *AppProjectVerifier {
	if getenv == nil {
		getenv = os.Getenv
	}
	baseURL := strings.TrimRight(strings.TrimSpace(getenv("VIDEO_PROJECT_SERVICE_URL")), "/")
	if baseURL == "" {
		return nil
	}
	tok := strings.TrimSpace(getenv("VIDEO_PROJECT_SERVICE_TOKEN"))
	tlsCfg := &tls.Config{MinVersion: tls.VersionTLS12, InsecureSkipVerify: true}
	if getenv("VF_APP_ID") == "video-minimax-h3-motion-transfer" {
		tlsCfg = &tls.Config{MinVersion: tls.VersionTLS12}
	}
	if caPEM := strings.TrimSpace(getenv("VIDEO_PROJECT_CA_PEM")); caPEM != "" {
		pool := x509.NewCertPool()
		if pool.AppendCertsFromPEM([]byte(caPEM)) {
			tlsCfg = &tls.Config{MinVersion: tls.VersionTLS12, RootCAs: pool}
		}
	}
	return &AppProjectVerifier{
		BaseURL:      baseURL,
		ServiceToken: tok,
		Client: &http.Client{
			Timeout:   15 * time.Second,
			Transport: &http.Transport{TLSClientConfig: tlsCfg},
		},
	}
}

func newRequestUUIDv7() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	ms := uint64(time.Now().UnixMilli())
	b[0] = byte(ms >> 40)
	b[1] = byte(ms >> 32)
	b[2] = byte(ms >> 24)
	b[3] = byte(ms >> 16)
	b[4] = byte(ms >> 8)
	b[5] = byte(ms)
	b[6] = (b[6] & 0x0f) | 0x70
	b[8] = (b[8] & 0x3f) | 0x80
	hx := hex.EncodeToString(b[:])
	return fmt.Sprintf("%s-%s-%s-%s-%s", hx[0:8], hx[8:12], hx[12:16], hx[16:20], hx[20:32])
}

func (v *AppProjectVerifier) VerifyProject(ctx context.Context, userID, orgID, projectID string) error {
	if v == nil || v.BaseURL == "" {
		return nil
	}
	body, _ := json.Marshal(map[string]any{"project_id": projectID})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, v.BaseURL+"/internal/v1/project/open", bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept-Encoding", "identity")
	req.Header.Set("X-User-Id", userID)
	req.Header.Set("X-Organization-Id", orgID)
	req.Header.Set("X-Request-Id", newRequestUUIDv7())
	if v.ServiceToken != "" {
		req.Header.Set("Authorization", "Bearer "+v.ServiceToken)
	}
	hc := v.Client
	if hc == nil {
		hc = &http.Client{Timeout: 15 * time.Second}
	}
	resp, err := hc.Do(req)
	if err != nil {
		return fmt.Errorf("PROJECT_UNAVAILABLE: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
		return errors.New("PERMISSION_DENIED: access denied for target project")
	}
	if resp.StatusCode == http.StatusNotFound {
		return errors.New("NOT_FOUND: target project does not exist")
	}
	if resp.StatusCode >= 400 {
		return fmt.Errorf("PROJECT_OPEN_FAILED: status %d", resp.StatusCode)
	}
	return nil
}

// ListProjects reads projects accessible to the caller via app-project /internal/v1/project/list.
func (v *AppProjectVerifier) ListProjects(ctx context.Context, userID, orgID string) ([]ProjectInfo, error) {
	if v == nil || v.BaseURL == "" {
		return nil, nil
	}
	hc := v.Client
	if hc == nil {
		hc = &http.Client{Timeout: 15 * time.Second}
	}
	items := make([]ProjectInfo, 0)
	seen := map[string]bool{}
	cursor := ""
	for page := 0; page < 20; page++ {
		payload := map[string]any{"limit": 100}
		if cursor != "" {
			payload["cursor"] = cursor
		}
		raw, _ := json.Marshal(payload)
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, v.BaseURL+"/internal/v1/project/list", bytes.NewReader(raw))
		if err != nil {
			return nil, err
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Accept-Encoding", "identity")
		req.Header.Set("X-User-Id", userID)
		req.Header.Set("X-Organization-Id", orgID)
		req.Header.Set("X-Request-Id", newRequestUUIDv7())
		if v.ServiceToken != "" {
			req.Header.Set("Authorization", "Bearer "+v.ServiceToken)
		}
		resp, err := hc.Do(req)
		if err != nil {
			return nil, fmt.Errorf("PROJECT_UNAVAILABLE: %v", err)
		}
		var pageData struct {
			Items []struct {
				ProjectID string `json:"project_id"`
				Name      string `json:"name"`
				Category  string `json:"category"`
			} `json:"items"`
			NextCursor string `json:"next_cursor"`
		}
		status := resp.StatusCode
		decErr := json.NewDecoder(io.LimitReader(resp.Body, 2<<20)).Decode(&pageData)
		resp.Body.Close()
		if status == http.StatusUnauthorized || status == http.StatusForbidden {
			return nil, errors.New("PERMISSION_DENIED: project list access denied")
		}
		if status < 200 || status >= 300 || decErr != nil {
			return nil, fmt.Errorf("PROJECT_UNAVAILABLE: project list status %d", status)
		}
		for _, item := range pageData.Items {
			id := strings.TrimSpace(item.ProjectID)
			if id == "" || seen[id] {
				continue
			}
			seen[id] = true
			name := strings.TrimSpace(item.Name)
			if name == "" {
				name = id
			}
			items = append(items, ProjectInfo{ProjectID: id, Name: name, Category: strings.TrimSpace(item.Category)})
		}
		next := strings.TrimSpace(pageData.NextCursor)
		if next == "" || next == cursor {
			break
		}
		cursor = next
	}
	return items, nil
}

// Server is the HTTP handler of one operator control plane.
type Server struct {
	uploads                 engine.TelaUploads
	VideoTransport          http.RoundTripper
	TelaValidationProject   string
	MotionValidationProject string
	Profile                 Profile
	Ledger                  TaskLedger
	Runtime                 runtimeengine.Client
	Exec                    Executor
	Controller              WorkloadController
	ProjectACL              ProjectVerifier

	VerifyTelaCache func(project, artifactID, kind string) (string, error)
	VerifyInput     func(project, artifactID, kind string) (string, error)
	ProbeTela       func(context.Context, string, string) (int, bool, error)
	ProbeMotion     func(context.Context, string, string) (map[string]any, error)
	IsStopped       func(ctx context.Context) bool
	// Async runs Execute in a goroutine (production); tests may run inline.
	Async bool
	// Studio serves /studio/* (declaration, asset index, assets). Its Token is
	// also accepted as the Bearer credential of Studio app.request calls.
	Studio *dashboard.Handler
}

type principal struct {
	UserID, OrgID, ProjectID string
	CanManage                bool
}

// principalOf trusts the in-cluster identity headers. A request carrying a
// Bearer credential must present the Studio dashboard token; Studio already
// filtered the declared rules by app:manage, so such calls may manage.
func (s *Server) principalOf(r *http.Request) (principal, bool) {
	bearer := false
	if present, ok := dashboard.BearerMatches(r, s.studioToken()); present {
		if !ok {
			return principal{}, false
		}
		bearer = true
	}
	p := principal{
		UserID:    strings.TrimSpace(r.Header.Get("X-User-Id")),
		OrgID:     strings.TrimSpace(r.Header.Get("X-Organization-Id")),
		ProjectID: strings.TrimSpace(r.Header.Get("X-Project-Id")),
		CanManage: bearer || strings.EqualFold(strings.TrimSpace(r.Header.Get("X-App-Manage")), "true"),
	}
	return p, p.UserID != "" && p.OrgID != ""
}

// telaProjectScope resolves the explicit project scope for Tela API requests.
// It never silently falls back to TelaValidationProject; when the host provides
// X-Project-Id, a conflicting query project_id is rejected.
func (s *Server) telaProjectScope(r *http.Request, p principal) (string, int, error) {
	if s.Profile.AppID != "tela" {
		return p.ProjectID, 0, nil
	}
	requested := strings.TrimSpace(r.URL.Query().Get("project_id"))
	if scope := r.PathValue("telaProject"); scope != "" {
		requested = scope
	}
	if p.ProjectID != "" {
		if requested != "" && requested != p.ProjectID {
			return "", http.StatusForbidden, errors.New("PERMISSION_DENIED: project mismatch")
		}
		return p.ProjectID, 0, nil
	}
	return requested, 0, nil
}

func (s *Server) studioToken() string {
	if s.Studio == nil {
		return ""
	}
	return s.Studio.Token
}

func (s *Server) stopped(ctx context.Context) bool {
	if s.IsStopped != nil && s.IsStopped(ctx) {
		if s.Ledger != nil {
			s.Ledger.FailQueued("APP_STOPPED", "application is stopped")
		}
		return true
	}
	return false
}

var telaScopedPath = regexp.MustCompile(`^/api/v1/projects/([a-zA-Z0-9_-]{1,128})/(materials|tasks(?:/[a-zA-Z0-9_-]+(?:/cancel)?)?)$`)

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	path := r.URL.Path
	if s.Profile.AppID == "tela" && strings.HasPrefix(path, "/api/v1/projects/") {
		match := telaScopedPath.FindStringSubmatch(path)
		if match == nil || r.URL.RawQuery != "" || r.URL.RawPath != "" {
			writeErr(w, 400, "INVALID_ARGUMENT", "invalid project route")
			return
		}
		r = r.Clone(r.Context())
		r.SetPathValue("telaProject", match[1])
		path = "/api/v1/" + match[2]
		r.URL.Path = path
	}
	switch {
	case strings.HasPrefix(path, "/studio/"):
		if s.Studio == nil {
			writeErr(w, http.StatusNotFound, "NOT_FOUND", "studio dashboard not configured")
			return
		}
		s.Studio.ServeHTTP(w, r)
	case r.Method == http.MethodGet && path == "/healthz":
		writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "appId": s.Profile.AppID})
	case path == "/mcp" && r.Method == http.MethodPost:
		s.handleMCP(w, r)
	case s.Profile.AppID == "tela" && path == "/api/v1/projects" && r.Method == http.MethodGet:
		s.handleProjects(w, r)
	case s.Profile.AppID == "tela" && path == "/api/v1/materials" && (r.Method == http.MethodGet || r.Method == http.MethodPost):
		p, ok := s.principalOf(r)
		if !ok {
			writeErr(w, 401, "UNAUTHENTICATED", "missing identity headers")
			return
		}
		project, code, err := s.telaProjectScope(r, p)
		if err != nil {
			writeErr(w, code, errCode(err), err.Error())
			return
		}
		if code, err := s.taskProjectAccess(r.Context(), p, project, ""); err != nil {
			writeErr(w, code, errCode(err), err.Error())
			return
		}
		if r.Method != http.MethodGet {
			writeErr(w, 405, "METHOD_NOT_ALLOWED", "Use Artifact for media uploads")
			return
		}
		w.Header().Set("Cache-Control", "no-store")
		writeJSON(w, 200, map[string]any{"items": telaMaterials(s.Ledger.List(p.OrgID, project))})
	case path == "/api/v1/profile" && r.Method == http.MethodGet:
		s.handleProfile(w, r)
	case strings.HasPrefix(path, "/api/v1/engine/"):
		s.handleEngine(w, r)
	case s.Profile.AppID == "tela" && path == "/internal/video/history" && r.Method == http.MethodGet:
		s.videoHistory(w, r)
	case s.Profile.AppID == "tela" && path == "/internal/video/render" && r.Method == "POST":
		s.videoCallback(w, r)
	case s.Profile.AppID == "tela" && path == "/internal/video/output" && r.Method == "POST":
		s.videoOutput(w, r)
	case s.Profile.AppID == "tela" && path == "/internal/video/materials" && r.Method == "POST":
		s.videoMaterials(w, r)
	case path == "/api/v1/tasks" || strings.HasPrefix(path, "/api/v1/tasks/"):
		s.handleTasks(w, r)
	case r.Method == http.MethodGet && (path == "/" || strings.HasPrefix(path, "/static/") || path == "/index.html"):
		s.serveStatic(w, r)
	default:
		writeErr(w, http.StatusNotFound, "NOT_FOUND", "route not found")
	}
}

// serveStatic serves the same embedded files Studio loads through /studio/assets/.
func (s *Server) serveStatic(w http.ResponseWriter, r *http.Request) {
	name := strings.TrimPrefix(r.URL.Path, "/")
	if r.URL.Path == "/" {
		name = "index.html"
	}
	raw, ok := dashboard.AppFile(s.Profile.AppID, name)
	ct := dashboard.ContentType(name)
	if !ok || ct == "" {
		writeErr(w, http.StatusNotFound, "NOT_FOUND", "asset not found")
		return
	}
	w.Header().Set("Content-Type", ct)
	w.Header().Set("X-Content-Type-Options", "nosniff")
	_, _ = w.Write(raw)
}

func (s *Server) queueSnapshot() (QueueSnapshot, bool) {
	obs, ok := s.Exec.(RuntimeObserver)
	if !ok || obs == nil {
		return QueueSnapshot{}, false
	}
	snap := obs.QueueSnapshot()
	if s.Ledger != nil && snap.InFlight == 0 {
		snap.InFlight = s.Ledger.InFlight()
	}
	return snap, true
}

func (s *Server) handleProfile(w http.ResponseWriter, r *http.Request) {
	p, ok := s.principalOf(r)
	if !ok {
		writeErr(w, http.StatusUnauthorized, "UNAUTHENTICATED", "missing identity headers")
		return
	}
	tools := make([]map[string]any, 0, len(s.Profile.Tools))
	for _, t := range s.Profile.Tools {
		tools = append(tools, map[string]any{"name": t.Name, "description": t.Description, "inputSchema": t.InputSchema})
	}
	payload := map[string]any{
		"appId": s.Profile.AppID, "appVersion": s.Profile.AppVersion, "displayName": s.Profile.DisplayName, "mediaKind": s.Profile.MediaKind,
		"tools": tools, "workloads": s.Profile.Workloads, "artifactBase": firstCode(s.Profile.ArtifactBase, "/video/artifacts/"), "canManage": p.CanManage, "stopped": s.stopped(r.Context()),
	}
	if s.Profile.AppID == "tela" {
		project, code, err := s.telaProjectScope(r, p)
		if err != nil {
			writeErr(w, code, errCode(err), err.Error())
			return
		}
		delete(payload, "artifactBase")
		payload["projectRequired"] = project == ""
		payload["boundProjectId"] = p.ProjectID
		if project != "" {
			payload["projectId"] = project
		}
	}
	if s.Profile.StatusTool == "videoh3.status" {
		payload["submissionLookup"] = s.ProjectACL != nil
	}
	if s.Profile.Capabilities != nil {
		payload["capabilities"] = s.Profile.Capabilities()
	}
	if snap, ok := s.queueSnapshot(); ok {
		payload["queueState"] = snap
	}
	writeJSON(w, http.StatusOK, payload)
}

func (s *Server) handleProjects(w http.ResponseWriter, r *http.Request) {
	p, ok := s.principalOf(r)
	if !ok {
		writeErr(w, http.StatusUnauthorized, "UNAUTHENTICATED", "missing identity headers")
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	if lister, ok := s.ProjectACL.(ProjectLister); ok && lister != nil {
		items, err := lister.ListProjects(r.Context(), p.UserID, p.OrgID)
		if err != nil {
			code := http.StatusServiceUnavailable
			if errCode(err) == "PERMISSION_DENIED" {
				code = http.StatusForbidden
			}
			writeErr(w, code, errCode(err), err.Error())
			return
		}
		if items == nil {
			items = []ProjectInfo{}
		}
		writeJSON(w, http.StatusOK, map[string]any{"items": items, "boundProjectId": p.ProjectID})
		return
	}
	items := []ProjectInfo{}
	if p.ProjectID != "" {
		if code, err := s.taskProjectAccess(r.Context(), p, p.ProjectID, ""); err != nil {
			writeErr(w, code, errCode(err), err.Error())
			return
		}
		items = append(items, ProjectInfo{ProjectID: p.ProjectID, Name: p.ProjectID})
	}
	writeJSON(w, http.StatusOK, map[string]any{"items": items, "boundProjectId": p.ProjectID})
}

// ---- engine monitor (Runtime operator-engine proxy, scoped to own workloads) ----

func (s *Server) handleEngine(w http.ResponseWriter, r *http.Request) {
	p, ok := s.principalOf(r)
	if !ok {
		writeErr(w, http.StatusUnauthorized, "UNAUTHENTICATED", "missing identity headers")
		return
	}
	if s.Runtime == nil {
		writeErr(w, http.StatusServiceUnavailable, "RUNTIME_UNAVAILABLE", "runtime proxy not configured")
		return
	}
	sub := strings.TrimPrefix(r.URL.Path, "/api/v1/engine/")
	if sub == "workloads" && r.Method == http.MethodGet {
		rows := make([]map[string]any, 0, len(s.Profile.Workloads))
		for _, wl := range s.Profile.Workloads {
			row := map[string]any{"workload": wl}
			if st, err := s.Runtime.Status(r.Context(), wl.Name); err == nil {
				row["status"] = st
			} else {
				row["error"] = firstCode(runtimeengine.CodeOf(err), "RUNTIME_UNAVAILABLE")
			}
			rows = append(rows, row)
		}
		writeJSON(w, http.StatusOK, map[string]any{"items": rows})
		return
	}
	if strings.HasPrefix(sub, "workloads/") && r.Method == http.MethodGet {
		// Studio form (no query strings): workloads/<workload>/<status|events|logs>.
		parts := strings.Split(strings.TrimPrefix(sub, "workloads/"), "/")
		if len(parts) != 2 {
			writeErr(w, http.StatusNotFound, "NOT_FOUND", "route not found")
			return
		}
		s.forwardEngineRead(w, r, parts[1], parts[0], "")
		return
	}
	if strings.HasPrefix(sub, "workloads/") && r.Method == http.MethodPost {
		parts := strings.Split(strings.TrimPrefix(sub, "workloads/"), "/")
		if len(parts) != 2 {
			writeErr(w, http.StatusNotFound, "NOT_FOUND", "route not found")
			return
		}
		if !p.CanManage {
			writeErr(w, http.StatusForbidden, "PERMISSION_DENIED", "app:manage required")
			return
		}
		if _, ok := s.Profile.workload(parts[0]); !ok {
			writeErr(w, http.StatusForbidden, "OUT_OF_SCOPE", "workload is not owned by this app")
			return
		}
		if s.Controller == nil {
			writeErr(w, http.StatusServiceUnavailable, "RUNTIME_UNAVAILABLE", "controller not configured")
			return
		}
		var err error
		switch parts[1] {
		case "start":
			if s.stopped(r.Context()) {
				writeErr(w, http.StatusConflict, "APP_STOPPED", "application is stopped")
				return
			}
			err = s.Controller.Start(r.Context(), parts[0])
		case "stop":
			err = s.Controller.Stop(r.Context(), parts[0])
		default:
			writeErr(w, http.StatusNotFound, "NOT_FOUND", "route not found")
			return
		}
		if err != nil {
			code := firstCode(runtimeengine.CodeOf(err), errCode(err), "RUNTIME_ERROR")
			writeErr(w, http.StatusConflict, code, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"workload": parts[0], "action": parts[1], "ok": true})
		return
	}
	if r.Method != http.MethodGet {
		writeErr(w, http.StatusMethodNotAllowed, "METHOD_NOT_ALLOWED", "read-only endpoint")
		return
	}
	s.forwardEngineRead(w, r, sub, r.URL.Query().Get("workload"), r.URL.Query().Get("container"))
}

// forwardEngineRead proxies status/events/logs of one owned workload.
func (s *Server) forwardEngineRead(w http.ResponseWriter, r *http.Request, sub, wl, container string) {
	switch sub {
	case "status", "events", "logs":
	default:
		writeErr(w, http.StatusNotFound, "NOT_FOUND", "route not found")
		return
	}
	if _, ok := s.Profile.workload(wl); !ok {
		writeErr(w, http.StatusForbidden, "OUT_OF_SCOPE", "workload is not owned by this app")
		return
	}
	q := url.Values{"workload": {wl}}
	if container != "" && sub == "logs" {
		q.Set("container", container)
	}
	status, body, err := s.Runtime.Forward(r.Context(), http.MethodGet, sub+"?"+q.Encode(), nil)
	if err != nil {
		writeErr(w, http.StatusBadGateway, "RUNTIME_UNAVAILABLE", err.Error())
		return
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_, _ = w.Write(body)
}

// ---- task API (UI trial runs) ----

func (s *Server) taskProjectAccess(ctx context.Context, p principal, project, requested string) (int, error) {
	if !s.Profile.ProjectScopedReads && !(s.Profile.StatusTool == "videoh3.status" && s.ProjectACL != nil) {
		return http.StatusOK, nil
	}
	if project == "" || (p.ProjectID != "" && p.ProjectID != project) || (requested != "" && requested != project) {
		return http.StatusNotFound, errors.New("NOT_FOUND: task not found")
	}
	if s.ProjectACL == nil {
		return http.StatusServiceUnavailable, errors.New("PROJECT_UNAVAILABLE: project verifier unavailable")
	}
	if err := s.ProjectACL.VerifyProject(ctx, p.UserID, p.OrgID, project); err != nil {
		if s.Profile.StatusTool == "videoh3.status" && errCode(err) != "PERMISSION_DENIED" && errCode(err) != "NOT_FOUND" {
			return http.StatusServiceUnavailable, errors.New("PROJECT_UNAVAILABLE: project verifier unavailable")
		}
		return http.StatusForbidden, errors.New("PERMISSION_DENIED: project access unavailable")
	}
	return http.StatusOK, nil
}

func (s *Server) handleTasks(w http.ResponseWriter, r *http.Request) {
	p, ok := s.principalOf(r)
	if !ok {
		writeErr(w, http.StatusUnauthorized, "UNAUTHENTICATED", "missing identity headers")
		return
	}
	rest := strings.Trim(strings.TrimPrefix(r.URL.Path, "/api/v1/tasks"), "/")
	switch {
	case (s.Profile.AppID == "tela" || s.Profile.StatusTool == "videoh3.status") && rest == "remove" && r.Method == "POST":
		s.removeTasks(w, r, p)
	case rest == "" && r.Method == http.MethodGet:
		project, code, err := s.telaProjectScope(r, p)
		if err != nil {
			writeErr(w, code, errCode(err), err.Error())
			return
		}
		// Studio's app-center launch can have no project. Never pass that
		// empty scope to List, where it means all projects in the organization.
		if s.Profile.AppID == "tela" && project == "" {
			writeJSON(w, http.StatusOK, map[string]any{"items": []Task{}, "projectRequired": true})
			return
		}
		if s.Profile.StatusTool == "videoh3.status" && s.ProjectACL != nil && p.ProjectID == "" {
			// The engine dashboard can be opened without a current project.
			// Authorize each distinct project once and never send a partial page on outage.
			visible := []Task{}
			checked := map[string]bool{}
			for _, t := range s.Ledger.List(p.OrgID, "") {
				if t.Hidden || t.ProjectID == "" || t.OrganizationID != p.OrgID {
					continue
				}
				if _, ok := checked[t.ProjectID]; !ok {
					code, err := s.taskProjectAccess(r.Context(), p, t.ProjectID, "")
					if code == http.StatusServiceUnavailable {
						writeErr(w, code, errCode(err), err.Error())
						return
					}
					checked[t.ProjectID] = err == nil
				}
				if checked[t.ProjectID] {
					visible = append(visible, t)
				}
			}
			writeJSON(w, http.StatusOK, map[string]any{"items": visible})
			return
		}
		if code, err := s.taskProjectAccess(r.Context(), p, project, ""); err != nil {
			writeErr(w, code, errCode(err), err.Error())
			return
		}
		resp := map[string]any{"items": s.Ledger.List(p.OrgID, project)}
		if s.Profile.AppID == "tela" {
			items := resp["items"].([]Task)
			for i := range items {
				items[i] = dashboardTask(items[i])
			}
			resp["projectId"] = project
			resp["projectRequired"] = false
		}
		writeJSON(w, http.StatusOK, resp)
	case rest == "" && r.Method == http.MethodPost:
		var req struct {
			Tool           string         `json:"tool"`
			IdempotencyKey string         `json:"idempotencyKey"`
			Arguments      map[string]any `json:"arguments"`
		}
		raw, err := io.ReadAll(io.LimitReader(r.Body, (64<<10)+1))
		var fields map[string]json.RawMessage
		if err != nil || len(raw) > 64<<10 || json.Unmarshal(raw, &fields) != nil || fields == nil || json.Unmarshal(raw, &req) != nil {
			writeErr(w, http.StatusBadRequest, "INVALID_ARGUMENT", "invalid json")
			return
		}
		field := removedBudgetField(fields)
		if key := removedBudgetField(req.Arguments); field == "" && key != "" {
			field = "arguments." + key
		}
		if field != "" {
			const code = "unsupported_parameter"
			writeJSON(w, http.StatusBadRequest, map[string]any{"code": code, "errorCode": code, "field": field, "message": "Remove this field and query the operator budget tool."})
			return
		}
		if req.Arguments == nil {
			req.Arguments = map[string]any{}
		}
		project, code, err := s.telaProjectScope(r, p)
		if err != nil {
			writeErr(w, code, errCode(err), err.Error())
			return
		}
		if project != "" {
			if bodyProj, _ := req.Arguments["project_id"].(string); strings.TrimSpace(bodyProj) != "" && strings.TrimSpace(bodyProj) != project {
				writeErr(w, http.StatusForbidden, "PERMISSION_DENIED", "project mismatch")
				return
			}
			req.Arguments["project_id"] = project
		}
		task, replayed, code, err := s.submit(r.Context(), "ui", p, req.Tool, req.IdempotencyKey, req.Arguments)
		if err != nil {
			writeErr(w, code, errCode(err), err.Error())
			return
		}
		status := http.StatusCreated
		if replayed {
			status = http.StatusOK
		}
		writeJSON(w, status, dashboardTask(task))
	case rest != "" && !strings.Contains(rest, "/") && r.Method == http.MethodGet:
		requested, code, scopeErr := s.telaProjectScope(r, p)
		if scopeErr != nil {
			writeErr(w, code, errCode(scopeErr), scopeErr.Error())
			return
		}
		t, err := s.Ledger.Get(p.OrgID, rest)
		if err != nil || (s.Profile.AppID == "tela" && t.Hidden) {
			writeErr(w, http.StatusNotFound, "NOT_FOUND", "task not found")
			return
		}
		if code, err := s.taskProjectAccess(r.Context(), p, t.ProjectID, requested); err != nil {
			writeErr(w, code, errCode(err), err.Error())
			return
		}
		writeJSON(w, http.StatusOK, dashboardTask(t))
	case strings.HasSuffix(rest, "/cancel") && r.Method == http.MethodPost:
		id := strings.TrimSuffix(rest, "/cancel")
		if s.Profile.ProjectScopedReads {
			requested, code, scopeErr := s.telaProjectScope(r, p)
			if scopeErr != nil {
				writeErr(w, code, errCode(scopeErr), scopeErr.Error())
				return
			}
			t, err := s.Ledger.Get(p.OrgID, id)
			if err != nil || (s.Profile.AppID == "tela" && t.Hidden) {
				writeErr(w, http.StatusNotFound, "NOT_FOUND", "task not found")
				return
			}
			if code, err := s.taskProjectAccess(r.Context(), p, t.ProjectID, requested); err != nil {
				writeErr(w, code, errCode(err), err.Error())
				return
			}
			t, err = s.Ledger.Update(id, func(task *Task) { task.RequestCancellation() })
			if err != nil {
				writeErr(w, http.StatusServiceUnavailable, "LEDGER_UNAVAILABLE", "cancel intent could not be saved")
				return
			}
			writeJSON(w, http.StatusOK, dashboardTask(t))
			return
		}
		if s.Profile.StatusTool == "videoh3.status" && s.ProjectACL != nil {
			current, err := s.Ledger.Get(p.OrgID, id)
			if err != nil || current.Hidden {
				writeErr(w, http.StatusNotFound, "NOT_FOUND", "task not found")
				return
			}
			if code, err := s.taskProjectAccess(r.Context(), p, current.ProjectID, ""); err != nil {
				writeErr(w, code, errCode(err), err.Error())
				return
			}
		}
		t, err := s.cancel(p.OrgID, id)
		if err != nil {
			status := http.StatusNotFound
			if errors.Is(err, ErrNotCancellable) {
				status = http.StatusConflict
			}
			writeErr(w, status, errCode(err), err.Error())
			return
		}
		writeJSON(w, http.StatusOK, t)
	default:
		writeErr(w, http.StatusMethodNotAllowed, "METHOD_NOT_ALLOWED", "method not allowed")
	}
}

// cancel cancels unleased queued tasks immediately, or records cancellation for warming/waiting tasks.
func (s *Server) cancel(orgID, id string) (Task, error) {
	if _, err := s.Ledger.Get(orgID, id); err != nil {
		return Task{}, err
	}
	var refused bool
	t, err := s.Ledger.Update(id, func(t *Task) {
		if t.Terminal() {
			refused = true
			return
		}
		if t.Status == "queued" && t.LeaseID == "" {
			t.RequestCancellation()
			return
		}
		if t.Status == "queued" || t.Status == "warming" {
			t.RequestCancellation()
			return
		}
		refused = true
	})
	if err != nil {
		return Task{}, err
	}
	if refused {
		return t, ErrNotCancellable
	}
	return t, nil
}

func (s *Server) validateInputs(ctx context.Context, p principal, source, toolName string, args map[string]any) (ToolSpec, string, map[string]any, string, int, error) {
	if s.stopped(ctx) {
		return ToolSpec{}, "", nil, "", http.StatusConflict, errors.New("APP_STOPPED")
	}
	tool, ok := s.Profile.tool(toolName)
	if !ok {
		return ToolSpec{}, "", nil, "", http.StatusNotFound, errors.New("UNKNOWN_TOOL")
	}
	projectID, _ := args["project_id"].(string)
	projectID = strings.TrimSpace(projectID)
	if projectID == "" {
		return ToolSpec{}, "", nil, "", http.StatusBadRequest, errors.New("INVALID_ARGUMENT: project_id is required")
	}
	if p.ProjectID != "" && p.ProjectID != projectID {
		return ToolSpec{}, "", nil, "", http.StatusForbidden, errors.New("PERMISSION_DENIED: project mismatch")
	}
	if s.Profile.AppID == "tela" && s.ProjectACL == nil {
		return ToolSpec{}, "", nil, "", http.StatusServiceUnavailable, errors.New("PROJECT_UNAVAILABLE: project verifier unavailable")
	}
	verify := s.VerifyInput
	_, motionFixed := args["fixed_motion_inputs"]
	motionFixed = motionFixed && s.Profile.AppID == "video-minimax-h3-motion-transfer"
	if s.Profile.AppID == "tela" || motionFixed {
		verify = s.VerifyTelaCache
	}
	if len(tool.InputKinds) > 0 && (s.ProjectACL == nil || verify == nil) {
		return ToolSpec{}, "", nil, "", http.StatusServiceUnavailable, errors.New("PROJECT_UNAVAILABLE: input verifier unavailable")
	}
	if s.ProjectACL != nil {
		if aclErr := s.ProjectACL.VerifyProject(ctx, p.UserID, p.OrgID, projectID); aclErr != nil {
			st := http.StatusForbidden
			switch errCode(aclErr) {
			case "NOT_FOUND":
				st = http.StatusNotFound
			case "PROJECT_UNAVAILABLE", "PROJECT_OPEN_FAILED":
				st = http.StatusBadGateway
			}
			return ToolSpec{}, "", nil, "", st, aclErr
		}
	}
	if tool.TaskRead || tool.TaskCancel {
		return ToolSpec{}, "", nil, "", http.StatusBadRequest, errors.New("INVALID_ARGUMENT: task query cannot submit")
	}
	params, input, err := tool.Normalize(args)
	if err != nil {
		return ToolSpec{}, "", nil, "", http.StatusBadRequest, errors.New("INVALID_ARGUMENT: " + err.Error())
	}
	if tool.Name == "h3charswap.swap" {
		if raw, present := args["fixed_swap_inputs"]; present {
			values, ok := raw.(map[string]any)
			if !ok || len(values) != 2 || source != "mcp" || params["seed_mode"] != "fixed" ||
				params["lora_strength"].(float64) < 0.5 || params["lora_strength"].(float64) > 1.2 {
				return ToolSpec{}, "", nil, "", 400, errors.New("INVALID_ARGUMENT: invalid swap bindings")
			}
			if s.ProjectACL == nil || s.VerifyTelaCache == nil {
				return ToolSpec{}, "", nil, "", 503, errors.New("PROJECT_UNAVAILABLE")
			}
			hashes := map[string]any{}
			for field, kind := range map[string]string{"source_artifact_id": "tela-video", "character_image_artifact_id": "image"} {
				id, _ := values[field].(string)
				if !fixedMedia.MatchString(id) {
					return ToolSpec{}, "", nil, "", 400, errors.New("INVALID_ARGUMENT: missing swap version")
				}
				digest, err := s.VerifyTelaCache(projectID, params[field].(string), kind)
				if err != nil {
					return ToolSpec{}, "", nil, "", 400, errors.New("INVALID_ARGUMENT: invalid swap input")
				}
				hashes[field] = digest
			}
			params["station_inputs"] = true
			params["input_sha256"] = hashes
		}
	}
	if motionFixed {
		values, ok := args["fixed_motion_inputs"].(map[string]any)
		valid := ok && source == "mcp"
		count := 0
		for field := range tool.InputKinds {
			if _, present := params[field]; !present {
				continue
			}
			id, _ := values[field].(string)
			valid = valid && fixedMedia.MatchString(id)
			count++
		}
		if !valid || count != len(values) {
			return ToolSpec{}, "", nil, "", http.StatusBadRequest, errors.New("INVALID_ARGUMENT: invalid motion bindings")
		}
		params["station_inputs"] = true
	}
	digests := map[string]any{}
	for field, kind := range tool.InputKinds {
		if id, present := params[field].(string); present {
			digest, err := verify(projectID, id, kind)
			if err != nil {
				code := http.StatusBadRequest
				if errCode(err) == "NOT_FOUND" {
					code = http.StatusNotFound
				}
				return ToolSpec{}, "", nil, "", code, err
			}
			digests[field] = digest
		}
	}
	if len(tool.InputKinds) > 0 {
		params["input_sha256"] = digests
		if s.Profile.AppID == "tela" {
			if params["mode"] == "Extend" {
				if s.ProbeTela == nil {
					return ToolSpec{}, "", nil, "", http.StatusServiceUnavailable, errors.New("PROBE_UNAVAILABLE")
				}
				frames, audio, probeErr := s.ProbeTela(ctx, projectID, input)
				if probeErr != nil {
					code := http.StatusBadRequest
					switch errCode(probeErr) {
					case "PROBE_UNAVAILABLE":
						code = http.StatusServiceUnavailable
					case "NOT_FOUND":
						code = http.StatusNotFound
					}
					return ToolSpec{}, "", nil, "", code, probeErr
				}
				if err := tela.ValidateExtend(frames, audio); err != nil {
					return ToolSpec{}, "", nil, "", http.StatusBadRequest, errors.New("INVALID_ARGUMENT: " + err.Error())
				}
			}
			if e := tela.VerifyExample(params, digests); e != nil {
				return ToolSpec{}, "", nil, "", http.StatusBadRequest, errors.New("INVALID_ARGUMENT: " + e.Error())
			}
			return tool, projectID, params, input, http.StatusOK, nil
		}
		if s.ProbeMotion == nil {
			return ToolSpec{}, "", nil, "", http.StatusServiceUnavailable, errors.New("PROBE_UNAVAILABLE")
		}
		media, err := s.ProbeMotion(ctx, projectID, input)
		if err != nil {
			code := http.StatusBadRequest
			if errCode(err) == "PROBE_UNAVAILABLE" {
				code = http.StatusServiceUnavailable
			}
			return ToolSpec{}, "", nil, "", code, err
		}
		params["source_media"] = media
	}
	return tool, projectID, params, input, http.StatusOK, nil
}

func (s *Server) submitLocal(ctx context.Context, source string, p principal, toolName, idemKey string, args map[string]any, fixedInputs map[string]string) (Task, bool, int, error) {
	// Tela can also arrive through Video's internal callback.
	if field := removedBudgetField(args); field != "" {
		return Task{}, false, http.StatusBadRequest, errors.New("unsupported_parameter: " + field)
	}
	var parentID, relation string
	if s.Profile.AppID == "tela" {
		if raw, has := args["parent_task_id"]; has {
			parentID, _ = raw.(string)
			if parentID == "" || len(parentID) > 128 {
				return Task{}, false, http.StatusBadRequest, errors.New("INVALID_ARGUMENT: parent_task_id")
			}
			clean := make(map[string]any, len(args))
			for k, v := range args {
				if k != "parent_task_id" {
					clean[k] = v
				}
			}
			args = clean
		}
	}
	tool, projectID, params, input, code, err := s.validateInputs(ctx, p, source, toolName, args)
	if err != nil {
		return Task{}, false, code, err
	}
	if tool.Preflight {
		return Task{}, false, http.StatusBadRequest, errors.New("INVALID_ARGUMENT: preflight cannot create a task")
	}
	if len(tool.InputKinds) > 0 && s.Profile.AppID != "tela" {
		if s.MotionValidationProject == "" || projectID != s.MotionValidationProject {
			return Task{}, false, http.StatusConflict, errors.New("RECIPE_NOT_READY: motion recipe unverified")
		}
		params["resolved_recipe"] = "hmt-14s-v2"
	}
	if parentID != "" {
		parent, e := s.Ledger.Get(p.OrgID, parentID)
		if e != nil || parent.ProjectID != projectID || parent.AppID != s.Profile.AppID || parent.Tool != tool.Name {
			return Task{}, false, http.StatusNotFound, errors.New("NOT_FOUND: parent task unavailable")
		}
		if !parent.Terminal() {
			return Task{}, false, http.StatusConflict, errors.New("PARENT_TASK_ACTIVE")
		}
		relation = "variant"
		if parent.ParamsDigest == Digest(tool.Name, params) {
			relation = "rerun"
			if parent.Status == "failed" || parent.Status == "cancelled" {
				relation = "retry"
			}
		}
	}
	route, _ := params["route"].(string)
	initialWaitReason, initialWaitDetail, blockingTaskID := "", "", ""
	if snap, ok := s.queueSnapshot(); ok {
		if snap.Busy && snap.ActiveTaskID != "" {
			initialWaitReason = "waiting_slot"
			blockingTaskID = snap.ActiveTaskID
			desc := snap.ActiveWorkload
			if desc == "" {
				desc = snap.ActiveRoute
			}
			if snap.ActiveStage != "" {
				desc = desc + "/" + snap.ActiveStage
			}
			if desc != "" {
				initialWaitDetail = fmt.Sprintf("等待前置任务 %s（%s）释放执行槽", snap.ActiveTaskID, desc)
			} else {
				initialWaitDetail = fmt.Sprintf("等待前置任务 %s 释放执行槽", snap.ActiveTaskID)
			}
		} else if targetWl := s.targetWorkloadName(tool.Name, route); targetWl != "" {
			if failSnap, degraded := snap.RecentFailures[targetWl]; degraded {
				initialWaitReason = "waiting_engine_recovery"
				initialWaitDetail = fmt.Sprintf("等待视频引擎 %s 恢复（上次启动失败：%s）", targetWl, failSnap.ErrorCode)
			}
		}
	}
	if tool.Name == "tela.render" && !validTelaBindings(source, params, fixedInputs) {
		return Task{}, false, 400, errors.New("INVALID_ARGUMENT: missing or invalid fixed inputs")
	}
	_, normalized := params["postprocess"].(map[string]any)
	archive := tool.Name == "videoh3.generate" && normalized
	if (tool.Name == "h3motion.transfer" || tool.Name == "h3charswap.swap") && params["station_inputs"] == true {
		binding := "fixed_motion_inputs"
		if tool.Name == "h3charswap.swap" {
			binding = "fixed_swap_inputs"
		}
		fixedInputs = map[string]string{}
		for field, value := range args[binding].(map[string]any) {
			fixedInputs[field] = value.(string)
		}
		archive = true
	}
	if tool.Name == "videolipsync.sync" {
		_, hasSource := args["fixed_source_id"]
		_, hasAudio := args["fixed_audio_id"]
		if hasSource || hasAudio {
			video, _ := args["fixed_source_id"].(string)
			audio, _ := args["fixed_audio_id"].(string)
			if source != "mcp" || !fixedMedia.MatchString(video) || !fixedMedia.MatchString(audio) || video == audio || input == "" || input == params["audio_artifact_id"] {
				return Task{}, false, 400, errors.New("INVALID_ARGUMENT: invalid lip sync bindings")
			}
			if s.ProjectACL == nil || s.VerifyTelaCache == nil {
				return Task{}, false, 503, errors.New("PROJECT_UNAVAILABLE")
			}
			hashes := map[string]any{}
			for field, kind := range map[string]string{"source_video_artifact_id": "tela-video", "audio_artifact_id": "tela-audio"} {
				digest, err := s.VerifyTelaCache(projectID, params[field].(string), kind)
				if err != nil {
					return Task{}, false, 400, errors.New("INVALID_ARGUMENT: invalid lip sync input")
				}
				hashes[field] = digest
			}
			params["station_inputs"] = true
			params["input_sha256"] = hashes
			fixedInputs = map[string]string{"source": video, "audio": audio}
			archive = true
		}
	}
	if tool.Name == "videoh3.regenerate2k" || tool.Name == "videoh3.interpolate" || tool.Name == "videoh3.depth" {
		if fixed, supplied := args["fixed_source_id"]; supplied {
			id, _ := fixed.(string)
			if source != "mcp" || !fixedMedia.MatchString(id) || input == "" || params["output_format"] == "npz" {
				return Task{}, false, 400, errors.New("INVALID_ARGUMENT: invalid video source")
			}
			fixedInputs = map[string]string{"source": id}
			archive = true
		}
	}
	task, replayed, err := s.Ledger.CreateOrReplay(Task{
		FixedInputs:     fixedInputs,
		ArchiveOnResult: source == "mcp" && archive,
		ArchivePending:  tool.Name == "tela.render" || (source == "mcp" && archive), ParentTaskID: parentID, Relation: relation,
		AppID: s.Profile.AppID, Tool: tool.Name, Source: source, UserID: p.UserID, OrganizationID: p.OrgID,
		ProjectID: projectID, IdempotencyKey: idemKey, ParamsDigest: Digest(tool.Name, params), Params: params,
		InputArtifact: input, Route: route,
		WaitReason: initialWaitReason, WaitDetail: initialWaitDetail, BlockingTaskID: blockingTaskID,
	})
	if err != nil {
		return Task{}, false, http.StatusConflict, err
	}
	if !replayed && s.Exec != nil {
		if s.Async {
			go s.Exec.Execute(context.Background(), task.TaskID)
		} else {
			s.Exec.Execute(ctx, task.TaskID)
			task, _ = s.Ledger.Get("", task.TaskID)
		}
	}
	return task, replayed, 0, nil
}

// ---- MCP (JSON-RPC 2.0) ----

func (s *Server) handleMCP(w http.ResponseWriter, r *http.Request) {
	var rpc struct {
		ID     any             `json:"id"`
		Method string          `json:"method"`
		Params json.RawMessage `json:"params"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 256<<10)).Decode(&rpc); err != nil {
		writeJSON(w, http.StatusBadRequest, rpcErr(nil, -32700, "invalid json"))
		return
	}
	switch rpc.Method {
	case "initialize":
		writeJSON(w, http.StatusOK, map[string]any{
			"jsonrpc": "2.0",
			"id":      rpc.ID,
			"result": map[string]any{
				"protocolVersion": "2024-11-05",
				"capabilities":    map[string]any{"tools": map[string]any{}},
				"serverInfo":      map[string]any{"name": s.Profile.Service(), "version": s.Profile.AppVersion},
			},
		})
	case "tools/list":
		tools := make([]map[string]any, 0, len(s.Profile.Tools)+1)
		for _, t := range s.Profile.Tools {
			tools = append(tools, map[string]any{"name": t.Name, "description": t.Description, "inputSchema": t.InputSchema})
		}
		tools = append(tools, map[string]any{"name": s.Profile.StatusTool, "description": StatusToolDescription, "inputSchema": StatusToolSchema()})
		budget := s.Profile.BudgetTool()
		tools = append(tools, map[string]any{"name": budget.Name, "description": budget.Description, "inputSchema": budget.InputSchema})
		writeJSON(w, http.StatusOK, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "result": map[string]any{"tools": tools}})
	case "tools/call":
		p, ok := s.principalOf(r)
		if !ok {
			writeMCPToolError(w, http.StatusForbidden, rpc.ID, "PERMISSION_DENIED", "PERMISSION_DENIED: verified caller identity required")
			return
		}
		var call struct {
			Name      string         `json:"name"`
			Arguments map[string]any `json:"arguments"`
		}
		if err := json.Unmarshal(rpc.Params, &call); err != nil {
			writeMCPToolError(w, http.StatusBadRequest, rpc.ID, "INVALID_ARGUMENT", "INVALID_ARGUMENT: invalid params")
			return
		}
		if call.Arguments == nil {
			call.Arguments = map[string]any{}
		}
		if rejectBudgetControls(w, rpc.ID, call.Arguments) {
			return
		}
		if call.Name == s.Profile.BudgetTool().Name {
			s.quote(w, r, rpc.ID, p, call.Arguments)
			return
		}
		spec, _ := s.Profile.tool(call.Name)
		if raw, present := call.Arguments["idempotency_key"]; present && call.Name == "videoh3.status" && call.Name == s.Profile.StatusTool {
			// Private forwarding variant of status. No scheduler, wake-up or replay.
			key, _ := raw.(string)
			project, _ := call.Arguments["project_id"].(string)
			if r.Header.Get("X-Forwarded-Tool-Alias") != "true" || len(call.Arguments) != 2 ||
				key == "" || strings.TrimSpace(key) != key || len([]rune(key)) > 128 || project == "" || p.ProjectID != project {
				writeMCPToolError(w, http.StatusBadRequest, rpc.ID, "INVALID_ARGUMENT", "invalid submission lookup")
				return
			}
			if s.ProjectACL == nil {
				writeMCPToolError(w, http.StatusServiceUnavailable, rpc.ID, "PROJECT_UNAVAILABLE", "project verifier unavailable")
				return
			}
			if code, err := s.taskProjectAccess(r.Context(), p, project, project); err != nil {
				writeMCPToolError(w, code, rpc.ID, errCode(err), err.Error())
				return
			}
			t, err := s.Ledger.FindSubmission(p.OrgID, project, key)
			if err != nil && !errors.Is(err, ErrNotFound) {
				writeMCPToolError(w, http.StatusServiceUnavailable, rpc.ID, "LEDGER_UNAVAILABLE", "task lookup unavailable")
				return
			}
			if err != nil || t.Hidden || t.UserID != p.UserID || t.OrganizationID != p.OrgID || t.ProjectID != project ||
				t.IdempotencyKey != key || t.AppID != s.Profile.AppID || t.Tool != "videoh3.generate" {
				writeMCPToolError(w, http.StatusNotFound, rpc.ID, "SUBMISSION_NOT_FOUND", "submission not found")
				return
			}
			writeMCPToolResult(w, http.StatusOK, rpc.ID, map[string]any{
				"task_id": t.TaskID, "project_id": project, "idempotency_key": key, "status": t.Status,
			}, false)
			return
		}
		if call.Name == s.Profile.StatusTool || spec.TaskRead || spec.TaskCancel {
			id, _ := call.Arguments["task_id"].(string)
			t, err := s.Ledger.Get(p.OrgID, id)
			if err != nil || t.Hidden {
				writeMCPToolError(w, http.StatusNotFound, rpc.ID, "NOT_FOUND", "NOT_FOUND: task not found")
				return
			}
			requested, _ := call.Arguments["project_id"].(string)
			if code, err := s.taskProjectAccess(r.Context(), p, t.ProjectID, requested); err != nil {
				writeMCPToolError(w, code, rpc.ID, errCode(err), err.Error())
				return
			}
			if s.stopped(r.Context()) {
				// Stopping the app may have failed the queued task.
				t, err = s.Ledger.Get(p.OrgID, id)
				if err != nil || t.Hidden {
					writeMCPToolError(w, http.StatusNotFound, rpc.ID, "NOT_FOUND", "NOT_FOUND: task not found")
					return
				}
			}
			if spec.TaskCancel {
				t, err = s.Ledger.Update(id, func(task *Task) { task.RequestCancellation() })
				if err != nil {
					writeMCPToolError(w, http.StatusServiceUnavailable, rpc.ID, "LEDGER_UNAVAILABLE", "cancel intent could not be saved")
					return
				}
			}
			out := taskResponse(t, r.Header.Get("X-Forwarded-Tool-Alias") == "true")
			if spec.TaskRead || spec.TaskCancel {
				out["canonical_tool"] = call.Name
			}
			writeMCPToolResult(w, http.StatusOK, rpc.ID, out, false)
			return
		}
		if r.Header.Get("X-Forwarded-Tool-Alias") != "true" {
			if code, err := s.bindOperatorInputs(r.Context(), p, call.Name, call.Arguments); err != nil {
				writeMCPToolError(w, code, rpc.ID, errCode(err), err.Error())
				return
			}
		}
		if tool, ok := s.Profile.tool(call.Name); ok && tool.Preflight {
			_, projectID, params, _, code, err := s.validateInputs(r.Context(), p, "mcp", call.Name, call.Arguments)
			if err != nil {
				writeMCPToolError(w, code, rpc.ID, errCode(err), err.Error())
				return
			}
			report := map[string]any{
				"canonical_tool": call.Name, "status": "unavailable", "gpu_verified": false,
				"capability_status": "unverified", "can_submit": false, "blocked_reason": "RECIPE_NOT_READY", "reason": "RECIPE_NOT_READY",
				"source_media": params["source_media"], "candidate_recipe": "hmt-14s-v2",
				"resolved_output": map[string]any{"width": 576, "height": 960, "frames": 336, "fps": 24, "audio_mode": params["audio_mode"]},
			}
			if projectID == s.MotionValidationProject && projectID != "" {
				report["status"] = "validation_only"
				report["can_submit"] = true
				delete(report, "blocked_reason")
				report["capability_status"] = "candidate"
				report["resolved_recipe"] = "hmt-14s-v2"
				delete(report, "reason")
			}
			writeMCPToolResult(w, http.StatusOK, rpc.ID, report, false)
			return
		}
		idem, _ := call.Arguments["request_id"].(string)
		if idem == "" {
			idem, _ = call.Arguments["idempotency_key"].(string)
		}
		if idem == "" {
			idem = strings.TrimSpace(r.Header.Get("X-Idempotency-Key"))
		}
		if s.Profile.AppID == "tela" && call.Name == "tela.render" {
			// Request identity belongs to the ledger, not to model parameters.
			if raw, ok := call.Arguments["idempotency_key"]; ok {
				key, valid := raw.(string)
				if !valid || strings.TrimSpace(key) == "" || len(key) > 128 || key != idem {
					writeMCPToolError(w, 400, rpc.ID, "INVALID_ARGUMENT", "invalid idempotency_key")
					return
				}
			}
			delete(call.Arguments, "idempotency_key")
			delete(call.Arguments, "request_id")
		}
		var task Task
		var status int
		var err error
		if s.Profile.AppID == "video-engine-cluster" && r.Header.Get("X-Forwarded-Tool-Alias") != "true" {
			var fixed map[string]string
			fixed, status, err = s.bindH3Inputs(r.Context(), p, call.Name, call.Arguments)
			if err == nil {
				task, _, status, err = s.submitLocal(r.Context(), "mcp", p, call.Name, idem, call.Arguments, fixed)
			}
		} else {
			task, _, status, err = s.submit(r.Context(), "mcp", p, call.Name, idem, call.Arguments)
		}
		if err != nil {
			codeStr := firstCode(errCode(err), "INVALID_ARGUMENT")
			if status == 0 {
				status = http.StatusBadRequest
			}
			writeMCPToolError(w, status, rpc.ID, codeStr, err.Error())
			return
		}
		writeMCPToolResult(w, http.StatusOK, rpc.ID, taskResponse(task, r.Header.Get("X-Forwarded-Tool-Alias") == "true"), false)
	default:
		writeJSON(w, http.StatusBadRequest, rpcErr(rpc.ID, -32601, "method not found"))
	}
}

func (s *Server) targetWorkloadName(toolName, route string) string {
	switch toolName {
	case "videoh3.generate":
		if route == "h3-singularity" {
			return "video-minimax-h3-singularity"
		}
		return "video-minimax-h3-fasth3"
	case "videoh3.regenerate2k":
		return "video-minimax-h3-regenerate-2k"
	case "videoh3.interpolate":
		return "video-frame-interpolation"
	case "videoh3.depth":
		return "video-depth-anything"
	}
	if len(s.Profile.Workloads) == 1 {
		return s.Profile.Workloads[0].Name
	}
	return ""
}

func publicTask(t Task) map[string]any {
	return taskResponse(t, false)
}

// Video aliases need the accepted input order and native identity to verify
// the original job. This selector never grants task or project access.
func taskResponse(t Task, forwarded bool) map[string]any {
	out := map[string]any{
		"task_id": t.TaskID, "app_id": t.AppID, "canonical_tool": t.Tool, "status": t.Status, "stage": t.Stage,
		"request_id": t.IdempotencyKey, "project_id": t.ProjectID, "created_at": t.CreatedAt, "updated_at": t.UpdatedAt,
	}
	if t.AppID == "tela" {
		if len(t.FixedInputs) > 0 {
			out["fixed_inputs"] = t.FixedInputs
		}
		if t.Status == "succeeded" {
			if fixedMedia.MatchString(t.FixedMediaID) {
				out["artifact_id"] = t.FixedMediaID
				out["output_artifact_id"] = t.FixedMediaID
				out["output_sha256"] = t.StageOutputs["output_sha256"]
			} else if t.ArchivePending {
				out["status"] = "archiving"
			} else {
				out["status"] = "unavailable"
			}
		}
		if t.ErrorCode != "" {
			out["error_code"] = t.ErrorCode
		}
		return out
	}
	if !t.Terminal() {
		out["cancellable"] = t.Cancellable()
		if t.WaitReason != "" {
			out["wait_reason"] = t.WaitReason
		}
		if t.WaitDetail != "" {
			out["wait_detail"] = t.WaitDetail
		}
		if t.BlockingTaskID != "" {
			out["blocking_task_id"] = t.BlockingTaskID
		}
		if t.CancelRequested {
			out["cancel_requested"] = true
		}
	}
	if t.Tool == "videoh3.generate" {
		if guidance, exists := t.Params["image_guidance"]; exists {
			out["image_guidance"] = guidance
		}
		// Image-only numbering is the same ordered list consumed by the engine.
		// Mixed video references may contribute audio slots and need engine metadata;
		// do not invent a mapping for those tasks.
		if refs, ok := t.Params["references"].(map[string]any); forwarded && ok {
			videos, _ := refs["videos"].([]any)
			audios, _ := refs["audios"].([]any)
			images, _ := refs["images"].([]any)
			if len(videos) == 0 && len(audios) == 0 {
				mapping := make([]map[string]any, 0, len(images))
				valid := true
				for i, item := range images {
					image, ok := item.(map[string]any)
					if !ok {
						valid = false
						break
					}
					id, idOK := image["artifact_id"].(string)
					purpose, purposeOK := image["purpose"].(string)
					if !idOK || !purposeOK || id == "" {
						valid = false
						break
					}
					mapping = append(mapping, map[string]any{"tag": fmt.Sprintf("<Picture %d>", i+1), "artifact_id": id, "purpose": purpose, "role": "images"})
				}
				if valid {
					out["reference_mapping"] = mapping
				}
			}
		}
	}
	if t.Tool == "h3motion.transfer" {
		out["version"] = t.Version
		out["cancel_requested"] = t.CancelRequested
		if t.CancelRequested && !t.Terminal() {
			out["stage"] = "cancelling"
		}
	}
	if t.Route != "" {
		out["route"] = t.Route
	}
	if forwarded && t.OutputArtifact != "" {
		out["artifact_id"] = t.OutputArtifact
		out["output_artifact_id"] = t.OutputArtifact
	} else if !forwarded && t.Status == "succeeded" {
		t.addArchiveReceipt(out)
	}
	if forwarded && len(t.StageOutputs) > 0 {
		if comparison, ok := t.StageOutputs["comparison_artifact_id"].(string); ok && comparison != "" {
			out["comparison_artifact_id"] = comparison
		}
		for _, k := range []string{"runtime_metrics", "media", "output_sha256"} {
			if v, ok := t.StageOutputs[k]; ok && v != nil {
				if _, exists := out[k]; !exists {
					out[k] = v
				}
			}
		}
	}
	if t.ErrorCode != "" {
		out["error_code"] = t.ErrorCode
		errObj := map[string]any{"code": t.ErrorCode}
		if forwarded {
			errObj["message"] = t.ErrorMessage
		}
		if t.FailedStage != "" {
			out["failed_stage"] = t.FailedStage
			errObj["stage"] = t.FailedStage
		}
		if t.ErrorRetryable != nil {
			errObj["retryable"] = *t.ErrorRetryable
		}
		out["error"] = errObj
	}
	return out
}

func writeMCPToolResult(w http.ResponseWriter, status int, id any, structured map[string]any, isError bool) {
	if structured == nil {
		structured = map[string]any{}
	}
	textBytes, _ := json.Marshal(structured)
	writeJSON(w, status, map[string]any{
		"jsonrpc": "2.0",
		"id":      id,
		"result": map[string]any{
			"content": []map[string]any{
				{"type": "text", "text": string(textBytes)},
			},
			"structuredContent": structured,
			"isError":           isError,
		},
	})
}

func writeMCPToolError(w http.ResponseWriter, status int, id any, code, message string) {
	if !strings.HasPrefix(message, code) {
		message = code + ": " + message
	}
	errObj := map[string]any{
		"code":        code,
		"error_code":  code,
		"message":     message,
		"http_status": status,
	}
	writeMCPToolResult(w, status, id, map[string]any{
		"code":       code,
		"error_code": code,
		"message":    message,
		"error":      errObj,
	}, true)
}

func rpcErr(id any, code int, msg string) map[string]any {
	return map[string]any{"jsonrpc": "2.0", "id": id, "error": map[string]any{"code": code, "message": msg}}
}

func errCode(err error) string {
	if err == nil {
		return ""
	}
	msg := err.Error()
	if i := strings.IndexAny(msg, ": ("); i > 0 {
		return msg[:i]
	}
	return msg
}

func firstCode(v ...string) string {
	for _, s := range v {
		if s != "" {
			return s
		}
	}
	return ""
}

// writeErr carries both the dashboard's errorCode and the Studio app.request
// error contract field "code" (^[A-Z][A-Z0-9_]{0,63}$).
func writeErr(w http.ResponseWriter, status int, code, msg string) {
	writeJSON(w, status, map[string]any{"code": studioCode(code), "errorCode": code, "message": msg})
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func studioCode(code string) string {
	out := make([]byte, 0, len(code))
	for i := 0; i < len(code) && len(out) < 64; i++ {
		c := code[i]
		switch {
		case c >= 'A' && c <= 'Z', c >= '0' && c <= '9' && len(out) > 0, c == '_' && len(out) > 0:
			out = append(out, c)
		case c >= 'a' && c <= 'z':
			out = append(out, c-'a'+'A')
		}
	}
	if len(out) == 0 {
		return "ERROR"
	}
	return string(out)
}
