package operator

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/dashboard"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/tela"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

type videoReceipt struct {
	Status int    `json:"status"`
	ID     string `json:"task_id,omitempty"`
	Replay bool   `json:"replayed,omitempty"`
	Error  string `json:"error,omitempty"`
}

func (s *Server) submit(ctx context.Context, source string, p principal, tool, key string, args map[string]any) (Task, bool, int, error) {
	if s.Profile.AppID != "tela" {
		return s.submitLocal(ctx, source, p, tool, key, args, nil)
	}
	if tool != "tela.render" {
		return Task{}, false, 404, errors.New("UNKNOWN_TOOL")
	}
	kinds := tela.InputKinds()
	for k, v := range args {
		switch v.(type) {
		case string, float64:
		default:
			return Task{}, false, 400, errors.New("INVALID_ARGUMENT: scalar Tela parameters required")
		}
		if _, ok := kinds[k]; ok {
			id, _ := v.(string)
			if !fixedMedia.MatchString(id) {
				return Task{}, false, 400, errors.New("INVALID_ARGUMENT: fixed Artifact version required")
			}
		}
	}
	project, _ := args["project_id"].(string)
	if strings.TrimSpace(project) == "" {
		return Task{}, false, 400, errors.New("INVALID_ARGUMENT: project_id is required")
	}
	if p.ProjectID != "" && p.ProjectID != project {
		return Task{}, false, 403, errors.New("PERMISSION_DENIED: project mismatch")
	}
	unavailable := errors.New("VIDEO_MCP_UNAVAILABLE: Video MCP 未返回有效回执，请保留草稿后重试")
	token := os.Getenv("TELA_SUBMIT_TOKEN")
	if token == "" {
		return Task{}, false, 503, unavailable
	}
	body, err := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": map[string]any{"name": "video.tela.render", "arguments": map[string]any{"project_id": project, "arguments": args, "source": source, "idempotency_key": key}}})
	if err != nil {
		return Task{}, false, 400, err
	}
	req, err := http.NewRequestWithContext(ctx, "POST", "http://video-mcp-server:8000/mcp", bytes.NewReader(body))
	if err != nil {
		return Task{}, false, 503, unavailable
	}
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json, text/event-stream")
	req.Header.Set("X-User-Id", p.UserID)
	req.Header.Set("X-Organization-Id", p.OrgID)
	client := http.Client{Transport: s.VideoTransport, Timeout: 45 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	resp, err := client.Do(req)
	if err != nil {
		return Task{}, false, 503, unavailable
	}
	defer resp.Body.Close()
	var rpc struct {
		Result struct {
			Receipt videoReceipt `json:"structuredContent"`
			Failed  bool         `json:"isError"`
		}
	}
	if resp.StatusCode != 200 || json.NewDecoder(io.LimitReader(resp.Body, 65536)).Decode(&rpc) != nil {
		return Task{}, false, 503, unavailable
	}
	receipt := rpc.Result.Receipt
	if receipt.Status >= 400 && receipt.Status < 600 && receipt.Error != "" {
		return Task{}, false, receipt.Status, errors.New(receipt.Error)
	}
	if rpc.Result.Failed || receipt.Status != 200 || receipt.ID == "" {
		return Task{}, false, 503, unavailable
	}
	t, err := s.Ledger.Get(p.OrgID, receipt.ID)
	if err != nil || t.Hidden || t.UserID != p.UserID || t.ProjectID != project || t.IdempotencyKey != key {
		return Task{}, false, 503, unavailable
	}
	return t, receipt.Replay, 0, nil
}

// This route is private to Video MCP and is never registered with Studio.
func (s *Server) videoCallback(w http.ResponseWriter, r *http.Request) {
	token := os.Getenv("TELA_CALLBACK_TOKEN")
	if present, ok := dashboard.BearerMatches(r, token); token == "" || !present || !ok {
		w.WriteHeader(401)
		return
	}
	p := principal{UserID: r.Header.Get("X-User-Id"), OrgID: r.Header.Get("X-Organization-Id"), ProjectID: r.Header.Get("X-Project-Id")}
	var call struct {
		FixedInputs map[string]string `json:"fixed_inputs"`
		Arguments   map[string]any
		Source      string
		Key         string `json:"idempotency_key"`
	}
	if p.UserID == "" || p.OrgID == "" || p.ProjectID == "" || json.NewDecoder(io.LimitReader(r.Body, 128<<10)).Decode(&call) != nil || call.Arguments["project_id"] != p.ProjectID || (call.Source != "ui" && call.Source != "mcp") {
		w.WriteHeader(400)
		return
	}
	t, replay, status, err := s.submitLocal(r.Context(), call.Source, p, "tela.render", call.Key, call.Arguments, call.FixedInputs)
	if err != nil {
		writeJSON(w, 200, videoReceipt{Status: status, Error: err.Error()})
		return
	}
	if t.UserID != p.UserID || t.Hidden {
		w.WriteHeader(403)
		return
	}
	writeJSON(w, 200, videoReceipt{ID: t.TaskID, Status: 200, Replay: replay})
}

// videoMaterials is the private execution bridge. Validate access again even
// when the caller only wants the current byte offset after a restart.
func (s *Server) videoMaterials(w http.ResponseWriter, r *http.Request) {
	token := os.Getenv("TELA_CALLBACK_TOKEN")
	if present, ok := dashboard.BearerMatches(r, token); token == "" || !present || !ok {
		w.WriteHeader(401)
		return
	}
	p := principal{UserID: r.Header.Get("X-User-Id"), OrgID: r.Header.Get("X-Organization-Id"), ProjectID: r.Header.Get("X-Project-Id")}
	if p.UserID == "" || p.OrgID == "" || p.ProjectID == "" || !s.Profile.ProjectScopedReads || s.stopped(r.Context()) {
		w.WriteHeader(403)
		return
	}
	if code, err := s.taskProjectAccess(r.Context(), p, p.ProjectID, ""); err != nil {
		w.WriteHeader(code)
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	var chunk engine.TelaChunk
	if json.NewDecoder(http.MaxBytesReader(w, r.Body, 600<<10)).Decode(&chunk) != nil {
		w.WriteHeader(400)
		return
	}
	owner := "video\x00" + p.OrgID + "\x00" + p.UserID
	if len(chunk.Data) == 0 {
		offset, err := s.uploads.Offset(owner, p.ProjectID, chunk)
		if err != nil {
			w.WriteHeader(404)
			return
		}
		writeJSON(w, 200, map[string]int{"offset": offset})
		return
	}
	session, id, err := s.uploads.Append(owner, p.ProjectID, chunk)
	if err != nil {
		w.WriteHeader(400)
		return
	}
	writeJSON(w, 200, map[string]any{"session": session, "id": id, "offset": chunk.Offset + len(chunk.Data)})
}

// videoHistory is only available to the Video service. Resolve each project's
// ACL once per request, without changing the project-required Studio list.
func (s *Server) videoHistory(w http.ResponseWriter, r *http.Request) {
	token := os.Getenv("TELA_CALLBACK_TOKEN")
	if present, ok := dashboard.BearerMatches(r, token); token == "" || !present || !ok {
		w.WriteHeader(401)
		return
	}
	p := principal{UserID: strings.TrimSpace(r.Header.Get("X-User-Id")), OrgID: strings.TrimSpace(r.Header.Get("X-Organization-Id")), ProjectID: strings.TrimSpace(r.Header.Get("X-Project-Id"))}
	if p.UserID == "" || p.OrgID == "" || !s.Profile.ProjectScopedReads {
		w.WriteHeader(403)
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	allowed := map[string]bool{}
	rows := []Task{}
	for _, t := range s.Ledger.List(p.OrgID, p.ProjectID) {
		if t.ProjectID == "" || t.Hidden || t.AppID != "tela" || t.Tool != "tela.render" {
			continue
		}
		if _, ok := allowed[t.ProjectID]; !ok {
			code, err := s.taskProjectAccess(r.Context(), p, t.ProjectID, "")
			if code == 503 {
				w.WriteHeader(code)
				return
			}
			allowed[t.ProjectID] = err == nil
		}
		if !allowed[t.ProjectID] {
			continue
		}
		params := map[string]any{}
		for _, k := range []string{"prompt", "width", "height", "seconds", "mode"} {
			params[k] = t.Params[k]
		}
		view := dashboardTask(t)
		rows = append(rows, Task{TaskID: t.TaskID, AppID: t.AppID, Tool: t.Tool, ProjectID: t.ProjectID, OrganizationID: t.OrganizationID, UserID: t.UserID, Status: view.Status, CreatedAt: t.CreatedAt, UpdatedAt: t.UpdatedAt, OutputArtifact: view.OutputArtifact, Params: params,
			FixedMediaID: view.FixedMediaID, ArchivePending: view.ArchivePending, StageOutputs: view.StageOutputs})
	}
	writeJSON(w, 200, map[string]any{"items": rows})
}

func (s *Server) removeTasks(w http.ResponseWriter, r *http.Request, p principal) {
	crossProject := s.Profile.StatusTool == "videoh3.status" && p.ProjectID == ""
	project := p.ProjectID
	if !crossProject {
		var code int
		var err error
		project, code, err = s.telaProjectScope(r, p)
		if err != nil {
			writeErr(w, code, errCode(err), err.Error())
			return
		}
		if status, err := s.taskProjectAccess(r.Context(), p, project, ""); err != nil {
			writeErr(w, status, errCode(err), err.Error())
			return
		}
	}
	var body struct {
		Items []struct {
			ID     string
			Status string
		}
	}
	if json.NewDecoder(io.LimitReader(r.Body, 65536)).Decode(&body) != nil || len(body.Items) < 1 || len(body.Items) > 500 {
		writeErr(w, 400, "INVALID_ARGUMENT", "invalid removal")
		return
	}
	removed := 0
	removedIDs := []string{}
	reasons := []string{}
	checkedProjects := map[string]bool{}
	now := time.Now().UTC()
	for _, item := range body.Items {
		reasons = append(reasons, item.ID+" 权限、状态已变化或记录不可用")
		allowStuckActive := s.Profile.StatusTool == "videoh3.status" && (item.Status == "queued" || item.Status == "running")
		if item.Status != "failed" && item.Status != "cancelled" && !(len(body.Items) == 1 && item.Status == "succeeded") && !allowStuckActive {
			continue
		}
		t, err := s.Ledger.Get(p.OrgID, item.ID)
		if err != nil || t.Status != item.Status || t.Hidden {
			continue
		}
		if crossProject {
			if t.ProjectID == "" || t.UserID != p.UserID {
				continue
			}
			if _, ok := checkedProjects[t.ProjectID]; !ok {
				code, err := s.taskProjectAccess(r.Context(), p, t.ProjectID, "")
				if code == http.StatusServiceUnavailable {
					writeErr(w, code, errCode(err), err.Error())
					return
				}
				checkedProjects[t.ProjectID] = err == nil
			}
			if !checkedProjects[t.ProjectID] {
				continue
			}
		} else if t.ProjectID != project {
			continue
		}
		if allowStuckActive {
			refTime, parseErr := time.Parse(time.RFC3339Nano, t.UpdatedAt)
			if parseErr != nil {
				refTime, parseErr = time.Parse(time.RFC3339Nano, t.CreatedAt)
			}
			timedOut := parseErr == nil && now.Sub(refTime) >= time.Hour
			if !t.CancelRequested && t.Stage != "canceling" && !timedOut {
				continue
			}
		}
		changed := false
		_, err = s.Ledger.Update(item.ID, func(t *Task) {
			if !t.Hidden && t.OrganizationID == p.OrgID && (crossProject || t.ProjectID == project) && t.Status == item.Status {
				t.Hidden = true
				changed = true
			}
		})
		if err == nil && changed {
			removed++
			removedIDs = append(removedIDs, item.ID)
			reasons = reasons[:len(reasons)-1]
		}
	}
	writeJSON(w, 200, map[string]any{"reasons": reasons, "removed": removed, "removed_ids": removedIDs, "skipped": len(body.Items) - removed})
}
