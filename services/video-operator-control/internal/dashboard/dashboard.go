// Package dashboard owns the operator's embedded two-tab dashboard and its
// Studio AppDashboard publication contract:
//
//   - asset-index.json: {"schemaVersion":1,"files":{<relative path>: <hex sha256>}}
//     over the embedded web/ files; its raw-byte SHA-256 is the artifactDigest.
//   - dashboard-declaration.json: schemaVersion 1 wujie declaration bound to
//     (appId, appVersion, appApiPolicyRef, artifactDigest).
//   - registration.json: Control studio_registry.go registration (backend,
//     grants, rules, mcp).
//
// The bytes are generated deterministically from the embedded files and the
// operator profile, so the image serves exactly the bytes that
// cmd/studio-export writes into the Market Chart studio/ directory (Control
// pins declarationDigest/artifactDigest at release registration and Studio
// re-checks both digests on every fetch).
package dashboard

import (
	"bytes"
	"crypto/sha256"
	"crypto/subtle"
	"embed"
	"encoding/hex"
	"encoding/json"
	"io/fs"
	"net/http"
	"sort"
	"strings"
)

//go:embed web
var webFS embed.FS

// Studio backend contract constants (see registration.json backend).
const (
	AssetPrefix     = "dashboard/"
	EntryRef        = AssetPrefix + "index.html"
	DeclarationPath = "/studio/dashboard-declaration.json"
	IndexPath       = "/studio/asset-index.json"
	AssetPath       = "/studio/assets/"
	Namespace       = "verdantflare-app"
	Port            = "8080"
	// MinTokenLength mirrors Studio RegisteredSource.internalRequest.
	MinTokenLength = 32
)

//go:embed tela
var telaFS embed.FS

var files = mustLoad()
var telaFiles = loadAssets(telaFS, "tela")

func assetsFor(appID string) map[string][]byte {
	if appID == "tela" {
		return telaFiles
	}
	return files
}
func AppFile(appID, name string) ([]byte, bool) { raw, ok := assetsFor(appID)[name]; return raw, ok }

func mustLoad() map[string][]byte { return loadAssets(webFS, "web") }
func loadAssets(src embed.FS, dir string) map[string][]byte {
	out := map[string][]byte{}
	err := fs.WalkDir(src, dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		raw, err := src.ReadFile(p)
		if err != nil {
			return err
		}
		out[strings.TrimPrefix(p, dir+"/")] = raw
		return nil
	})
	if err != nil {
		panic(err)
	}
	return out
}

// Names lists the embedded dashboard files (relative, sorted).
func Names() []string {
	out := make([]string, 0, len(files))
	for k := range files {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// File returns one embedded dashboard file.
func File(name string) ([]byte, bool) {
	raw, ok := files[name]
	return raw, ok
}

// ContentType returns the MIME type Studio accepts for a dashboard asset
// ("" = not servable through Studio).
func ContentType(name string) string {
	switch {
	case strings.HasSuffix(name, ".html"):
		return "text/html; charset=utf-8"
	case strings.HasSuffix(name, ".mjs"), strings.HasSuffix(name, ".js"):
		return "text/javascript; charset=utf-8"
	case strings.HasSuffix(name, ".css"):
		return "text/css; charset=utf-8"
	}
	return ""
}

func hexSum(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

// AssetIndex returns the canonical asset-index.json bytes.
func AssetIndex() []byte { return assetIndex("") }
func assetIndex(appID string) []byte {
	index := map[string]string{}
	for name, raw := range assetsFor(appID) {
		index[name] = hexSum(raw)
	}
	// encoding/json sorts map keys; struct field order is fixed.
	raw, err := json.Marshal(struct {
		SchemaVersion int               `json:"schemaVersion"`
		Files         map[string]string `json:"files"`
	}{1, index})
	if err != nil {
		panic(err)
	}
	return raw
}

// ArtifactDigest is "sha256:" + hex(sha256(asset-index.json bytes)).
func ArtifactDigest() string { return "sha256:" + hexSum(AssetIndex()) }

// Release identifies one operator app version.
type Release struct {
	AppID      string
	AppVersion string
	// ServiceName is the Chart-rendered control-plane Service (backend + MCP).
	ServiceName string
	// Tools are the MCP tool names declared in studio.mcp.tools.
	Tools []string
}

// TokenEnv is the Studio credential variable for an app: STUDIO_APP_<APP_ID>_TOKEN.
func TokenEnv(appID string) string {
	return "STUDIO_APP_" + strings.ToUpper(strings.ReplaceAll(appID, "-", "_")) + "_TOKEN"
}

// PolicyRef is the appApiPolicyRef shared by declaration and registration.
func PolicyRef(appID string) string { return appID + "-operator-v1" }

// Origin is the 5-label in-cluster backend origin required by Control.
func Origin(service string) string {
	return "http://" + service + "." + Namespace + ".svc.cluster.local:" + Port
}

// MCPEndpoint is the runtime MCP endpoint registered in etcd.
func MCPEndpoint(service string) string { return Origin(service) + "/mcp" }

// Grants requested by the dashboard (must be within the Hub capability policy).
var Grants = []string{"app.request"}

func dashboardGrants(app string) []string {
	if app == "tela" {
		return []string{"app.request", "artifact.read", "artifact.write"}
	}
	return Grants
}

// Declaration returns the canonical dashboard-declaration.json bytes.
func Declaration(r Release) []byte {
	type page struct {
		EntryRef             string   `json:"entryRef"`
		ArtifactDigest       string   `json:"artifactDigest"`
		Adapter              string   `json:"adapter"`
		SDKMajor             int      `json:"sdkMajor"`
		MinimumSDKVersion    string   `json:"minimumSdkVersion"`
		RequiredCapabilities []string `json:"requiredCapabilities"`
		OptionalCapabilities []string `json:"optionalCapabilities"`
		AppAPIPolicyRef      string   `json:"appApiPolicyRef"`
		KeepAlive            bool     `json:"keepAlive"`
	}
	raw, err := json.Marshal(struct {
		SchemaVersion int    `json:"schemaVersion"`
		AppID         string `json:"appId"`
		AppVersion    string `json:"appVersion"`
		Dashboard     page   `json:"dashboard"`
	}{1, r.AppID, r.AppVersion, page{
		EntryRef: EntryRef, ArtifactDigest: "sha256:" + hexSum(assetIndex(r.AppID)), Adapter: "wujie", SDKMajor: 1, MinimumSDKVersion: "1.1.0",
		RequiredCapabilities: dashboardGrants(r.AppID), OptionalCapabilities: []string{}, AppAPIPolicyRef: PolicyRef(r.AppID), KeepAlive: true,
	}})
	if err != nil {
		panic(err)
	}
	return raw
}

// Rule mirrors Control domain.StudioRule.
type Rule struct {
	Method         string `json:"method"`
	Path           string `json:"path"`
	UpstreamPath   string `json:"upstreamPath"`
	MaxBody        int    `json:"maxBody"`
	TimeoutSeconds int    `json:"timeoutSeconds,omitempty"`
	RequireManage  bool   `json:"requireManage,omitempty"`
}

func same(method, path string, maxBody, timeout int, manage bool) Rule {
	return Rule{Method: method, Path: path, UpstreamPath: path, MaxBody: maxBody, TimeoutSeconds: timeout, RequireManage: manage}
}

// Rules are the dashboard app.request routes proxied by Studio. Studio sends
// no query strings, so engine monitor reads use path parameters.
func Rules() []Rule {
	return []Rule{
		same("GET", "/api/v1/profile", 0, 15, false),
		same("GET", "/api/v1/tasks", 0, 15, false),
		same("POST", "/api/v1/tasks", 64<<10, 30, false),
		same("GET", "/api/v1/tasks/:taskId", 0, 15, false),
		same("POST", "/api/v1/tasks/:taskId/cancel", 0, 15, false),
		same("GET", "/api/v1/engine/workloads", 0, 15, false),
		same("GET", "/api/v1/engine/workloads/:workload/status", 0, 15, false),
		same("GET", "/api/v1/engine/workloads/:workload/events", 0, 15, false),
		same("GET", "/api/v1/engine/workloads/:workload/logs", 0, 30, false),
		same("POST", "/api/v1/engine/workloads/:workload/start", 0, 60, true),
		same("POST", "/api/v1/engine/workloads/:workload/stop", 0, 60, true),
	}
}

// Registration returns the canonical studio/registration.json bytes.
func Registration(r Release) []byte {
	// Studio exposes only the published character-swap tools. Cancellation
	// remains available to the internal controller.
	if r.AppID == "video-minimax-h3-character-swap" {
		var published []string
		for _, name := range r.Tools {
			switch name {
			case "h3charswap.swap", "h3charswap.status", "h3charswap.budget":
				published = append(published, name)
			}
		}
		r.Tools = published
	}
	type backend struct {
		Origin          string `json:"origin"`
		TokenEnv        string `json:"tokenEnv"`
		DeclarationPath string `json:"declarationPath"`
		IndexPath       string `json:"indexPath"`
		AssetPath       string `json:"assetPath"`
		AssetPrefix     string `json:"assetPrefix"`
	}
	type mcp struct {
		Service string   `json:"service"`
		Tools   []string `json:"tools"`
	}
	rules := Rules()
	if r.AppID == "tela" {
		rules = append(rules, same("GET", "/api/v1/projects", 0, 15, false), same("POST", "/api/v1/tasks/remove", 65536, 30, false), same("GET", "/api/v1/materials", 0, 15, false))
		// Studio app.request only accepts paths, never query strings.
		for _, rule := range rules {
			suffix := strings.TrimPrefix(rule.Path, "/api/v1/")
			if suffix == "materials" || suffix == "tasks" || strings.HasPrefix(suffix, "tasks/") {
				rule.Path = "/api/v1/projects/:projectId/" + suffix
				rule.UpstreamPath = rule.Path
				rules = append(rules, rule)
			}
		}
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	err := enc.Encode(struct {
		AppAPIPolicyRef string   `json:"appApiPolicyRef"`
		Backend         backend  `json:"backend"`
		Grants          []string `json:"grants"`
		Rules           []Rule   `json:"rules"`
		MCP             mcp      `json:"mcp"`
	}{
		AppAPIPolicyRef: PolicyRef(r.AppID),
		Backend: backend{Origin: Origin(r.ServiceName), TokenEnv: TokenEnv(r.AppID), DeclarationPath: DeclarationPath,
			IndexPath: IndexPath, AssetPath: AssetPath, AssetPrefix: AssetPrefix},
		Grants: dashboardGrants(r.AppID),
		Rules:  rules,
		MCP:    mcp{Service: r.ServiceName, Tools: r.Tools},
	})
	if err != nil {
		panic(err)
	}
	return buf.Bytes()
}

// Bundle is the full studio/ directory for one release.
func Bundle(r Release) map[string][]byte {
	return map[string][]byte{
		"registration.json":          Registration(r),
		"dashboard-declaration.json": Declaration(r),
		"asset-index.json":           assetIndex(r.AppID),
	}
}

// ValidToken reports whether a configured Studio credential is usable.
func ValidToken(token string) bool {
	return len(token) >= MinTokenLength && !strings.ContainsAny(token, " \t\r\n")
}

// BearerMatches compares the request bearer with the configured token in
// constant time. ok=false when no Authorization header is present.
func BearerMatches(r *http.Request, token string) (present, match bool) {
	h := r.Header.Get("Authorization")
	if h == "" {
		return false, false
	}
	got, found := strings.CutPrefix(h, "Bearer ")
	if !found || !ValidToken(token) {
		return true, false
	}
	return true, subtle.ConstantTimeCompare([]byte(got), []byte(token)) == 1
}

// Handler serves the Studio dashboard endpoints of one release.
type Handler struct {
	appID       string
	Token       string
	declaration []byte
	index       []byte
}

// NewHandler binds the release bytes and the Studio credential.
func NewHandler(r Release, token string) *Handler {
	return &Handler{Token: token, declaration: Declaration(r), index: assetIndex(r.AppID), appID: r.AppID}
}

func writeErr(w http.ResponseWriter, status int, code string) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]string{"code": code, "errorCode": code})
}

func (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeErr(w, http.StatusMethodNotAllowed, "METHOD_NOT_ALLOWED")
		return
	}
	if !ValidToken(h.Token) {
		writeErr(w, http.StatusServiceUnavailable, "STUDIO_TOKEN_NOT_CONFIGURED")
		return
	}
	if _, ok := BearerMatches(r, h.Token); !ok {
		writeErr(w, http.StatusUnauthorized, "UNAUTHENTICATED")
		return
	}
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Cache-Control", "no-store")
	switch p := r.URL.Path; {
	case p == DeclarationPath:
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		_, _ = w.Write(h.declaration)
	case p == IndexPath:
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		_, _ = w.Write(h.index)
	case strings.HasPrefix(p, AssetPath):
		name := strings.TrimPrefix(p, AssetPath)
		raw, ok := AppFile(h.appID, name)
		ct := ContentType(name)
		if !ok || ct == "" {
			writeErr(w, http.StatusNotFound, "NOT_FOUND")
			return
		}
		w.Header().Set("Content-Type", ct)
		_, _ = w.Write(raw)
	default:
		writeErr(w, http.StatusNotFound, "NOT_FOUND")
	}
}
