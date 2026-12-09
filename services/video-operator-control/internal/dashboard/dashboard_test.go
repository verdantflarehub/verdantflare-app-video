package dashboard_test

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/dashboard"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
)

// Patterns copied from verdantflare-service-control internal/control/studio_registry.go
// and verdantflare-studio internal/mcp/gateway.go.
var (
	studioIdentifierPattern  = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`)
	studioServiceNamePattern = regexp.MustCompile(`^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$`)
	studioTokenEnvPattern    = regexp.MustCompile(`^STUDIO_APP_[A-Z0-9_]+_TOKEN$`)
	studioHexDigestPattern   = regexp.MustCompile(`^[a-f0-9]{64}$`)
	studioEntryCharsPattern  = regexp.MustCompile(`^[A-Za-z0-9._/-]+$`)
	studioMCPToolPattern     = regexp.MustCompile(`^[a-z][a-z0-9_-]*\.[a-z0-9][a-z0-9._-]*$`)
	gatewayToolPattern       = regexp.MustCompile(`^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$`)
	studioParamNamePattern   = regexp.MustCompile(`^[A-Za-z0-9_]{1,64}$`)
)

type backendFile struct {
	Origin          string `json:"origin"`
	TokenEnv        string `json:"tokenEnv"`
	DeclarationPath string `json:"declarationPath"`
	IndexPath       string `json:"indexPath"`
	AssetPath       string `json:"assetPath"`
	AssetPrefix     string `json:"assetPrefix"`
}

type ruleFile struct {
	Method         string `json:"method"`
	Path           string `json:"path"`
	UpstreamPath   string `json:"upstreamPath"`
	MaxBody        int    `json:"maxBody"`
	TimeoutSeconds int    `json:"timeoutSeconds,omitempty"`
	RequireManage  bool   `json:"requireManage,omitempty"`
}

type registrationFile struct {
	AppAPIPolicyRef string      `json:"appApiPolicyRef"`
	Backend         backendFile `json:"backend"`
	Grants          []string    `json:"grants"`
	Rules           []ruleFile  `json:"rules"`
	InstanceEntries []any       `json:"instanceEntries,omitempty"`
	MCP             *struct {
		Service string   `json:"service"`
		Tools   []string `json:"tools"`
	} `json:"mcp,omitempty"`
}

type declarationFile struct {
	SchemaVersion int    `json:"schemaVersion"`
	AppID         string `json:"appId"`
	AppVersion    string `json:"appVersion"`
	Dashboard     *struct {
		EntryRef             string   `json:"entryRef"`
		ArtifactDigest       string   `json:"artifactDigest"`
		Adapter              string   `json:"adapter"`
		SDKMajor             int      `json:"sdkMajor"`
		MinimumSDKVersion    string   `json:"minimumSdkVersion"`
		RequiredCapabilities []string `json:"requiredCapabilities"`
		OptionalCapabilities []string `json:"optionalCapabilities"`
		AppAPIPolicyRef      string   `json:"appApiPolicyRef"`
		KeepAlive            bool     `json:"keepAlive"`
	} `json:"dashboard"`
}

type indexFile struct {
	SchemaVersion int               `json:"schemaVersion"`
	Files         map[string]string `json:"files"`
}

func strict(t *testing.T, raw []byte, dst any) {
	t.Helper()
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		t.Fatalf("strict decode: %v\n%s", err, raw)
	}
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		t.Fatalf("trailing data after JSON value")
	}
}

func hexSum(raw []byte) string { s := sha256.Sum256(raw); return hex.EncodeToString(s[:]) }

// validStudioPath mirrors studio_registry.go validStudioPath.
func validStudioPath(p string) bool {
	if !strings.HasPrefix(p, "/") || len(p) > 512 || strings.ContainsAny(p, "?#\\ \t\r\n%") {
		return false
	}
	if p == "/" {
		return true
	}
	if strings.HasSuffix(p, "/") || strings.Contains(p, "//") {
		return false
	}
	for _, seg := range strings.Split(p[1:], "/") {
		if seg == "" || seg == "." || seg == ".." {
			return false
		}
		if strings.HasPrefix(seg, ":") {
			if !studioParamNamePattern.MatchString(seg[1:]) {
				return false
			}
			continue
		}
		for _, r := range seg {
			if !((r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '.' || r == '_' || r == '-') {
				return false
			}
		}
	}
	return true
}

func overlap(a, b string) bool {
	pa, pb := strings.Split(a, "/"), strings.Split(b, "/")
	if len(pa) != len(pb) {
		return false
	}
	for i := range pa {
		if strings.HasPrefix(pa[i], ":") || strings.HasPrefix(pb[i], ":") {
			continue
		}
		if pa[i] != pb[i] {
			return false
		}
	}
	return true
}

func TestAssetIndexCoversEmbeddedFiles(t *testing.T) {
	var idx indexFile
	strict(t, dashboard.AssetIndex(), &idx)
	if idx.SchemaVersion != 1 || len(idx.Files) != len(dashboard.Names()) || len(idx.Files) > 256 {
		t.Fatalf("index = %+v", idx)
	}
	for _, name := range dashboard.Names() {
		raw, _ := dashboard.File(name)
		if idx.Files[name] != hexSum(raw) || !studioHexDigestPattern.MatchString(idx.Files[name]) {
			t.Fatalf("%s digest mismatch", name)
		}
		if !studioEntryCharsPattern.MatchString(name) || !validStudioPath("/"+name) || dashboard.ContentType(name) == "" {
			t.Fatalf("%s is not a Studio-servable asset", name)
		}
		if bytes.Contains(raw, []byte("\r\n")) {
			t.Fatalf("%s has CRLF line endings; digests would differ across checkouts", name)
		}
	}
	if _, ok := idx.Files[strings.TrimPrefix(dashboard.EntryRef, dashboard.AssetPrefix)]; !ok {
		t.Fatal("entry not indexed")
	}
	if dashboard.ArtifactDigest() != "sha256:"+hexSum(dashboard.AssetIndex()) {
		t.Fatal("artifactDigest must be the SHA-256 of the raw asset-index bytes")
	}
	if !bytes.Equal(dashboard.AssetIndex(), dashboard.AssetIndex()) {
		t.Fatal("asset index is not deterministic")
	}
}

func TestBundlesPassControlStudioRegistryRules(t *testing.T) {
	for _, p := range profiles.All() {
		t.Run(p.AppID, func(t *testing.T) {
			rel := p.Release()
			var reg registrationFile
			strict(t, dashboard.Registration(rel), &reg)
			var decl declarationFile
			strict(t, dashboard.Declaration(rel), &decl)

			// registration basics
			if !studioIdentifierPattern.MatchString(reg.AppAPIPolicyRef) || reg.Grants == nil || reg.Rules == nil || len(reg.Rules) > 128 {
				t.Fatalf("registration header: %+v", reg)
			}
			// backend: 5-label origin, port, paths
			u, err := url.Parse(reg.Backend.Origin)
			if err != nil {
				t.Fatal(err)
			}
			labels := strings.Split(u.Hostname(), ".")
			if len(labels) != 5 || labels[1] != "verdantflare-app" || labels[2] != "svc" || labels[3] != "cluster" || labels[4] != "local" ||
				!studioServiceNamePattern.MatchString(labels[0]) || labels[0] != p.AppID+"-control" || u.Port() != "8080" || u.Scheme != "http" ||
				u.Path != "" || u.RawQuery != "" || u.User != nil {
				t.Fatalf("origin %q", reg.Backend.Origin)
			}
			b := reg.Backend
			if !studioTokenEnvPattern.MatchString(b.TokenEnv) || !validStudioPath(b.DeclarationPath) || !validStudioPath(b.IndexPath) ||
				strings.Contains(b.DeclarationPath+b.IndexPath+b.AssetPath, ":") || !strings.HasSuffix(b.AssetPath, "/") ||
				!validStudioPath(strings.TrimSuffix(b.AssetPath, "/")) || !strings.HasSuffix(b.AssetPrefix, "/") ||
				!studioEntryCharsPattern.MatchString(b.AssetPrefix) || !validStudioPath("/"+strings.TrimSuffix(b.AssetPrefix, "/")) {
				t.Fatalf("backend %+v", b)
			}
			seen := map[string]bool{}
			for _, g := range reg.Grants {
				if !studioIdentifierPattern.MatchString(g) || seen[g] {
					t.Fatalf("grant %q", g)
				}
				seen[g] = true
			}
			for i, r := range reg.Rules {
				if !slices.Contains([]string{"GET", "POST", "PUT", "PATCH", "DELETE"}, r.Method) || !validStudioPath(r.Path) || !validStudioPath(r.UpstreamPath) ||
					r.MaxBody < 0 || r.MaxBody > 1<<20 || (r.Method == "GET" && r.MaxBody != 0) || (r.TimeoutSeconds != 0 && (r.TimeoutSeconds < 1 || r.TimeoutSeconds > 60)) {
					t.Fatalf("rule %+v", r)
				}
				for _, o := range reg.Rules[i+1:] {
					if o.Method == r.Method && overlap(r.Path, o.Path) {
						t.Fatalf("overlapping rules %s %s / %s", r.Method, r.Path, o.Path)
					}
				}
			}
			// mcp: pure Service name + tools
			if reg.MCP == nil || reg.MCP.Service != labels[0] || strings.Contains(reg.MCP.Service, ":") || len(reg.MCP.Tools) == 0 {
				t.Fatalf("mcp %+v", reg.MCP)
			}
			for _, tool := range reg.MCP.Tools {
				if !studioMCPToolPattern.MatchString(tool) || !gatewayToolPattern.MatchString(tool) {
					t.Fatalf("tool %q", tool)
				}
			}
			// declaration binding
			d := decl.Dashboard
			if decl.SchemaVersion != 1 || d == nil || decl.AppID != p.AppID || decl.AppVersion != p.AppVersion ||
				d.ArtifactDigest != dashboard.ArtifactDigest() || d.AppAPIPolicyRef != reg.AppAPIPolicyRef ||
				!strings.HasPrefix(d.EntryRef, b.AssetPrefix) || d.Adapter != "wujie" || d.SDKMajor != 1 || d.MinimumSDKVersion != "1.1.0" ||
				d.RequiredCapabilities == nil || d.OptionalCapabilities == nil {
				t.Fatalf("declaration %+v %+v", decl, d)
			}
			for _, c := range d.RequiredCapabilities {
				if !slices.Contains(reg.Grants, c) {
					t.Fatalf("required capability %q not granted", c)
				}
			}
		})
	}
}

func TestHandlerAuthAndBytes(t *testing.T) {
	p := profiles.LipSyncProfile()
	token := strings.Repeat("k", 40)
	h := dashboard.NewHandler(p.Release(), token)
	get := func(h http.Handler, path, auth string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodGet, path, nil)
		if auth != "" {
			req.Header.Set("Authorization", auth)
		}
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		return rec
	}
	if rec := get(dashboard.NewHandler(p.Release(), ""), dashboard.DeclarationPath, "Bearer "+token); rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("unconfigured token: %d", rec.Code)
	}
	if rec := get(dashboard.NewHandler(p.Release(), "short"), dashboard.DeclarationPath, "Bearer short"); rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("short token must count as unconfigured: %d", rec.Code)
	}
	for _, auth := range []string{"", "Bearer " + strings.Repeat("x", 40), token, "Basic " + token} {
		if rec := get(h, dashboard.DeclarationPath, auth); rec.Code != http.StatusUnauthorized {
			t.Fatalf("auth %q: %d", auth, rec.Code)
		}
	}
	rec := get(h, dashboard.DeclarationPath, "Bearer "+token)
	if rec.Code != 200 || rec.Header().Get("Content-Type") != "application/json; charset=utf-8" || !bytes.Equal(rec.Body.Bytes(), dashboard.Declaration(p.Release())) {
		t.Fatalf("declaration: %d %s", rec.Code, rec.Header().Get("Content-Type"))
	}
	rec = get(h, dashboard.IndexPath, "Bearer "+token)
	if rec.Code != 200 || !bytes.Equal(rec.Body.Bytes(), dashboard.AssetIndex()) {
		t.Fatalf("index: %d", rec.Code)
	}
	var idx indexFile
	_ = json.Unmarshal(rec.Body.Bytes(), &idx)
	for name, digest := range idx.Files {
		rec := get(h, dashboard.AssetPath+name, "Bearer "+token)
		mime := strings.TrimSpace(strings.Split(rec.Header().Get("Content-Type"), ";")[0])
		if rec.Code != 200 || hexSum(rec.Body.Bytes()) != digest || !slices.Contains([]string{"text/html", "text/javascript", "text/css"}, mime) {
			t.Fatalf("asset %s: %d %s", name, rec.Code, mime)
		}
	}
	if rec := get(h, dashboard.AssetPath+"../go.mod", "Bearer "+token); rec.Code != http.StatusNotFound {
		t.Fatalf("traversal: %d", rec.Code)
	}
	req := httptest.NewRequest(http.MethodPost, dashboard.DeclarationPath, nil)
	req.Header.Set("Authorization", "Bearer "+token)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST: %d", w.Code)
	}
}

// marketCharts locates verdantflare-market/charts next to this repository
// (override with VF_MARKET_CHARTS_DIR).
func marketCharts(t *testing.T) string {
	if dir := os.Getenv("VF_MARKET_CHARTS_DIR"); dir != "" {
		return dir
	}
	dir, _ := filepath.Abs(filepath.Join("..", "..", "..", "..", "..", "verdantflare-market", "charts"))
	if _, err := os.Stat(dir); err != nil {
		t.Skipf("market charts not found at %s", dir)
	}
	return dir
}

func TestChartStudioBundlesAreByteIdentical(t *testing.T) {
	charts := marketCharts(t)
	verifiedCount := 0
	for _, p := range profiles.All() {
		chart, err := os.ReadFile(filepath.Join(charts, p.AppID, "Chart.yaml"))
		if err != nil {
			t.Fatal(err)
		}
		matchesAppVer := regexp.MustCompile(`(?m)^appVersion:\s*"?` + regexp.QuoteMeta(p.AppVersion) + `"?\s*$`).Match(chart)
		if !matchesAppVer {
			if p.AppID == profiles.EngineClusterAppID {
				t.Fatalf("%s Chart.yaml appVersion != profile %s", p.AppID, p.AppVersion)
			}
			t.Logf("skipping %s studio parity until chart bumps to appVersion %s", p.AppID, p.AppVersion)
			continue
		}
		for name, want := range dashboard.Bundle(p.Release()) {
			got, err := os.ReadFile(filepath.Join(charts, p.AppID, "studio", name))
			if err != nil {
				t.Fatalf("%s/%s: %v", p.AppID, name, err)
			}
			if !bytes.Equal(got, want) {
				t.Fatalf("%s/studio/%s drifted from the image bytes: run go run ./cmd/studio-export -charts <charts> -app %s", p.AppID, name, p.AppID)
			}
		}
		verifiedCount++
	}
	if verifiedCount == 0 {
		t.Fatal("expected at least video-engine-cluster chart studio bundle to be verified")
	}
}
