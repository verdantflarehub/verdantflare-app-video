package operator_test

import (
	"context"
	"encoding/json"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/tela"
)

func (allowProject) VerifyBudgetAccess(context.Context, string, string, string, bool) error {
	return nil
}

func TestOperatorQuoteParity(t *testing.T) {
	inv := tela.Inventory{Version: "0.5.22", GPU: "test", Driver: "test", Models: map[string]tela.Model{}}
	for _, k := range []string{"fl2va_lora", "ref2va_lora", "fl2va", "ref2va", "video_vae", "audio_vae", "text_encoder"} {
		inv.Models[k] = tela.Model{SHA256: strings.Repeat("a", 64), Available: true}
	}
	path := filepath.Join(t.TempDir(), "test.json")
	data, err := json.Marshal(inv)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	data, err = os.ReadFile("../../../video-mcp-server/tests/operator_budget_cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Operator, Source string
		Args, Basis      map[string]any
	}
	if err = json.Unmarshal(data, &cases); err != nil {
		t.Fatal(err)
	}
	tested := 0
	for _, profile := range append(profiles.All(), profiles.TelaProfile(path)) {
		stopped := true
		s, j := newServer(profile, nil, &stopped)
		s.ProjectACL = allowProject{}
		name := profile.BudgetTool().Name
		if !strings.Contains(do(s, "POST", "/mcp", `{"jsonrpc":"2.0","id":1,"method":"tools/list"}`, nil).Body.String(), name) {
			t.Fatal(name)
		}
		for _, tc := range cases {
			if tc.Source != profile.AppID {
				continue
			}
			tested++
			tc.Args["project_id"] = "prj"
			if tc.Source == "tela" {
				tc.Args["revision"] = inv.Revision()
			}
			w := do(s, "POST", "/mcp", mcpCall(name, map[string]any{"tool": tc.Operator, "arguments": tc.Args}), user)
			var rpc struct {
				Result struct {
					StructuredContent struct {
						Basis          map[string]any
						Status, Reason string
						Points         json.RawMessage
						Items          []map[string]any
					}
				}
			}
			if err := json.Unmarshal(w.Body.Bytes(), &rpc); err != nil {
				t.Fatal(err)
			}
			q := rpc.Result.StructuredContent
			items := []map[string]any{{"source": tc.Source, "unit": nil, "amount": nil}}
			if w.Code != 200 || !reflect.DeepEqual(q.Basis, tc.Basis) ||
				q.Status != "unknown" || q.Reason != "rate_unknown" || string(q.Points) != "null" ||
				!reflect.DeepEqual(q.Items, items) || strings.Contains(w.Body.String(), "private") ||
				strings.Contains(w.Body.String(), "vfa1_") {
				t.Errorf("%s %s", tc.Operator, w.Body.String())
			}
		}
		if len(j.Snapshot()) != 0 || len(s.Ledger.List("org-1", "prj")) != 0 {
			t.Fatal("execution side effects")
		}
	}
	if tested != len(cases) || tested == 0 {
		t.Fatal(tested)
	}
}

func TestBudgetAccessTransport(t *testing.T) {
	stopped := true
	s, j := newServer(profiles.MotionTransferProfile(), nil, &stopped)
	args := map[string]any{"project_id": "prj", "source_artifact_id": "src", "character_image_artifact_id": "char"}
	var calls atomic.Int32
	var mode atomic.Value
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var in map[string]any
		if r.Method != "POST" || r.URL.Path != "/internal/v1/project/budget_access" ||
			r.Header.Get("X-Project-Id") != "prj" || r.Header.Get("X-User-Id") != "u1" || r.Header.Get("X-Organization-Id") != "org-1" ||
			r.Header.Get("Authorization") != "Bearer test" || json.NewDecoder(r.Body).Decode(&in) != nil ||
			in["project_id"] != "prj" {
			t.Error("unexpected preflight")
		}
		write, ok := in["require_write"].(bool)
		if ok != write || write != (mode.Load() == "write") || !write && len(in) != 1 || write && len(in) != 2 {
			t.Error("wrong permission")
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Request-Id", r.Header.Get("X-Request-Id"))
		basis := map[string]any{"count": 1, "operation": "open", "require_write": write}
		switch mode.Load() {
		case "deny":
			w.WriteHeader(403)
			return
		case "redirect":
			http.Redirect(w, r, "/internal/v1/project/open", 307)
			return
		case "missing":
			delete(basis, "require_write")
		case "mismatch":
			basis["require_write"] = !write
		case "wrong request":
			w.Header().Set("X-Request-Id", "wrong")
		}
		json.NewEncoder(w).Encode(map[string]any{"tool": "project.open", "basis": basis, "status": "free", "items": []any{}, "reason": nil, "points": nil, "estimated_at": "2026-12-26T12:00:00Z"})
	}))
	defer server.Close()
	s.ProjectACL = &operator.AppProjectVerifier{BaseURL: server.URL, ServiceToken: "test"}
	for _, tc := range []struct {
		name string
		want int
	}{
		{"write", 200}, {"read", 200}, {"deny", 403}, {"redirect", 503}, {"missing", 503}, {"mismatch", 503}, {"wrong request", 503},
	} {
		mode.Store(tc.name)
		tool := "h3motion.preflight"
		if tc.name == "write" {
			tool = "h3motion.transfer"
		}
		before := calls.Load()
		w := do(s, "POST", "/mcp", mcpCall("h3motion.budget", map[string]any{"tool": tool, "arguments": args}), user)
		if w.Code != tc.want || calls.Load() != before+1 {
			t.Fatalf("%s status=%d calls=%d", tc.name, w.Code, calls.Load()-before)
		}
	}
	if len(j.Snapshot()) != 0 || len(s.Ledger.List("org-1", "prj")) != 0 {
		t.Fatal("quote changed execution state")
	}
}

func TestBudgetFieldsNeverEnterVideoQueue(t *testing.T) {
	for _, pr := range append(profiles.All(), profiles.TelaProfile("")) {
		stopped := true
		s, j := newServer(pr, nil, &stopped)
		for _, key := range []string{"budget_limit", "budget_unit", "budget_per_call", "price_ceiling", "total_budget", "points", "platform_points", "budget", "quote_id", "approval", "approved", "approval_id", "budget_approved"} {
			args := map[string]any{key: nil}
			nested, _ := json.Marshal(map[string]any{"tool": pr.Tools[0].Name, "arguments": args})
			outer, _ := json.Marshal(args)
			for _, tc := range []struct{ path, raw, field string }{
				{"/api/v1/tasks", string(outer), key}, {"/api/v1/tasks", string(nested), "arguments." + key}, {"/mcp", mcpCall(pr.Tools[0].Name, args), key},
			} {
				w := do(s, "POST", tc.path, tc.raw, user)
				if w.Code != 400 || !strings.Contains(w.Body.String(), "unsupported_parameter") || !strings.Contains(w.Body.String(), `"field":"`+tc.field+`"`) {
					t.Fatal(pr.AppID, tc.field, w.Code, w.Body.String())
				}
			}
		}
		if len(j.Snapshot()) != 0 || len(s.Ledger.List("org-1", "")) != 0 {
			t.Fatal("task created")
		}
	}
}

func TestTelaBudgetCallbackRejectsRemovedFields(t *testing.T) {
	token := strings.Repeat("r", 48)
	t.Setenv("TELA_CALLBACK_TOKEN", token)
	stopped := true
	s, j := newServer(profiles.TelaProfile(""), nil, &stopped)
	headers := map[string]string{"X-User-Id": "u1", "X-Organization-Id": "org-1", "X-Project-Id": "prj", "Authorization": "Bearer " + token}
	w := do(s, "POST", "/internal/video/render", `{"source":"mcp","arguments":{"project_id":"prj","budget_limit":"private"}}`, headers)
	if w.Code != 200 || !strings.Contains(w.Body.String(), "unsupported_parameter: budget_limit") || strings.Contains(w.Body.String(), "private") || len(j.Snapshot()) != 0 || len(s.Ledger.List("org-1", "prj")) != 0 {
		t.Fatal(w.Code, w.Body.String())
	}
}
