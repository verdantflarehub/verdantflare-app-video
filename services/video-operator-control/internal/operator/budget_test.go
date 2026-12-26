package operator_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/tela"
)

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
