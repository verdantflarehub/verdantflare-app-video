package operator_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
)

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
