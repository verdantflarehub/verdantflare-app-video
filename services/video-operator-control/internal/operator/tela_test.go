package operator_test

import (
	"context"
	"encoding/json"
	"errors"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/tela"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestTelaAdmission(t *testing.T) {
	path := filepath.Join(t.TempDir(), "env.json")
	profile := profiles.TelaProfile(path)
	stopped := false
	s, j := newServer(profile, profiles.SingleStagePlanner(profile.Workloads[0]), &stopped)
	mockVideo(t, s)
	s.ProjectACL = allowProject{}
	s.VerifyTelaCache = func(project, id, kind string) (string, error) { t.Fatalf("unexpected input %s", id); return "", nil }
	hdr := map[string]string{"X-User-Id": "u1", "X-Organization-Id": "org-1", "X-Project-Id": "prj"}
	args := map[string]any{"version": "0.5.22", "mode": "T2VA", "width": 1280, "height": 704, "seed": 42, "prompt": "A boat", "seconds": 5}
	key := "sample-key"
	post := func(want int, field string) {
		body, e := json.Marshal(map[string]any{"tool": "tela.render", "idempotencyKey": key, "arguments": args})
		if e != nil {
			t.Fatal(e)
		}
		got := do(s, "POST", "/api/v1/tasks", string(body), hdr)
		if got.Code != want || !strings.Contains(got.Body.String(), field) {
			t.Fatalf("%d %s", got.Code, got.Body.String())
		}
	}
	t.Setenv("TELA_SUBMIT_TOKEN", "")
	post(503, "VIDEO_MCP_UNAVAILABLE")
	if len(s.Ledger.List("org-1", "prj")) != 0 || do(s, "POST", "/internal/video/render", "{}", hdr).Code != 401 {
		t.Fatal("unguarded submission")
	}
	mockVideo(t, s)
	post(400, "inventory")
	inv := tela.Inventory{Version: "0.5.22", GPU: "5090", Driver: "test", Models: map[string]tela.Model{}}
	save := func() {
		raw, e := json.Marshal(inv)
		if e != nil {
			t.Fatal(e)
		}
		if err := os.WriteFile(path, raw, 0600); err != nil {
			t.Fatal(err)
		}
	}
	save()
	post(400, "fl2va")
	for _, k := range []string{"fl2va_lora", "ref2va_lora", "fl2va", "video_vae", "audio_vae", "text_encoder"} {
		inv.Models[k] = tela.Model{Available: true, SHA256: strings.Repeat("f", 64)}
	}
	save()
	post(400, "revision")
	args["revision"] = inv.Revision()
	args["width"] = 1281
	post(400, "width")
	if log := j.Snapshot(); len(log) != 0 {
		t.Fatal(log)
	}
	args["width"] = 1280
	args["project_id"] = "prj"
	quoted := do(s, "POST", "/mcp", mcpCall("tela.budget", map[string]any{"tool": "tela.render", "arguments": args}), hdr)
	if quoted.Code != 404 || !strings.Contains(quoted.Body.String(), "tool_not_found") || len(j.Snapshot()) != 0 {
		t.Fatal(quoted.Body.String())
	}
	delete(args, "project_id")
	post(201, "tela.render")
	post(200, "tela.render")
	if len(j.Snapshot()) == 0 {
		t.Fatal("runner not invoked")
	}

	original := s.Ledger.List("org-1", "prj")[0]
	ms, _ := newServer(profile, profiles.SingleStagePlanner(profile.Workloads[0]), &stopped)
	mockVideo(t, ms)
	ms.ProjectACL = s.ProjectACL
	ms.VerifyTelaCache = s.VerifyTelaCache
	mcpArgs := map[string]any{"project_id": "prj", "idempotency_key": "mcp-test"}
	for k, v := range args {
		mcpArgs[k] = v
	}
	body, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": map[string]any{"name": "tela.render", "arguments": mcpArgs}})
	for n := 0; n < 2; n++ {
		got := do(ms, "POST", "/mcp", string(body), hdr)
		if got.Code != 200 || !strings.Contains(got.Body.String(), "mcp-test") {
			t.Fatalf("mcp %d %s", got.Code, got.Body.String())
		}
	}
	if len(ms.Ledger.List("org-1", "prj")) != 1 {
		t.Fatal("MCP replay created duplicate task")
	}
	for _, bad := range []any{"art_native", "https://example.invalid/file", map[string]any{"data": "base64"}} {
		mcpArgs["first"] = bad
		raw, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": map[string]any{"name": "tela.render", "arguments": mcpArgs}})
		if got := do(ms, "POST", "/mcp", string(raw), hdr); got.Code != 400 {
			t.Fatalf("invalid MCP media accepted: %d", got.Code)
		}
	}
	delete(mcpArgs, "first")
	delete(hdr, "X-Project-Id")
	// Without X-Project-Id or explicit project_id, list must require project selection
	// and never silently fall back to TelaValidationProject.
	s.TelaValidationProject = "prj"
	if got := do(s, "GET", "/api/v1/tasks", "", hdr); got.Code != 200 || !strings.Contains(got.Body.String(), `"projectRequired":true`) || !strings.Contains(got.Body.String(), `"items":[]`) || strings.Contains(got.Body.String(), original.TaskID) {
		t.Fatalf("unbound list fell back to validation project: %d %s", got.Code, got.Body.String())
	}
	if got := do(s, "GET", "/api/v1/profile", "", hdr); got.Code != 200 || !strings.Contains(got.Body.String(), `"projectRequired":true`) {
		t.Fatalf("unbound profile should require project: %d %s", got.Code, got.Body.String())
	}
	// Explicit project_id query without X-Project-Id enforces ACL and lists that project.
	s.ProjectACL = nil
	post(400, "project_id is required")
	hdr["X-Project-Id"] = "prj"
	post(503, "PROJECT_UNAVAILABLE")
	delete(hdr, "X-Project-Id")
	if got := do(s, "GET", "/api/v1/tasks?project_id=prj", "", hdr); got.Code != 503 {
		t.Fatalf("expected 503 without ACL, got %d", got.Code)
	}
	s.ProjectACL = denyTelaProject{}
	if got := do(s, "GET", "/api/v1/tasks?project_id=prj", "", hdr); got.Code != 403 {
		t.Fatalf("expected 403 when ACL denies project, got %d", got.Code)
	}
	if got := do(s, "GET", "/api/v1/tasks/"+original.TaskID, "", hdr); got.Code != 403 {
		t.Fatalf("expected 403 on direct detail when ACL denies project, got %d", got.Code)
	}
	s.ProjectACL = allowProject{}
	if got := do(s, "GET", "/api/v1/tasks?project_id=prj", "", hdr); got.Code != 200 || !strings.Contains(got.Body.String(), original.TaskID) || !strings.Contains(got.Body.String(), `"projectRequired":false`) {
		t.Fatalf("explicit project list failed: %d %s", got.Code, got.Body.String())
	}
	if got := do(s, "GET", "/api/v1/tasks?project_id=other", "", hdr); got.Code != 200 || strings.Contains(got.Body.String(), original.TaskID) {
		t.Fatalf("other project leaked original task: %d %s", got.Code, got.Body.String())
	}
	bridge := map[string]string{"X-User-Id": "u1", "X-Organization-Id": "org-1", "Authorization": "Bearer " + os.Getenv("TELA_CALLBACK_TOKEN")}
	for _, url := range []string{"/api/v1/projects/prj/tasks", "/api/v1/projects/prj/tasks/" + original.TaskID, "/internal/video/history"} {
		identity := hdr
		if url == "/internal/video/history" {
			identity = bridge
		}
		if got := do(s, "GET", url, "", identity); got.Code != 200 || !strings.Contains(got.Body.String(), original.TaskID) {
			t.Fatal(url, got.Code)
		}
		s.ProjectACL = denyTelaProject{}
		if got := do(s, "GET", url, "", identity); strings.Contains(got.Body.String(), original.TaskID) {
			t.Fatal("ACL bypass", url)
		}
		s.ProjectACL = allowProject{}
	}
	if do(s, "GET", "/internal/video/history", "", hdr).Code != 401 || do(s, "GET", "/api/v1/projects/other/tasks/"+original.TaskID, "", hdr).Code != 404 || do(s, "GET", "/api/v1/projects/prj/tasks?project_id=x", "", hdr).Code != 400 {
		t.Fatal("scope mismatch")
	}
	// Direct detail without X-Project-Id succeeds for authorized caller and rejects wrong project_id.
	if got := do(s, "GET", "/api/v1/tasks/"+original.TaskID, "", hdr); got.Code != 200 || !strings.Contains(got.Body.String(), original.TaskID) {
		t.Fatalf("direct detail failed: %d %s", got.Code, got.Body.String())
	}
	if got := do(s, "GET", "/api/v1/tasks/"+original.TaskID+"?project_id=other", "", hdr); got.Code != 404 {
		t.Fatalf("cross-project detail should return 404, got %d", got.Code)
	}
	// When host binds X-Project-Id, conflicting query project_id is rejected.
	s.TelaValidationProject = "other"
	hdr["X-Project-Id"] = "prj"
	if got := do(s, "GET", "/api/v1/tasks?project_id=other", "", hdr); got.Code != 403 {
		t.Fatalf("conflicting query project_id should return 403, got %d", got.Code)
	}
	s.ProjectACL = denyTelaProject{}
	if got := do(s, "GET", "/api/v1/tasks", "", hdr); got.Code != 403 {
		t.Fatal(got.Code)
	}
	s.ProjectACL = allowProject{}
	if got := do(s, "GET", "/api/v1/tasks", "", hdr); got.Code != 200 || !strings.Contains(got.Body.String(), original.TaskID) {
		t.Fatal(got.Code)
	}
	post(200, "tela.render")
	_, err := s.Ledger.Update(original.TaskID, func(t *operator.Task) { t.Status = "failed"; t.ErrorCode = "RENDER_FAILED" })
	if err != nil {
		t.Fatal(err)
	}
	args["parent_task_id"] = original.TaskID
	post(409, "IDEMPOTENCY_CONFLICT")
	key = "test-retry"
	hdr["X-Project-Id"] = "other"
	post(404, "NOT_FOUND")
	hdr["X-Project-Id"] = "prj"
	post(201, `"relation":"retry"`)
	post(200, original.TaskID)
	if len(s.Ledger.List("org-1", "prj")) != 2 {
		t.Fatal("duplicate retry")
	}
	key = "test-variant"
	args["seed"] = 43
	post(201, `"relation":"variant"`)
	parent, e := s.Ledger.Get("org-1", original.TaskID)
	if e != nil || parent.ErrorCode != "RENDER_FAILED" || parent.ParamsDigest != original.ParamsDigest || parent.Status != "failed" {
		t.Fatal("original modified")
	}
	delete(args, "parent_task_id")
	hdr["X-Project-Id"] = "prj"
	args["mode"] = "Extend"
	args["source"] = "clip"
	post(400, "fixed Artifact")
	args["source"] = "vfa1_019abcd0-0000-7000-8000-000000000001"
	key = "extend-90"
	s.VerifyTelaCache = func(project, id, kind string) (string, error) { return strings.Repeat("f", 64), nil }
	post(503, "PROBE_UNAVAILABLE")
	before := len(j.Snapshot())
	count := 73
	s.ProbeTela = func(_ context.Context, project, id string) (int, bool, error) {
		if project != "prj" || id != "clip" {
			t.Fatalf("unexpected source %s %s", project, id)
		}
		return count, true, nil
	}
	post(400, "73 帧")
	count = 124
	post(400, "90 或 141")
	if len(j.Snapshot()) != before {
		t.Fatal("invalid source enqueued")
	}
	count = 90
	post(201, "tela.render")
	id := original.TaskID
	s.Ledger.Update(id, func(t *operator.Task) { t.Status = "failed" })
	remove := func(status string) int {
		return do(s, "POST", "/api/v1/tasks/remove", `{"items":[{"id":"`+id+`","status":"`+status+`"}]}`, hdr).Code
	}
	hdr["X-Project-Id"] = "prj"
	s.ProjectACL = denyTelaProject{}
	if remove("failed") != 403 {
		t.Fatal("missing ACL")
	}
	s.ProjectACL = allowProject{}
	beforeCount := len(s.Ledger.List("org-1", "prj"))
	if remove("cancelled") != 200 || len(s.Ledger.List("org-1", "prj")) != beforeCount {
		t.Fatal("stale removal")
	}
	if remove("failed") != 200 || len(s.Ledger.List("org-1", "prj")) != beforeCount-1 {
		t.Fatal("list removal")
	}
	if do(s, "GET", "/api/v1/projects/other/tasks", "", hdr).Code != 403 || strings.Contains(do(s, "GET", "/internal/video/history", "", bridge).Body.String(), id) {
		t.Fatal("hidden or cross-project leak")
	}
	// Hidden task is excluded from detail and media endpoints while retained in ledger for audit.
	if got := do(s, "GET", "/api/v1/tasks/"+id, "", hdr); got.Code != 404 {
		t.Fatalf("hidden task detail should return 404, got %d", got.Code)
	}
	if t1, err := s.Ledger.Get("org-1", id); err != nil || !t1.Hidden {
		t.Fatal("audit lost")
	}
}

type denyTelaProject struct{}

func (denyTelaProject) VerifyProject(context.Context, string, string, string) error {
	return errors.New("denied")
}
func TestTelaMaterialAccess(t *testing.T) {
	profile := profiles.TelaProfile("")
	stopped := false
	s, _ := newServer(profile, profiles.SingleStagePlanner(profile.Workloads[0]), &stopped)
	mockVideo(t, s)
	hdr := map[string]string{"X-User-Id": "u", "X-Organization-Id": "org", "X-Project-Id": "project"}
	const fixed = "vfa1_019abcd0-0000-7000-8000-000000000001"
	task, _, err := s.Ledger.CreateOrReplay(operator.Task{AppID: "tela", Tool: "tela.render", OrganizationID: "org", ProjectID: "project", FixedInputs: map[string]string{"first": fixed}, Params: map[string]any{"first": "art_private", "input_sha256": map[string]any{"first": strings.Repeat("a", 64)}}})
	if err != nil {
		t.Fatal(err)
	}
	s.Ledger.Update(task.TaskID, func(x *operator.Task) {
		x.Status = "succeeded"
		x.OutputArtifact = "art_private"
		x.StageOutputs = map[string]any{"render": "art_private"}
	})
	s.ProjectACL = denyTelaProject{}
	if got := do(s, "GET", "/api/v1/materials", "", hdr); got.Code != 403 {
		t.Fatal(got.Code)
	}
	s.ProjectACL = allowProject{}
	for _, path := range []string{"/api/v1/materials", "/api/v1/tasks", "/api/v1/tasks/" + task.TaskID} {
		got := do(s, "GET", path, "", hdr)
		if got.Code != 200 || !strings.Contains(got.Body.String(), fixed) || strings.Contains(got.Body.String(), "art_private") {
			t.Fatal(got.Code, got.Body.String())
		}
	}
	for _, path := range []string{"/api/v1/", "/api/v1/projects/project/"} {
		if got := do(s, "POST", path+"materials", `{"data":"AA=="}`, hdr); got.Code < 400 {
			t.Fatal("public chunk accepted")
		}
		for _, suffix := range []string{"/content/0", "/inputs/first/0"} {
			if got := do(s, "GET", path+"tasks/"+task.TaskID+suffix, "", hdr); got.Code < 400 {
				t.Fatal("public bytes")
			}
		}
	}
	saved, _ := s.Ledger.Get("org", task.TaskID)
	if saved.Params["first"] != "art_private" {
		t.Fatal("mutated ledger")
	}

}

func TestTelaStationProfile(t *testing.T) {
	p := profiles.TelaProfile("")
	if p.AppID != "tela" || len(p.Workloads) != 1 || p.Workloads[0].ConsumerKind != "h3" || p.Workloads[0].Name != "tela-worker" {
		t.Fatal("expected independent Tela identity and Station H3 exclusive reservation")
	}
}

type fakeProjectLister struct {
	allowProject
	projects []operator.ProjectInfo
}

func (f fakeProjectLister) ListProjects(context.Context, string, string) ([]operator.ProjectInfo, error) {
	return f.projects, nil
}

func TestTelaProjectsAPI(t *testing.T) {
	profile := profiles.TelaProfile("")
	stopped := false
	s, _ := newServer(profile, profiles.SingleStagePlanner(profile.Workloads[0]), &stopped)
	s.ProjectACL = fakeProjectLister{projects: []operator.ProjectInfo{
		{ProjectID: "prj-dance", Name: "翡翠金焰 · 六人舞台试拍", Category: "creative_video"},
		{ProjectID: "prj-val", Name: "Tela · 5090 独立验证", Category: "creative_video"},
	}}
	hdr := map[string]string{"X-User-Id": "u1", "X-Organization-Id": "org-1"}
	got := do(s, "GET", "/api/v1/projects", "", hdr)
	if got.Code != 200 || !strings.Contains(got.Body.String(), "prj-dance") || !strings.Contains(got.Body.String(), `"boundProjectId":""`) {
		t.Fatalf("unexpected projects response: %d %s", got.Code, got.Body.String())
	}
	hdr["X-Project-Id"] = "prj-dance"
	got = do(s, "GET", "/api/v1/projects", "", hdr)
	if got.Code != 200 || !strings.Contains(got.Body.String(), `"boundProjectId":"prj-dance"`) {
		t.Fatalf("expected boundProjectId, got: %d %s", got.Code, got.Body.String())
	}
}
