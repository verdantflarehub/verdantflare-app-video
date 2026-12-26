package operator_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/cluster"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/dashboard"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/testfakes"
)

func newServer(p operator.Profile, plan cluster.Planner, stopped *bool) (*operator.Server, *testfakes.Journal) {
	j := &testfakes.Journal{}
	scope := map[string]bool{}
	for _, w := range p.Workloads {
		scope[w.Name] = true
	}
	rt := &testfakes.Runtime{J: j, Scope: scope, Replicas: map[string]int{}}
	ledger := operator.NewLedger(p.TaskPrefix)
	gate := func(context.Context) bool { return *stopped }
	runner := &cluster.Runner{AppID: p.AppID, Ledger: ledger, Leases: &testfakes.Leases{J: j, Holder: p.AppID}, Runtime: rt,
		Engines: &testfakes.Engines{J: j}, Workloads: p.Workloads, Plan: plan, IsStopped: gate, Sleep: func(time.Duration) {}}
	srv := &operator.Server{Profile: p, Ledger: ledger, Runtime: rt, Exec: runner, Controller: runner, IsStopped: gate}
	runner.RevalidateTela = srv.RevalidateTela
	return srv, j
}

func do(s http.Handler, method, path, body string, hdr map[string]string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(method, path, bytes.NewBufferString(body))
	for k, v := range hdr {
		req.Header.Set(k, v)
	}
	w := httptest.NewRecorder()
	s.ServeHTTP(w, req)
	return w
}

var user = map[string]string{"X-User-Id": "u1", "X-Organization-Id": "org-1"}

type h3DashboardAccess struct {
	calls   map[string]int
	offline bool
}

func (a *h3DashboardAccess) VerifyProject(_ context.Context, userID, orgID, project string) error {
	a.calls[project]++
	if a.offline {
		return errors.New("PROJECT_UNAVAILABLE: offline")
	}
	if userID != "u1" || orgID != "org-1" || project != "mine" {
		return errors.New("PERMISSION_DENIED: no access")
	}
	return nil
}

func TestH3DashboardWithoutProjectChecksEachProject(t *testing.T) {
	p := profiles.EngineClusterProfile()
	stopped := false
	s, _ := newServer(p, profiles.EngineClusterPlanner(p.Workloads), &stopped)
	acl := &h3DashboardAccess{calls: map[string]int{}}
	s.ProjectACL = acl
	var ids []string
	for _, project := range []string{"mine", "mine", "other"} {
		task, _, err := s.Ledger.CreateOrReplay(operator.Task{AppID: p.AppID, Tool: "videoh3.generate", OrganizationID: "org-1", UserID: "u1",
			ProjectID: project, IdempotencyKey: strings.Repeat("a", len(ids)+1)})
		if err != nil {
			t.Fatal(err)
		}
		ids = append(ids, task.TaskID)
	}
	list := do(s, "GET", "/api/v1/tasks", "", user)
	body := list.Body.String()
	if list.Code != 200 || !strings.Contains(body, ids[0]) || !strings.Contains(body, ids[1]) || strings.Contains(body, ids[2]) ||
		acl.calls["mine"] != 1 || acl.calls["other"] != 1 {
		t.Fatalf("list: status=%d calls=%v body=%s", list.Code, acl.calls, body)
	}
	if cancel := do(s, "POST", "/api/v1/tasks/"+ids[2]+"/cancel", "{}", user); cancel.Code != 403 {
		t.Fatalf("cancel: %d", cancel.Code)
	}
	acl.offline = true
	if failed := do(s, "GET", "/api/v1/tasks", "", user); failed.Code != 503 || strings.Contains(failed.Body.String(), ids[0]) {
		t.Fatalf("project unavailable: %d %s", failed.Code, failed.Body)
	}
}

func TestOperatorBudget(t *testing.T) {
	for _, profile := range profiles.All() {
		t.Run(profile.AppID, func(t *testing.T) {
			stopped := true
			s, j := newServer(profile, nil, &stopped)
			s.ProjectACL = allowProject{}
			name := profile.BudgetTool().Name
			list := do(s, "POST", "/mcp", `{"jsonrpc":"2.0","id":1,"method":"tools/list"}`, nil)
			if !strings.Contains(list.Body.String(), name) {
				t.Fatal("missing budget")
			}
			args := map[string]any{}
			values := map[string]any{"project_id": "prj", "prompt": "private", "source_artifact_id": "src", "source_video_artifact_id": "src", "character_image_artifact_id": "img", "audio_artifact_id": "audio"}
			read := func(target string, status int, want string) {
				w := do(s, "POST", "/mcp", mcpCall(name, map[string]any{"tool": target, "arguments": args}), user)
				if w.Code != status || !strings.Contains(w.Body.String(), want) || strings.Contains(w.Body.String(), "private") {
					t.Fatalf("%s: %d %s", target, w.Code, w.Body.String())
				}
			}
			for _, tool := range profile.Tools {
				if tool.TaskRead || tool.TaskCancel {
					continue
				}
				want := "unknown"
				if tool.Preflight {
					want = "free"
				}
				if tool.Name == "videoh3.generate" {
					want = `"base_frames":124`
				}
				args = map[string]any{}
				for k, v := range values {
					if _, ok := tool.InputSchema["properties"].(map[string]any)[k]; ok {
						args[k] = v
					}
				}
				read(tool.Name, 200, want)
				args["bogus"] = true
				read(tool.Name, 400, "invalid_argument")
			}
			read(name, 404, "tool_not_found")
			read("tela.render", 404, "tool_not_found")
			args["budget_limit"] = 1
			read(profile.Tools[0].Name, 400, "unsupported_parameter")
			if len(j.Snapshot()) != 0 || len(s.Ledger.List("org-1", "prj")) != 0 {
				t.Fatal("quote changed execution state")
			}
		})
	}
}

func TestH3SubmissionRecovery(t *testing.T) {
	p := profiles.EngineClusterProfile()
	stopped := true
	s, _ := newServer(p, profiles.EngineClusterPlanner(p.Workloads), &stopped)
	h := map[string]string{"X-User-Id": "u1", "X-Organization-Id": "org-1", "X-Project-Id": "p1", "X-Forwarded-Tool-Alias": "true"}
	row, _, err := s.Ledger.CreateOrReplay(operator.Task{AppID: p.AppID, Tool: "videoh3.generate", OrganizationID: "org-1",
		UserID: "u1", ProjectID: "p1", IdempotencyKey: "original", Params: map[string]any{"prompt": "private"}})
	if err != nil {
		t.Fatal(err)
	}
	args := map[string]any{"project_id": "p1", "idempotency_key": "original"}
	lookup := func(want int) string {
		t.Helper()
		w := do(s, "POST", "/mcp", mcpCall("videoh3.status", args), h)
		body := w.Body.String()
		if w.Code != want || strings.Contains(body, "private") || (want == 200) != strings.Contains(body, row.TaskID) {
			t.Fatalf("status=%d, want=%d, %s", w.Code, want, body)
		}
		return body
	}
	lookup(503)
	s.ProjectACL = allowProject{}
	lookup(200)
	h["X-User-Id"] = "u2"
	lookup(404)
	h["X-User-Id"] = "u1"
	h["X-Organization-Id"] = "org-2"
	lookup(404)
	h["X-Organization-Id"] = "org-1"
	args["project_id"] = "p2"
	lookup(400)
	args["project_id"] = "p1"
	args["task_id"] = row.TaskID
	lookup(400)
	delete(args, "task_id")
	if _, err = s.Ledger.Update(row.TaskID, func(task *operator.Task) { task.Hidden = true }); err != nil {
		t.Fatal(err)
	}
	lookup(404)
	if w := do(s, "POST", "/mcp", mcpCall("videoh3.status", map[string]any{"task_id": row.TaskID}), h); w.Code != 404 {
		t.Fatal("hidden task")
	}
	if s.Ledger.InFlight() != 1 {
		t.Fatal("read changed the queue")
	}
}

var admin = map[string]string{"X-User-Id": "u1", "X-Organization-Id": "org-1", "X-App-Manage": "true"}

func mcpCall(name string, args map[string]any) string {
	raw, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": "1", "method": "tools/call", "params": map[string]any{"name": name, "arguments": args}})
	return string(raw)
}

func TestLipSyncToolsUnifiedLedgerIdempotencyAndStopGate(t *testing.T) {
	stopped := false
	p := profiles.LipSyncProfile()
	srv, j := newServer(p, profiles.SingleStagePlanner(p.Workloads[0]), &stopped)

	w := do(srv, "POST", "/mcp", `{"jsonrpc":"2.0","id":"1","method":"tools/list"}`, nil)
	if !strings.Contains(w.Body.String(), `"videolipsync.sync"`) || !strings.Contains(w.Body.String(), `"videolipsync.status"`) {
		t.Fatalf("tools/list: %s", w.Body.String())
	}
	args := map[string]any{"project_id": "prj", "source_video_artifact_id": "art_v", "audio_artifact_id": "art_a", "request_id": "req-1"}
	if w := do(srv, "POST", "/mcp", mcpCall("videolipsync.sync", args), nil); w.Code != http.StatusForbidden {
		t.Fatalf("anonymous call must be refused: %d", w.Code)
	}
	w1 := do(srv, "POST", "/mcp", mcpCall("videolipsync.sync", args), forwardedUser)
	w2 := do(srv, "POST", "/mcp", mcpCall("videolipsync.sync", args), forwardedUser)
	var r1, r2 struct {
		Result map[string]any `json:"result"`
		Error  any            `json:"error"`
	}
	_ = json.Unmarshal(w1.Body.Bytes(), &r1)
	_ = json.Unmarshal(w2.Body.Bytes(), &r2)
	if r1.Error != nil || r2.Error != nil {
		t.Fatalf("tools/call must never emit top-level JSON-RPC error: %s | %s", w1.Body.String(), w2.Body.String())
	}
	sc1, _ := r1.Result["structuredContent"].(map[string]any)
	sc2, _ := r2.Result["structuredContent"].(map[string]any)
	if sc1["task_id"] == nil || sc1["task_id"] != sc2["task_id"] {
		t.Fatalf("idempotent replay mismatch: %s | %s", w1.Body.String(), w2.Body.String())
	}
	if sc1["artifact_id"] != "art-lipsync" || sc1["canonical_tool"] != "videolipsync.sync" {
		t.Fatalf("unexpected result %v", sc1)
	}
	public := do(srv, "POST", "/mcp", mcpCall("videolipsync.status", map[string]any{"task_id": sc1["task_id"]}), user)
	if public.Code != 200 || !strings.Contains(public.Body.String(), `"status":"unavailable"`) || strings.Contains(public.Body.String(), "art-lipsync") {
		t.Fatalf("unexpected public result %s", public.Body)
	}
	if saved, err := srv.Ledger.Get("org-1", sc1["task_id"].(string)); err != nil || saved.Status != "succeeded" {
		t.Fatal("missing completed native task")
	}
	if strings.Count(strings.Join(j.Snapshot(), "\n"), "lease.acquire:video-lipsync:lipsync") != 1 {
		t.Fatalf("replay must not acquire again: %v", j.Snapshot())
	}
	args["inference_steps"] = 30.0
	if w := do(srv, "POST", "/mcp", mcpCall("videolipsync.sync", args), forwardedUser); w.Code != http.StatusConflict || !strings.Contains(w.Body.String(), "IDEMPOTENCY_CONFLICT") || strings.Contains(w.Body.String(), `"error":{"code":-`) {
		t.Fatalf("same key different params must conflict via CallToolResult: %d %s", w.Code, w.Body.String())
	}
	ui := `{"tool":"videolipsync.sync","idempotencyKey":"ui-1","arguments":{"source_video_artifact_id":"art_v","audio_artifact_id":"art_a"}}`
	uh := map[string]string{"X-User-Id": "u1", "X-Organization-Id": "org-1", "X-Project-Id": "prj"}
	if w := do(srv, "POST", "/api/v1/tasks", ui, uh); w.Code != http.StatusCreated {
		t.Fatalf("ui submit: %d %s", w.Code, w.Body.String())
	}
	var list struct{ Items []operator.Task }
	_ = json.Unmarshal(do(srv, "GET", "/api/v1/tasks", "", user).Body.Bytes(), &list)
	sources := map[string]int{}
	for _, it := range list.Items {
		sources[it.Source]++
	}
	if sources["mcp"] != 1 || sources["ui"] != 1 {
		t.Fatalf("unified ledger expected 1 mcp + 1 ui: %+v", sources)
	}
	other := map[string]string{"X-User-Id": "u2", "X-Organization-Id": "org-2"}
	_ = json.Unmarshal(do(srv, "GET", "/api/v1/tasks", "", other).Body.Bytes(), &list)
	if len(list.Items) != 0 {
		t.Fatal("cross-organization tasks leaked")
	}
	st := do(srv, "POST", "/mcp", mcpCall("videolipsync.status", map[string]any{"task_id": sc1["task_id"]}), other)
	if st.Code != http.StatusNotFound {
		t.Fatalf("cross-organization status must be NOT_FOUND: %d", st.Code)
	}

	stopped = true
	args["request_id"] = "req-2"
	if w := do(srv, "POST", "/mcp", mcpCall("videolipsync.sync", args), forwardedUser); w.Code != http.StatusConflict || !strings.Contains(w.Body.String(), "APP_STOPPED") {
		t.Fatalf("mcp must return APP_STOPPED: %d %s", w.Code, w.Body.String())
	}
	if w := do(srv, "POST", "/api/v1/tasks", ui, uh); w.Code != http.StatusConflict || !strings.Contains(w.Body.String(), "APP_STOPPED") {
		t.Fatalf("ui must return APP_STOPPED: %d", w.Code)
	}
	if w := do(srv, "POST", "/api/v1/engine/workloads/video-lipsync/start", "", admin); w.Code != http.StatusConflict || !strings.Contains(w.Body.String(), "APP_STOPPED") {
		t.Fatalf("start must return APP_STOPPED: %d", w.Code)
	}
	if w := do(srv, "GET", "/healthz", "", nil); w.Code != 200 {
		t.Fatal("healthz must stay up while stopped")
	}
}

func TestD2StopFailsUnleasedQueuedTasksWhilePreservingRunningLeasedTasks(t *testing.T) {
	ledger := operator.NewLedger("vec")
	runningTask, _, _ := ledger.CreateOrReplay(operator.Task{
		AppID: "video-engine-cluster", Tool: "videoh3.generate", OrganizationID: "org-1", ProjectID: "prj-1", ParamsDigest: "d1",
	})
	_, _ = ledger.Update(runningTask.TaskID, func(tk *operator.Task) {
		tk.Status = "running"
		tk.LeaseID = "lease-active-1"
	})
	queuedTask, _, _ := ledger.CreateOrReplay(operator.Task{
		AppID: "video-engine-cluster", Tool: "videoh3.generate", OrganizationID: "org-1", ProjectID: "prj-1", ParamsDigest: "d2",
	})

	failedCount := ledger.FailQueued("APP_STOPPED", "application is stopped")
	if failedCount != 1 {
		t.Fatalf("expected 1 queued task failed, got %d", failedCount)
	}
	qAfter, _ := ledger.Get("org-1", queuedTask.TaskID)
	rAfter, _ := ledger.Get("org-1", runningTask.TaskID)
	if qAfter.Status != "failed" || qAfter.ErrorCode != "APP_STOPPED" {
		t.Fatalf("queued task must fail with APP_STOPPED: %+v", qAfter)
	}
	if rAfter.Status != "running" || rAfter.LeaseID != "lease-active-1" {
		t.Fatalf("running leased task must remain running: %+v", rAfter)
	}
}

func TestAppProjectVerifierSendsAllFourRequiredHeaders(t *testing.T) {
	var seenReqIDs []string
	projSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/internal/v1/project/open" || r.Method != http.MethodPost {
			http.Error(w, "unexpected path", http.StatusNotFound)
			return
		}
		auth := r.Header.Get("Authorization")
		uid := r.Header.Get("X-User-Id")
		oid := r.Header.Get("X-Organization-Id")
		rid := strings.TrimSpace(r.Header.Get("X-Request-Id"))
		if auth != "Bearer svc-tok-123" || uid == "" || oid == "" || len(rid) != 36 {
			http.Error(w, "missing required headers", http.StatusForbidden)
			return
		}
		seenReqIDs = append(seenReqIDs, rid)
		var payload map[string]any
		_ = json.NewDecoder(r.Body).Decode(&payload)
		if payload["project_id"] == "forbidden-prj" {
			http.Error(w, "forbidden", http.StatusForbidden)
			return
		}
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"project_id":"prj-ok"}`))
	}))
	defer projSrv.Close()

	stopped := false
	p := profiles.EngineClusterProfile()
	srv, _ := newServer(p, profiles.EngineClusterPlanner(p.Workloads), &stopped)
	srv.ProjectACL = &operator.AppProjectVerifier{BaseURL: projSrv.URL, ServiceToken: "svc-tok-123", Client: projSrv.Client()}

	// Denied project must return 403 and insert 0 tasks into ledger.
	wDenied := do(srv, "POST", "/mcp", mcpCall("videoh3.generate", map[string]any{"project_id": "forbidden-prj", "prompt": "rain", "request_id": "acl-1"}), user)
	if wDenied.Code != http.StatusForbidden || !strings.Contains(wDenied.Body.String(), "PERMISSION_DENIED") {
		t.Fatalf("expected 403 PERMISSION_DENIED, got %d %s", wDenied.Code, wDenied.Body.String())
	}
	if len(srv.Ledger.List("org-1", "")) != 0 {
		t.Fatalf("denied project must not insert task row")
	}

	// Authorized project must succeed with distinct X-Request-Id values.
	wOK := do(srv, "POST", "/mcp", mcpCall("videoh3.generate", map[string]any{"project_id": "prj-ok", "prompt": "rain", "request_id": "acl-2"}), user)
	if wOK.Code != http.StatusOK || !strings.Contains(wOK.Body.String(), `"status":"archiving"`) || strings.Contains(wOK.Body.String(), "artifact_id") {
		t.Fatalf("expected 200 archiving, got %d %s", wOK.Code, wOK.Body.String())
	}
	if rows := srv.Ledger.List("org-1", "prj-ok"); len(rows) != 1 || rows[0].Status != "succeeded" || !rows[0].ArchiveOnResult || !rows[0].ArchivePending {
		t.Fatal("new H3 MCP task missing result archive eligibility")
	}
	if len(seenReqIDs) != 2 || seenReqIDs[0] == seenReqIDs[1] {
		t.Fatalf("expected 2 distinct non-empty UUIDv7 X-Request-Id values, got %v", seenReqIDs)
	}
}

func TestEngineMonitorScopedToClusterWorkloads(t *testing.T) {
	stopped := false
	p := profiles.EngineClusterProfile()
	srv, j := newServer(p, profiles.EngineClusterPlanner(p.Workloads), &stopped)
	var rows struct{ Items []map[string]any }
	w := do(srv, "GET", "/api/v1/engine/workloads", "", user)
	_ = json.Unmarshal(w.Body.Bytes(), &rows)
	if len(rows.Items) != 5 {
		t.Fatalf("workload table must list 5 cluster workloads: %s", w.Body.String())
	}
	if w := do(srv, "GET", "/api/v1/engine/logs?workload=video-lipsync", "", user); w.Code != http.StatusForbidden || !strings.Contains(w.Body.String(), "OUT_OF_SCOPE") {
		t.Fatalf("foreign workload must be OUT_OF_SCOPE: %d", w.Code)
	}
	if strings.Contains(strings.Join(j.Snapshot(), "\n"), "runtime.forward") {
		t.Fatal("out-of-scope read must not reach Runtime")
	}
	if w := do(srv, "GET", "/api/v1/engine/events?workload=video-depth-anything", "", user); w.Code != 200 {
		t.Fatalf("events: %d", w.Code)
	}
	if w := do(srv, "POST", "/api/v1/engine/workloads/video-depth-anything/start", "", user); w.Code != http.StatusForbidden {
		t.Fatalf("start without app:manage must be refused: %d", w.Code)
	}
	if w := do(srv, "POST", "/api/v1/engine/workloads/video-depth-anything/start", "", admin); w.Code != 200 {
		t.Fatalf("start: %d %s", w.Code, w.Body.String())
	}
	if w := do(srv, "POST", "/api/v1/engine/workloads/video-depth-anything/stop", "", admin); w.Code != 200 {
		t.Fatalf("stop: %d %s", w.Code, w.Body.String())
	}
	if w := do(srv, "GET", "/", "", nil); w.Code != 200 || !strings.Contains(w.Body.String(), "引擎监控") {
		t.Fatalf("dashboard not served: %d", w.Code)
	}
}

func TestDashboardHasNoDesignNotes(t *testing.T) {
	stopped := false
	p := profiles.CharSwapProfile()
	srv, _ := newServer(p, profiles.SingleStagePlanner(p.Workloads[0]), &stopped)
	for _, path := range []string{"/", "/static/app.js"} {
		body := do(srv, "GET", path, "", nil).Body.String()
		for _, banned := range []string{"A05", "D4", "app_video", "schema", "TODO", "设计说明"} {
			if strings.Contains(body, banned) {
				t.Fatalf("%s contains internal note %q", path, banned)
			}
		}
	}
}

func TestStudioDashboardRoutesAndBearerPrincipal(t *testing.T) {
	stopped := false
	p := profiles.EngineClusterProfile()
	srv, j := newServer(p, profiles.EngineClusterPlanner(p.Workloads), &stopped)
	token := strings.Repeat("t", 48)
	srv.Studio = dashboard.NewHandler(p.Release(), token)
	studio := map[string]string{"Authorization": "Bearer " + token, "X-User-Id": "u1", "X-Organization-Id": "org-1", "X-Station-Id": "st"}

	w := do(srv, "GET", dashboard.DeclarationPath, "", studio)
	if w.Code != 200 || !bytes.Equal(w.Body.Bytes(), dashboard.Declaration(p.Release())) {
		t.Fatalf("declaration via server: %d %s", w.Code, w.Body.String())
	}
	if w := do(srv, "GET", dashboard.IndexPath, "", user); w.Code != http.StatusUnauthorized {
		t.Fatalf("index without bearer: %d", w.Code)
	}
	if w := do(srv, "GET", dashboard.AssetPath+"static/app.js", "", studio); w.Code != 200 || !strings.HasPrefix(w.Header().Get("Content-Type"), "text/javascript") {
		t.Fatalf("asset: %d %s", w.Code, w.Header().Get("Content-Type"))
	}

	// Studio app.request: query-free engine reads via path parameters.
	if w := do(srv, "GET", "/api/v1/engine/workloads/video-depth-anything/events", "", studio); w.Code != 200 {
		t.Fatalf("path-param events: %d %s", w.Code, w.Body.String())
	}
	if !strings.Contains(strings.Join(j.Snapshot(), "\n"), "runtime.forward:GET:events?workload=video-depth-anything") {
		t.Fatalf("events not forwarded: %v", j.Snapshot())
	}
	if w := do(srv, "GET", "/api/v1/engine/workloads/video-lipsync/logs", "", studio); w.Code != http.StatusForbidden {
		t.Fatalf("foreign workload via path param: %d", w.Code)
	}
	// Studio filtered rules by app:manage, so a valid bearer may manage.
	if w := do(srv, "POST", "/api/v1/engine/workloads/video-depth-anything/start", "", studio); w.Code != 200 {
		t.Fatalf("bearer start: %d %s", w.Code, w.Body.String())
	}
	// A wrong bearer never falls back to header trust.
	bad := map[string]string{"Authorization": "Bearer " + strings.Repeat("x", 48), "X-User-Id": "u1", "X-Organization-Id": "org-1", "X-App-Manage": "true"}
	w = do(srv, "POST", "/api/v1/engine/workloads/video-depth-anything/stop", "", bad)
	if w.Code != http.StatusUnauthorized {
		t.Fatalf("bad bearer: %d", w.Code)
	}
	var body map[string]any
	_ = json.Unmarshal(w.Body.Bytes(), &body)
	if body["code"] != "UNAUTHENTICATED" {
		t.Fatalf("Studio error contract needs code: %s", w.Body.String())
	}
	// Standalone page and Studio assets are the same embedded bytes.
	page := do(srv, "GET", "/static/app.js", "", nil)
	asset := do(srv, "GET", dashboard.AssetPath+"static/app.js", "", studio)
	if !bytes.Equal(page.Body.Bytes(), asset.Body.Bytes()) {
		t.Fatal("standalone and Studio assets differ")
	}
}

func TestStudioRoutesDisabledWithoutHandler(t *testing.T) {
	stopped := false
	p := profiles.LipSyncProfile()
	srv, _ := newServer(p, profiles.SingleStagePlanner(p.Workloads[0]), &stopped)
	if w := do(srv, "GET", dashboard.DeclarationPath, "", nil); w.Code != http.StatusNotFound {
		t.Fatalf("no studio handler: %d", w.Code)
	}
}

type allowProject struct{}

func (allowProject) VerifyProject(context.Context, string, string, string) error { return nil }

func TestMotionPreflightIsReadOnly(t *testing.T) {
	stopped := false
	p := profiles.MotionTransferProfile()
	srv, j := newServer(p, profiles.SingleStagePlanner(p.Workloads[0]), &stopped)
	srv.ProjectACL = allowProject{}
	srv.VerifyInput = func(string, string, string) (string, error) { return strings.Repeat("a", 64), nil }
	srv.ProbeMotion = func(context.Context, string, string) (map[string]any, error) {
		return map[string]any{"frames": 336}, nil
	}
	args := map[string]any{"project_id": "project-a", "source_artifact_id": "dance", "character_image_artifact_id": "shuning"}
	w := do(srv, "POST", "/mcp", mcpCall("h3motion.preflight", args), forwardedUser)
	if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), "RECIPE_NOT_READY") {
		t.Fatalf("unexpected response %d %s", w.Code, w.Body)
	}
	w = do(srv, "POST", "/mcp", mcpCall("h3motion.transfer", args), forwardedUser)
	if w.Code != http.StatusConflict || !strings.Contains(w.Body.String(), "RECIPE_NOT_READY") {
		t.Fatal(w.Body)
	}
	verify := srv.VerifyInput
	srv.VerifyInput = func(string, string, string) (string, error) {
		return "", errors.New("NOT_FOUND: input artifact unavailable in this project")
	}
	for _, action := range []string{"h3motion.preflight", "h3motion.transfer"} {
		w = do(srv, "POST", "/mcp", mcpCall(action, args), forwardedUser)
		if w.Code != http.StatusNotFound {
			t.Fatal(action, w.Body)
		}
	}
	srv.VerifyInput = verify
	srv.ProbeMotion = func(context.Context, string, string) (map[string]any, error) {
		return nil, errors.New("INVALID_ARGUMENT: expected 24 fps CFR")
	}
	for _, action := range []string{"h3motion.preflight", "h3motion.transfer"} {
		w = do(srv, "POST", "/mcp", mcpCall(action, args), forwardedUser)
		if w.Code != http.StatusBadRequest || !strings.Contains(w.Body.String(), "24 fps") {
			t.Fatal(action, w.Body)
		}
	}
	delete(args, "character_image_artifact_id")
	w = do(srv, "POST", "/mcp", mcpCall("h3motion.preflight", args), forwardedUser)
	if w.Code != http.StatusBadRequest {
		t.Fatal(w.Body)
	}
	var tasks struct{ Items []operator.Task }
	err := json.Unmarshal(do(srv, "GET", "/api/v1/tasks", "", user).Body.Bytes(), &tasks)
	if err != nil || len(tasks.Items) != 0 || len(j.Snapshot()) != 0 {
		t.Fatal(tasks, j.Snapshot(), err)
	}
}

func TestMotionReadsUseOriginalProjectAndTask(t *testing.T) {
	p := profiles.MotionTransferProfile()
	stopped := false
	srv, j := newServer(p, profiles.SingleStagePlanner(p.Workloads[0]), &stopped)
	srv.ProjectACL = allowProject{}
	task, _, err := srv.Ledger.CreateOrReplay(operator.Task{ProjectID: "project-a", OrganizationID: "org-1", Tool: "h3motion.transfer"})
	if err != nil {
		t.Fatal(err)
	}
	_, err = srv.Ledger.Update(task.TaskID, func(t *operator.Task) {
		t.Status = "succeeded"
		t.OutputArtifact = "result-a"
		t.StageOutputs = map[string]any{"comparison_artifact_id": "comparison-a"}
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"h3motion.status", "h3motion.result", "h3motion.preview"} {
		args := map[string]any{"task_id": task.TaskID}
		direct := do(srv, "POST", "/mcp", mcpCall(name, args), user)
		if direct.Code != 200 || !strings.Contains(direct.Body.String(), "unavailable") || strings.Contains(direct.Body.String(), "comparison-a") || strings.Contains(direct.Body.String(), "result-a") {
			t.Fatal("unarchived operator result exposed", direct.Body)
		}
		headers := map[string]string{"X-Forwarded-Tool-Alias": "true"}
		for k, v := range user {
			headers[k] = v
		}
		w := do(srv, "POST", "/mcp", mcpCall(name, args), headers)
		var envelope struct {
			Result struct {
				Structured map[string]any `json:"structuredContent"`
			}
		}
		if err := json.Unmarshal(w.Body.Bytes(), &envelope); err != nil {
			t.Fatal(err)
		}
		got := envelope.Result.Structured
		if w.Code != http.StatusOK || got["task_id"] != task.TaskID || got["comparison_artifact_id"] != "comparison-a" || got["output_artifact_id"] != "result-a" {
			t.Fatal(name, got)
		}
		args["project_id"] = "project-b"
		w = do(srv, "POST", "/mcp", mcpCall(name, args), user)
		if w.Code != http.StatusNotFound || strings.Contains(w.Body.String(), "comparison-a") {
			t.Fatal(name, w.Body)
		}
	}
	if len(j.Snapshot()) != 0 {
		t.Fatal(j.Snapshot())
	}
}

func TestMotionCancellationOnOriginalTask(t *testing.T) {
	p := profiles.MotionTransferProfile()
	stopped := false
	srv, _ := newServer(p, profiles.SingleStagePlanner(p.Workloads[0]), &stopped)
	srv.ProjectACL = allowProject{}
	for _, initial := range []string{"queued", "running", "succeeded"} {
		t.Run(initial, func(t *testing.T) {
			task, _, err := srv.Ledger.CreateOrReplay(operator.Task{Tool: "h3motion.transfer", ProjectID: "project-a", OrganizationID: "org-1"})
			if err != nil {
				t.Fatal(err)
			}
			_, err = srv.Ledger.Update(task.TaskID, func(task *operator.Task) { task.Status = initial })
			if err != nil {
				t.Fatal(err)
			}
			for i := 0; i < 2; i++ {
				w := do(srv, "POST", "/mcp", mcpCall("h3motion.cancel", map[string]any{"task_id": task.TaskID}), user)
				if w.Code != http.StatusOK {
					t.Fatal(w.Body)
				}
			}
			got, err := srv.Ledger.Get("org-1", task.TaskID)
			if err != nil {
				t.Fatal(err)
			}
			want := initial
			if initial == "queued" {
				want = "cancelled"
			}
			if got.Status != want || got.CancelRequested != (initial != "succeeded") {
				t.Fatal(got)
			}
			if got.CancelRequested && got.Version != 1 {
				t.Fatal("duplicate cancellation changed the version", got)
			}
		})
	}
}

func TestMotionValidationProjectAdmission(t *testing.T) {
	p := profiles.MotionTransferProfile()
	stopped := false
	srv, j := newServer(p, profiles.SingleStagePlanner(p.Workloads[0]), &stopped)
	srv.Exec = nil
	srv.ProjectACL = allowProject{}
	srv.VerifyInput = func(string, string, string) (string, error) { return strings.Repeat("a", 64), nil }
	srv.ProbeMotion = func(context.Context, string, string) (map[string]any, error) {
		return map[string]any{"frames": 336}, nil
	}
	srv.MotionValidationProject = "validation-project"
	args := map[string]any{"project_id": "other-project", "source_artifact_id": "dance", "character_image_artifact_id": "shuning", "request_id": "first"}
	w := do(srv, "POST", "/mcp", mcpCall("h3motion.preflight", args), forwardedUser)
	if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"can_submit":false`) || !strings.Contains(w.Body.String(), `"blocked_reason":"RECIPE_NOT_READY"`) {
		t.Fatal(w.Body)
	}
	w = do(srv, "POST", "/mcp", mcpCall("h3motion.transfer", args), forwardedUser)
	if w.Code != http.StatusConflict {
		t.Fatal(w.Body)
	}
	args["project_id"] = srv.MotionValidationProject
	w = do(srv, "POST", "/mcp", mcpCall("h3motion.preflight", args), forwardedUser)
	if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), "validation_only") || !strings.Contains(w.Body.String(), `"can_submit":true`) || !strings.Contains(w.Body.String(), `"gpu_verified":false`) {
		t.Fatal(w.Body)
	}
	w = do(srv, "POST", "/mcp", mcpCall("h3motion.transfer", args), forwardedUser)
	if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), "queued") || !strings.Contains(w.Body.String(), "hmt-") {
		t.Fatal(w.Body)
	}
	if len(j.Snapshot()) != 0 {
		t.Fatal("preflight or queued-only submission started work")
	}
}

func TestMotionDashboardTaskScopeAndCancellation(t *testing.T) {
	p := profiles.MotionTransferProfile()
	stopped := false
	s, _ := newServer(p, profiles.SingleStagePlanner(p.Workloads[0]), &stopped)
	s.ProjectACL = allowProject{}
	task, _, err := s.Ledger.CreateOrReplay(operator.Task{OrganizationID: "org-1", ProjectID: "prj", Tool: "h3motion.transfer"})
	if err != nil {
		t.Fatal(err)
	}
	_, err = s.Ledger.Update(task.TaskID, func(row *operator.Task) { row.Status = "running" })
	if err != nil {
		t.Fatal(err)
	}
	headers := map[string]string{"X-User-Id": "u1", "X-Organization-Id": "org-1", "X-Project-Id": "another"}
	path := "/api/v1/tasks/" + task.TaskID
	if got := do(s, "POST", path+"/cancel", "", headers); got.Code != http.StatusNotFound {
		t.Fatal(got.Code)
	}
	if got := do(s, "GET", path, "", headers); got.Code != http.StatusNotFound {
		t.Fatal(got.Code)
	}
	headers["X-Project-Id"] = "prj"
	if got := do(s, "POST", path+"/cancel", "", headers); got.Code != http.StatusOK {
		t.Fatal(got.Code, got.Body)
	}
	current, err := s.Ledger.Get("org-1", task.TaskID)
	if err != nil || !current.CancelRequested || current.Status != "running" {
		t.Fatal(current, err)
	}
}

func TestFixedProcessingReplay(t *testing.T) {
	stopped := false
	p := profiles.EngineClusterProfile()
	const src = "vfa1_019b1234-4321-7123-8123-123456789abc"
	for _, tool := range []string{"videoh3.depth", "videoh3.regenerate2k", "videoh3.interpolate"} {
		t.Run(tool, func(t *testing.T) {
			s, _ := newServer(p, profiles.EngineClusterPlanner(p.Workloads), &stopped)
			s.ProjectACL = allowProject{}
			args := map[string]any{"source_artifact_id": "art_" + strings.Repeat("a", 32), "fixed_source_id": src, "project_id": "mine", "request_id": "fixed"}
			if w := do(s, "POST", "/mcp", mcpCall(tool, args), user); w.Code != 400 {
				t.Fatal("direct native input")
			}
			submit := func(h map[string]string) int {
				headers := map[string]string{"X-Forwarded-Tool-Alias": "true"}
				for k, v := range h {
					headers[k] = v
				}
				return do(s, "POST", "/mcp", mcpCall(tool, args), headers).Code
			}
			if submit(user) != 200 || submit(user) != 200 {
				t.Fatal("valid retry rejected")
			}
			if submit(map[string]string{"X-Organization-Id": "org-1", "X-User-Id": "other"}) != 409 {
				t.Fatal("owner changed")
			}
			args["fixed_source_id"] = src[:len(src)-1] + "d"
			if submit(user) != 409 {
				t.Fatal("source changed")
			}
			delete(args, "fixed_source_id")
			if submit(user) != 409 {
				t.Fatal("source removed")
			}
			rows := s.Ledger.List("org-1", "mine")
			if len(rows) != 1 || !rows[0].ArchiveOnResult || !rows[0].ArchivePending || rows[0].FixedInputs["source"] != src ||
				rows[0].InputArtifact != args["source_artifact_id"] {
				t.Fatal("fixed source missing")
			}
		})
	}
}
