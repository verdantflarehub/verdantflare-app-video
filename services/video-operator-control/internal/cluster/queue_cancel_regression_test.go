package cluster_test

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/cluster"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/lease"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/testfakes"
)

type expiringHeartbeatLeases struct {
	*testfakes.Leases
	expireAfter int
	beats       int
}

func (e *expiringHeartbeatLeases) Heartbeat(ctx context.Context, l lease.Lease) (lease.Lease, error) {
	e.beats++
	if e.beats >= e.expireAfter {
		return lease.Lease{}, &lease.Error{Status: 409, Code: "LEASE_EXPIRED", Message: "reconciled_unbound_idle_gpu"}
	}
	return e.Leases.Heartbeat(ctx, l)
}

type failingHealthEngine struct {
	*testfakes.Engines
	healthErr   error
	healthIdent *engine.Identity
	pollResult  *engine.StageResult
	warmWait    chan struct{}
}

func (f *failingHealthEngine) Health(ctx context.Context, w engine.Workload) (engine.Identity, error) {
	if f.warmWait != nil {
		<-f.warmWait
	}
	if f.healthIdent != nil {
		return *f.healthIdent, nil
	}
	if f.healthErr != nil {
		return engine.Identity{}, f.healthErr
	}
	return f.Engines.Health(ctx, w)
}

func (f *failingHealthEngine) Poll(ctx context.Context, w engine.Workload, taskID, projectID string) (engine.StageResult, error) {
	if f.pollResult != nil {
		return *f.pollResult, nil
	}
	return f.Engines.Poll(ctx, w, taskID, projectID)
}

func newTestDoubles(p operator.Profile) (*testfakes.Leases, *testfakes.Runtime, *testfakes.Engines) {
	j := &testfakes.Journal{}
	scope := map[string]bool{}
	for _, w := range p.Workloads {
		scope[w.Name] = true
	}
	return &testfakes.Leases{J: j, Holder: p.AppID},
		&testfakes.Runtime{J: j, Desired: "running", Scope: scope, Replicas: map[string]int{}},
		&testfakes.Engines{J: j, GPUs: map[string]string{}, Fail: map[string]bool{}}
}

func TestWarmAbortsImmediatelyOnExpiredLease(t *testing.T) {
	p := profiles.EngineClusterProfile()
	baseLeases, rt, baseEng := newTestDoubles(p)
	expLeases := &expiringHeartbeatLeases{Leases: baseLeases, expireAfter: 2}
	eng := &failingHealthEngine{
		Engines:     baseEng,
		healthIdent: &engine.Identity{Ready: false},
	}
	ledger := operator.NewLedger(p.TaskPrefix)
	runner := &cluster.Runner{
		AppID: p.AppID, Ledger: ledger, Leases: expLeases, Runtime: rt, Engines: eng,
		Workloads: p.Workloads, Plan: profiles.EngineClusterPlanner(p.Workloads),
		PollInterval: time.Millisecond, ReadyTimeout: 15 * time.Minute,
		Sleep: func(time.Duration) {},
	}
	task, _, err := ledger.CreateOrReplay(operator.Task{
		AppID: p.AppID, Tool: "videoh3.generate", Source: "mcp",
		UserID: "u1", OrganizationID: "org1", ProjectID: "prj1",
		ParamsDigest: "d1", Route: "h3-singularity",
		Params: map[string]any{"prompt": "test", "route": "h3-singularity"},
	})
	if err != nil {
		t.Fatal(err)
	}
	runner.Execute(context.Background(), task.TaskID)
	got, err := ledger.Get("org1", task.TaskID)
	if err != nil {
		t.Fatal(err)
	}
	if got.Status != "failed" || got.ErrorCode != "GPU_LEASE_LOST" || got.FailedStage != "warming_engine" {
		t.Fatalf("expected fast GPU_LEASE_LOST at warming_engine, got %+v", got)
	}
	if expLeases.beats > 3 {
		t.Fatalf("expected fast abort on expired heartbeat, got %d heartbeats", expLeases.beats)
	}
}

func TestWarmFailsFastOnFatalWeightMissing(t *testing.T) {
	p := profiles.EngineClusterProfile()
	leases, rt, baseEng := newTestDoubles(p)
	eng := &failingHealthEngine{
		Engines:     baseEng,
		healthIdent: &engine.Identity{Ready: false, ModelError: "weight_missing:MiniMax-H3-video_vae"},
	}
	ledger := operator.NewLedger(p.TaskPrefix)
	runner := &cluster.Runner{
		AppID: p.AppID, Ledger: ledger, Leases: leases, Runtime: rt, Engines: eng,
		Workloads: p.Workloads, Plan: profiles.EngineClusterPlanner(p.Workloads),
		PollInterval: time.Millisecond, ReadyTimeout: 15 * time.Minute,
		Sleep: func(time.Duration) {},
	}
	task, _, err := ledger.CreateOrReplay(operator.Task{
		AppID: p.AppID, Tool: "videoh3.generate", Source: "mcp",
		UserID: "u1", OrganizationID: "org1", ProjectID: "prj1",
		ParamsDigest: "d-weight", Route: "h3-fasth3",
		Params: map[string]any{"prompt": "test", "route": "h3-fasth3"},
	})
	if err != nil {
		t.Fatal(err)
	}
	runner.Execute(context.Background(), task.TaskID)
	got, err := ledger.Get("org1", task.TaskID)
	if err != nil {
		t.Fatal(err)
	}
	if got.Status != "failed" || got.ErrorCode != "weight_missing:MiniMax-H3-video_vae" {
		t.Fatalf("expected fast weight_missing failure, got %+v", got)
	}
	if got.ErrorRetryable == nil || *got.ErrorRetryable {
		t.Fatalf("expected non-retryable weight failure, got %+v", got.ErrorRetryable)
	}
}

func TestQueuedTaskShowsWaitReasonAndCanCancelViaMCP(t *testing.T) {
	gate := make(chan struct{})
	p := profiles.EngineClusterProfile()
	leases, rt, baseEng := newTestDoubles(p)
	eng := &failingHealthEngine{
		Engines:  baseEng,
		warmWait: gate,
	}
	ledger := operator.NewLedger(p.TaskPrefix)
	runner := &cluster.Runner{
		AppID: p.AppID, Ledger: ledger, Leases: leases, Runtime: rt, Engines: eng,
		Workloads: p.Workloads, Plan: profiles.EngineClusterPlanner(p.Workloads),
		PollInterval: 5 * time.Millisecond, ReadyTimeout: 5 * time.Second,
	}
	srv := &operator.Server{Profile: p, Ledger: ledger, Exec: runner, Async: true}

	callMCP := func(tool string, args map[string]any) map[string]any {
		body, _ := json.Marshal(map[string]any{
			"jsonrpc": "2.0", "id": "1", "method": "tools/call",
			"params": map[string]any{"name": tool, "arguments": args},
		})
		req := httptest.NewRequest(http.MethodPost, "/mcp", strings.NewReader(string(body)))
		req.Header.Set("X-User-Id", "u1")
		req.Header.Set("X-Organization-Id", "org1")
		req.Header.Set("X-Project-Id", "prj1")
		rec := httptest.NewRecorder()
		srv.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("%s HTTP %d: %s", tool, rec.Code, rec.Body.String())
		}
		var rpc struct {
			Result struct {
				Structured map[string]any `json:"structuredContent"`
			} `json:"result"`
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &rpc); err != nil {
			t.Fatal(err)
		}
		return rpc.Result.Structured
	}

	t1 := callMCP("videoh3.generate", map[string]any{"project_id": "prj1", "prompt": "first", "route": "h3-singularity", "request_id": "k1"})
	t1ID := t1["task_id"].(string)

	// Wait until t1 enters warming so the slot is busy.
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if st := callMCP("videoh3.status", map[string]any{"task_id": t1ID}); st["status"] == "warming" {
			if st["wait_reason"] != "waiting_engine_recovery" || st["cancellable"] != true {
				t.Fatalf("expected warming wait_reason & cancellable, got %+v", st)
			}
			break
		}
		time.Sleep(10 * time.Millisecond)
	}

	t2 := callMCP("videoh3.generate", map[string]any{"project_id": "prj1", "prompt": "second", "route": "h3-fasth3", "request_id": "k2"})
	t2ID := t2["task_id"].(string)
	if t2["wait_reason"] != "waiting_slot" || t2["blocking_task_id"] != t1ID || t2["cancellable"] != true {
		t.Fatalf("expected waiting_slot on submit while busy, got %+v", t2)
	}
	if !strings.Contains(t2["wait_detail"].(string), t1ID) {
		t.Fatalf("expected wait_detail to name blocking task %s, got %+v", t1ID, t2["wait_detail"])
	}

	cancelled := callMCP("videoh3.cancel", map[string]any{"task_id": t2ID})
	if cancelled["status"] != "cancelled" {
		t.Fatalf("expected immediate cancel for queued task, got %+v", cancelled)
	}

	close(gate)
	// Let t1 finish cleanly.
	deadline = time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if st := callMCP("videoh3.status", map[string]any{"task_id": t1ID}); st["status"] == "succeeded" {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func TestEngineFailureSurfacesStageDetailAndProfileRecentFailure(t *testing.T) {
	nonRetry := false
	p := profiles.EngineClusterProfile()
	leases, rt, baseEng := newTestDoubles(p)
	eng := &failingHealthEngine{
		Engines: baseEng,
		pollResult: &engine.StageResult{
			Status:         "failed",
			WorkerSettled:  true,
			ErrorCode:      "omni_start_failed",
			ErrorMessage:   "vllm-omni exited with code 1: LocalEntryNotFoundError: MiniMaxAI/MiniMax-H3",
			ErrorStage:     "warming",
			ErrorRetryable: &nonRetry,
		},
	}
	ledger := operator.NewLedger(p.TaskPrefix)
	runner := &cluster.Runner{
		AppID: p.AppID, Ledger: ledger, Leases: leases, Runtime: rt, Engines: eng,
		Workloads: p.Workloads, Plan: profiles.EngineClusterPlanner(p.Workloads),
		PollInterval: time.Millisecond, Sleep: func(time.Duration) {},
	}
	srv := &operator.Server{Profile: p, Ledger: ledger, Exec: runner, Async: false}

	body, _ := json.Marshal(map[string]any{
		"jsonrpc": "2.0", "id": "1", "method": "tools/call",
		"params": map[string]any{"name": "videoh3.generate", "arguments": map[string]any{
			"project_id": "prj1", "prompt": "rain", "route": "h3-fasth3", "request_id": "k-fail",
		}},
	})
	req := httptest.NewRequest(http.MethodPost, "/mcp", strings.NewReader(string(body)))
	req.Header.Set("X-User-Id", "u1")
	req.Header.Set("X-Organization-Id", "org1")
	req.Header.Set("X-Project-Id", "prj1")
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	var rpc struct {
		Result struct {
			Structured map[string]any `json:"structuredContent"`
		} `json:"result"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &rpc); err != nil {
		t.Fatal(err)
	}
	out := rpc.Result.Structured
	if out["status"] != "failed" || out["failed_stage"] != "warming" {
		t.Fatalf("expected failed at warming, got %+v", out)
	}
	errObj := out["error"].(map[string]any)
	if errObj["code"] != "omni_start_failed" || errObj["retryable"] != false || errObj["message"] != nil || strings.Contains(rec.Body.String(), "LocalEntryNotFoundError") {
		t.Fatalf("expected public error code & retryable=false, got %+v", errObj)
	}
	if saved, err := ledger.Get("org1", out["task_id"].(string)); err != nil || !strings.Contains(saved.ErrorMessage, "LocalEntryNotFoundError") {
		t.Fatal("lost internal engine diagnostic")
	}

	profReq := httptest.NewRequest(http.MethodGet, "/api/v1/profile", nil)
	profReq.Header.Set("X-User-Id", "u1")
	profReq.Header.Set("X-Organization-Id", "org1")
	profRec := httptest.NewRecorder()
	srv.ServeHTTP(profRec, profReq)
	var prof map[string]any
	if err := json.Unmarshal(profRec.Body.Bytes(), &prof); err != nil {
		t.Fatal(err)
	}
	qs := prof["queueState"].(map[string]any)
	rf := qs["recent_failures"].(map[string]any)
	fasth3Fail := rf["video-minimax-h3-fasth3"].(map[string]any)
	if fasth3Fail["error_code"] != "omni_start_failed" {
		t.Fatalf("expected profile recent_failures for fasth3, got %+v", rf)
	}
}

type transientConflictLeases struct {
	*testfakes.Leases
	conflicts int
}

func (c *transientConflictLeases) Heartbeat(ctx context.Context, l lease.Lease) (lease.Lease, error) {
	if c.conflicts == 0 {
		c.conflicts++
		return lease.Lease{}, &lease.Error{Status: 409, Code: "VERSION_CONFLICT", Message: "stale version"}
	}
	return c.Leases.Heartbeat(ctx, l)
}

type flipReadyEngine struct {
	*testfakes.Engines
	calls int
}

func (f *flipReadyEngine) Health(ctx context.Context, w engine.Workload) (engine.Identity, error) {
	f.calls++
	if f.calls < 3 {
		return engine.Identity{Ready: false}, nil
	}
	return f.Engines.Health(ctx, w)
}

func TestWarmSurvivesTransient409ConflictAndClient400DoesNotDegrade(t *testing.T) {
	p := profiles.EngineClusterProfile()
	baseLeases, rt, baseEng := newTestDoubles(p)
	leases := &transientConflictLeases{Leases: baseLeases}
	eng := &flipReadyEngine{Engines: baseEng}
	now := time.Date(2026, 12, 15, 12, 0, 0, 0, time.UTC)
	ledger := operator.NewLedger(p.TaskPrefix)
	runner := &cluster.Runner{
		AppID: p.AppID, Ledger: ledger, Leases: leases, Runtime: rt, Engines: eng,
		Workloads: p.Workloads, Plan: profiles.EngineClusterPlanner(p.Workloads),
		PollInterval: time.Millisecond, ReadyTimeout: time.Minute,
		Now:   func() time.Time { return now },
		Sleep: func(time.Duration) {},
	}
	task, _, err := ledger.CreateOrReplay(operator.Task{
		AppID: p.AppID, Tool: "videoh3.generate", Source: "mcp",
		UserID: "u1", OrganizationID: "org1", ProjectID: "prj1",
		ParamsDigest: "d-409", Route: "h3-fasth3",
		Params: map[string]any{"prompt": "test", "route": "h3-fasth3"},
	})
	if err != nil {
		t.Fatal(err)
	}
	runner.Execute(context.Background(), task.TaskID)
	got, err := ledger.Get("org1", task.TaskID)
	if err != nil {
		t.Fatal(err)
	}
	if got.Status != "succeeded" {
		t.Fatalf("expected transient 409 VERSION_CONFLICT heartbeat not to abort warm, got %+v", got)
	}

	// Client 4xx (omni_http_400) must NOT mark the workload degraded in QueueSnapshot.
	eng400 := &failingHealthEngine{
		Engines: baseEng,
		pollResult: &engine.StageResult{
			Status:        "failed",
			WorkerSettled: true,
			ErrorCode:     "omni_http_400",
			ErrorMessage:  "invalid prompt parameter",
		},
	}
	runner.Engines = eng400
	t400, _, err := ledger.CreateOrReplay(operator.Task{
		AppID: p.AppID, Tool: "videoh3.generate", Source: "mcp",
		UserID: "u1", OrganizationID: "org1", ProjectID: "prj1",
		ParamsDigest: "d-400", Route: "h3-fasth3",
		Params: map[string]any{"prompt": "bad", "route": "h3-fasth3"},
	})
	if err != nil {
		t.Fatal(err)
	}
	runner.Execute(context.Background(), t400.TaskID)
	if snap := runner.QueueSnapshot(); len(snap.RecentFailures) != 0 {
		t.Fatalf("expected client 400 not to degrade workload, got %+v", snap.RecentFailures)
	}

	// Engine failure should expire after TTL (10m).
	eng500 := &failingHealthEngine{
		Engines: baseEng,
		pollResult: &engine.StageResult{
			Status:        "failed",
			WorkerSettled: true,
			ErrorCode:     "omni_start_failed",
		},
	}
	runner.Engines = eng500
	t500, _, err := ledger.CreateOrReplay(operator.Task{
		AppID: p.AppID, Tool: "videoh3.generate", Source: "mcp",
		UserID: "u1", OrganizationID: "org1", ProjectID: "prj1",
		ParamsDigest: "d-500", Route: "h3-fasth3",
		Params: map[string]any{"prompt": "boom", "route": "h3-fasth3"},
	})
	if err != nil {
		t.Fatal(err)
	}
	runner.Execute(context.Background(), t500.TaskID)
	if snap := runner.QueueSnapshot(); len(snap.RecentFailures) != 1 {
		t.Fatalf("expected omni_start_failed recorded in RecentFailures, got %+v", snap.RecentFailures)
	}
	now = now.Add(11 * time.Minute)
	if snap := runner.QueueSnapshot(); len(snap.RecentFailures) != 0 {
		t.Fatalf("expected RecentFailures to expire after 10m TTL, got %+v", snap.RecentFailures)
	}
}
