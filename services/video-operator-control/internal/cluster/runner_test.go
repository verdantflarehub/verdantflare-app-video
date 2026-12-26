package cluster_test

import (
	"context"
	"io"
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

type rig struct {
	j      *testfakes.Journal
	leases *testfakes.Leases
	rt     *testfakes.Runtime
	eng    *testfakes.Engines
	runner *cluster.Runner
	ledger *operator.Ledger
	now    time.Time
}

func newRig(appID string, ws []engine.Workload, plan cluster.Planner, gpus map[string]string) *rig {
	j := &testfakes.Journal{}
	scope := map[string]bool{}
	for _, w := range ws {
		scope[w.Name] = true
	}
	r := &rig{j: j, now: time.Unix(1_800_000_000, 0)}
	r.leases = &testfakes.Leases{J: j, Holder: appID, Budget: 30000}
	r.rt = &testfakes.Runtime{J: j, Scope: scope, Replicas: map[string]int{}}
	r.eng = &testfakes.Engines{J: j, GPUs: gpus}
	r.ledger = operator.NewLedger("t")
	r.runner = &cluster.Runner{AppID: appID, Ledger: r.ledger, Leases: r.leases, Runtime: r.rt, Engines: r.eng, Workloads: ws, Plan: plan,
		Now: func() time.Time { return r.now }, Sleep: func(time.Duration) {}}
	return r
}

func clusterRig(gpus map[string]string) *rig {
	ws := profiles.EngineClusterWorkloads()
	return newRig(profiles.EngineClusterAppID, ws, profiles.EngineClusterPlanner(ws), gpus)
}

func (r *rig) run(t *testing.T, tool string, args map[string]any) operator.Task {
	t.Helper()
	p := profiles.EngineClusterProfile()
	if r.runner.AppID == profiles.CharSwapAppID {
		p = profiles.CharSwapProfile()
	}
	var spec operator.ToolSpec
	for _, s := range p.Tools {
		if s.Name == tool {
			spec = s
		}
	}
	params, in, err := spec.Normalize(args)
	if err != nil {
		t.Fatalf("normalize %s: %v", tool, err)
	}
	route, _ := params["route"].(string)
	task, _, err := r.ledger.CreateOrReplay(operator.Task{Tool: tool, OrganizationID: "org", ProjectID: "prj", Params: params, InputArtifact: in, Route: route, ParamsDigest: operator.Digest(tool, params)})
	if err != nil {
		t.Fatal(err)
	}
	r.runner.Execute(context.Background(), task.TaskID)
	out, _ := r.ledger.Get("", task.TaskID)
	return out
}

func indexOf(calls []string, prefix string) int {
	for i, c := range calls {
		if strings.HasPrefix(c, prefix) {
			return i
		}
	}
	return -1
}

func count(calls []string, prefix string) int {
	n := 0
	for _, c := range calls {
		if strings.HasPrefix(c, prefix) {
			n++
		}
	}
	return n
}

func TestEngineClusterOwnsExactlyFiveWorkloads(t *testing.T) {
	ws := profiles.EngineClusterWorkloads()
	want := []string{profiles.WorkloadFastH3, profiles.WorkloadRegen2K, profiles.WorkloadSingularity, profiles.WorkloadRIFE, profiles.WorkloadDepth}
	if len(ws) != 5 {
		t.Fatalf("expected 5 workloads, got %d", len(ws))
	}
	for i, w := range ws {
		if w.Name != want[i] {
			t.Fatalf("workload %d = %s, want %s", i, w.Name, want[i])
		}
		if w.Name == profiles.WorkloadCharSwap || w.Name == profiles.WorkloadLipSync {
			t.Fatalf("standalone operator workload leaked into cluster: %s", w.Name)
		}
	}
	m := map[string]engine.Workload{}
	for _, w := range ws {
		m[w.Name] = w
		if w.Resident || !w.IdleScaleToZero {
			t.Fatalf("%s must not stay resident without a lease (Resident=%v IdleScaleToZero=%v)", w.Name, w.Resident, w.IdleScaleToZero)
		}
	}
	if !m[profiles.WorkloadSingularity].ColdStandby || m[profiles.WorkloadSingularity].ExclusiveGroup != m[profiles.WorkloadFastH3].ExclusiveGroup {
		t.Fatal("Singularity must be the cold standby in the FastH3 exclusive group")
	}
	names := map[string]bool{}
	for _, tl := range profiles.EngineClusterProfile().Tools {
		names[tl.Name] = true
	}
	for _, n := range []string{"videoh3.generate", "videoh3.regenerate2k", "videoh3.interpolate", "videoh3.depth"} {
		if !names[n] {
			t.Fatalf("missing tool %s", n)
		}
	}
}

func TestSameCardP1P2P3HandoffThenDowngrade(t *testing.T) {
	r := clusterRig(nil) // every engine on GPU-0
	task := r.run(t, "videoh3.generate", map[string]any{"project_id": "prj", "prompt": "rain", "postprocess": map[string]any{"regenerate_2k": true, "rife": true}})
	if task.Status != "succeeded" {
		t.Fatalf("task failed: %+v", task)
	}
	calls := r.j.Snapshot()
	if count(calls, "lease.acquire:") != 1 || count(calls, "lease.release:") != 1 {
		t.Fatalf("same-card chain must hold exactly one lease: %v", calls)
	}
	if !strings.HasPrefix(calls[0], "lease.acquire:video-engine-cluster:generation:") {
		t.Fatalf("lease must be held by video-engine-cluster: %v", calls[0])
	}
	order := []string{
		"lease.acquire:video-engine-cluster:generation", "runtime.warm:" + profiles.WorkloadFastH3, "engine.submit:" + profiles.WorkloadFastH3,
		"runtime.warm:" + profiles.WorkloadRegen2K, "lease.handoff:L1:regenerate_2k", "runtime.reclaim:" + profiles.WorkloadFastH3, "engine.submit:" + profiles.WorkloadRegen2K + ":src=art-generation",
		"runtime.warm:" + profiles.WorkloadRIFE, "lease.downgrade:L1:postprocess_rife:4096", "runtime.reclaim:" + profiles.WorkloadRegen2K, "engine.submit:" + profiles.WorkloadRIFE + ":src=art-regenerate_2k",
		"lease.release:L1", "runtime.reclaim:" + profiles.WorkloadRIFE,
	}
	last := -1
	for _, o := range order {
		i := indexOf(calls[last+1:], o)
		if i < 0 {
			t.Fatalf("missing or out of order %q in %v", o, calls)
		}
		last += i + 1
	}
	for _, w := range profiles.EngineClusterWorkloads() {
		if r.rt.Replicas[w.Name] != 0 {
			t.Fatalf("expected %s scaled to 0 after pipeline release, got %d", w.Name, r.rt.Replicas[w.Name])
		}
	}
	if task.OutputArtifact != "art-postprocess_rife" {
		t.Fatalf("final artifact %s", task.OutputArtifact)
	}
}

func TestRIFEWaitsForLeasedCardWithoutReacquiring(t *testing.T) {
	for _, standalone := range []bool{true, false} {
		r := clusterRig(map[string]string{profiles.WorkloadRIFE: "GPU-1"})
		r.rt.Replicas[profiles.WorkloadRIFE] = 1
		switched := false
		r.runner.Sleep = func(time.Duration) {
			r.now = r.now.Add(time.Minute)
			switched = true
			r.eng.GPUs[profiles.WorkloadRIFE] = "GPU-0"
		}
		tool := "videoh3.interpolate"
		args := map[string]any{"project_id": "prj", "source_artifact_id": "art_src"}
		if !standalone {
			tool = "videoh3.regenerate2k"
			args["postprocess"] = map[string]any{"rife": true}
		}
		task := r.run(t, tool, args)
		calls := r.j.Snapshot()
		if task.Status != "succeeded" || !switched || count(calls, "lease.acquire:") != 1 ||
			indexOf(calls, "runtime.warm:"+profiles.WorkloadRIFE) < 0 || indexOf(calls, "engine.submit:"+profiles.WorkloadRIFE) < 0 {
			t.Fatalf("standalone=%v task=%+v calls=%v", standalone, task, calls)
		}
	}
}

func TestRIFEWrongCardTimesOutWithoutSubmitting(t *testing.T) {
	r := clusterRig(map[string]string{profiles.WorkloadRIFE: "GPU-1"})
	r.runner.Sleep = func(time.Duration) { r.now = r.now.Add(time.Hour) }
	task := r.run(t, "videoh3.interpolate", map[string]any{"project_id": "prj", "source_artifact_id": "art_src"})
	calls := r.j.Snapshot()
	if task.Status != "failed" || indexOf(calls, "engine.submit:") >= 0 || indexOf(calls, "lease.release:L1") < 0 ||
		count(calls, "lease.acquire:") != 1 {
		t.Fatalf("wrong-card execution: %+v %v", task, calls)
	}
}

func TestDowngradeFallsBackToHandoffBeforeCutover(t *testing.T) {
	r := clusterRig(nil)
	r.leases.SkipDown = true
	task := r.run(t, "videoh3.regenerate2k", map[string]any{"project_id": "prj", "source_artifact_id": "art_src", "postprocess": map[string]any{"rife": true}})
	if task.Status != "succeeded" || indexOf(task.Trace, "handoff-fallback:postprocess_rife") < 0 {
		t.Fatalf("expected handoff fallback: %+v", task)
	}
}

func TestSingularityColdStandbyRouteSwitch(t *testing.T) {
	r := clusterRig(nil)
	r.rt.Replicas[profiles.WorkloadFastH3] = 1
	task := r.run(t, "videoh3.generate", map[string]any{"project_id": "prj", "prompt": "x", "route": "h3-singularity"})
	if task.Status != "succeeded" {
		t.Fatalf("task failed: %+v", task)
	}
	calls := r.j.Snapshot()
	rc := indexOf(calls, "runtime.reclaim:"+profiles.WorkloadFastH3)
	wm := indexOf(calls, "runtime.warm:"+profiles.WorkloadSingularity)
	if rc < 0 || wm < 0 || rc > wm {
		t.Fatalf("FastH3 must be reclaimed before warming Singularity: %v", calls)
	}
	if indexOf(calls, "engine.submit:"+profiles.WorkloadFastH3) >= 0 {
		t.Fatal("explicit Singularity route must never run on FastH3")
	}
	// Default route stays on FastH3 and never silently falls back.
	r2 := clusterRig(nil)
	t2 := r2.run(t, "videoh3.generate", map[string]any{"project_id": "prj", "prompt": "x"})
	if t2.Route != "h3-fasth3" || indexOf(r2.j.Snapshot(), "engine.submit:"+profiles.WorkloadFastH3) < 0 {
		t.Fatalf("default route must be FastH3: %+v", t2)
	}
	if _, _, err := profiles.EngineClusterProfile().Tools[0].Normalize(map[string]any{"prompt": "x", "route": "h3-sol"}); err == nil {
		t.Fatal("routes outside the cluster must be rejected")
	}
}

func TestFailedStageReleasesLease(t *testing.T) {
	r := clusterRig(nil)
	r.eng.Fail = map[string]bool{profiles.WorkloadDepth: true}
	task := r.run(t, "videoh3.depth", map[string]any{"project_id": "prj", "source_artifact_id": "art_src"})
	if task.Status != "failed" || task.ErrorCode != "runtime_rejected" {
		t.Fatalf("expected failed: %+v", task)
	}
	if count(r.j.Snapshot(), "lease.release:") != 1 || r.rt.Replicas[profiles.WorkloadDepth] != 0 {
		t.Fatalf("lease or replica leaked: replicas=%d calls=%v", r.rt.Replicas[profiles.WorkloadDepth], r.j.Snapshot())
	}
}

func TestAppStoppedBlocksLease(t *testing.T) {
	r := clusterRig(nil)
	r.runner.IsStopped = func(context.Context) bool { return true }
	task := r.run(t, "videoh3.interpolate", map[string]any{"project_id": "prj", "source_artifact_id": "art_src"})
	if task.ErrorCode != "APP_STOPPED" || count(r.j.Snapshot(), "lease.acquire") != 0 {
		t.Fatalf("stopped app must not acquire: %+v %v", task, r.j.Snapshot())
	}
}

func TestCharSwapOwnIdleScaleToZero(t *testing.T) {
	ws := profiles.CharSwapWorkloads()
	r := newRig(profiles.CharSwapAppID, ws, profiles.SingleStagePlanner(ws[0]), nil)
	task := r.run(t, "h3charswap.swap", map[string]any{"project_id": "prj", "source_artifact_id": "art_v", "character_image_artifact_id": "art_i", "prompt": "swap"})
	if task.Status != "succeeded" {
		t.Fatalf("swap failed: %+v", task)
	}
	calls := r.j.Snapshot()
	if indexOf(calls, "lease.acquire:video-minimax-h3-character-swap:character_swap") < 0 || indexOf(calls, "lease.downgrade") >= 0 || indexOf(calls, "lease.handoff") >= 0 {
		t.Fatalf("character swap must use its own single-stage lease: %v", calls)
	}
	if r.rt.Replicas[profiles.WorkloadCharSwap] != 0 {
		t.Fatal("engine must be reclaimed to zero before releasing lease")
	}
	// Simulate an orphaned non-manual replica to verify the idle reaper safety net.
	r.rt.Replicas[profiles.WorkloadCharSwap] = 1
	r.now = r.now.Add(5 * time.Minute)
	if got := r.runner.ReapIdle(context.Background()); len(got) != 0 {
		t.Fatalf("reaped before idle window: %v", got)
	}
	r.now = r.now.Add(6 * time.Minute)
	got := r.runner.ReapIdle(context.Background())
	if len(got) != 1 || got[0] != profiles.WorkloadCharSwap || r.rt.Replicas[profiles.WorkloadCharSwap] != 0 {
		t.Fatalf("idle reclaim not applied: %v %v", got, r.j.Snapshot())
	}
}

func TestClusterReaperReclaimsOrphanedIdleWorkloads(t *testing.T) {
	r := clusterRig(nil)
	for _, w := range []string{profiles.WorkloadRIFE, profiles.WorkloadRegen2K, profiles.WorkloadDepth, profiles.WorkloadFastH3} {
		r.rt.Replicas[w] = 1
	}
	_ = r.runner.ReapIdle(context.Background()) // boot tick: nothing is idle yet
	r.now = r.now.Add(time.Hour)
	got := strings.Join(r.runner.ReapIdle(context.Background()), ",")
	for _, w := range []string{profiles.WorkloadRIFE, profiles.WorkloadRegen2K, profiles.WorkloadDepth, profiles.WorkloadFastH3} {
		if !strings.Contains(got, w) || r.rt.Replicas[w] != 0 {
			t.Fatalf("idle workload %s not reaped to zero: got=%s replicas=%d", w, got, r.rt.Replicas[w])
		}
	}
}

func TestManualStartStopUsesLeaseAndReclaim(t *testing.T) {
	r := clusterRig(nil)
	ctx := context.Background()
	if err := r.runner.Start(ctx, profiles.WorkloadDepth); err != nil {
		t.Fatal(err)
	}
	if err := r.runner.Stop(ctx, profiles.WorkloadDepth); err != nil {
		t.Fatal(err)
	}
	calls := r.j.Snapshot()
	order := []string{"lease.acquire:video-engine-cluster:depth", "runtime.warm:" + profiles.WorkloadDepth, "runtime.reclaim:" + profiles.WorkloadDepth, "lease.release:"}
	last := -1
	for _, o := range order {
		i := indexOf(calls[last+1:], o)
		if i < 0 {
			t.Fatalf("missing %q in %v", o, calls)
		}
		last += i + 1
	}
	if err := r.runner.Start(ctx, profiles.WorkloadLipSync); err == nil {
		t.Fatal("workload outside scope must be refused")
	}
}

type motionCancelEngine struct {
	*testfakes.Engines
	request       func()
	polls         int
	cancellations []string
}

type queuedFirstLease struct{ *testfakes.Leases }

func (q queuedFirstLease) Acquire(ctx context.Context, req lease.AcquireRequest) (lease.Lease, error) {
	l, err := q.Leases.Acquire(ctx, req)
	l.State = "queued"
	return l, err
}

func TestMotionFailureAfterGPUWaitRecordsRenderStage(t *testing.T) {
	p := profiles.MotionTransferProfile()
	w := p.Workloads[0]
	r := newRig(p.AppID, p.Workloads, profiles.SingleStagePlanner(w), nil)
	r.runner.Leases = queuedFirstLease{r.leases}
	r.eng.Fail = map[string]bool{w.Name: true}
	task, _, err := r.ledger.CreateOrReplay(operator.Task{Tool: "h3motion.transfer", ProjectID: "p"})
	if err != nil {
		t.Fatal(err)
	}
	r.runner.Execute(context.Background(), task.TaskID)
	task, err = r.ledger.Get("", task.TaskID)
	if err != nil || task.Status != "failed" || task.Stage != w.StageID || count(r.j.Snapshot(), "engine.submit:") != 1 {
		t.Fatal(task, err, r.j.Snapshot())
	}
}

func TestMissingMotionWeightsDuringWarm(t *testing.T) {
	p := profiles.MotionTransferProfile()
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodGet || req.URL.Path != "/health" {
			t.Errorf("unexpected worker request %s %s", req.Method, req.URL.Path)
		}
		_, _ = io.WriteString(w, `{"ready":false,"model_error":"MODEL_WEIGHTS_MISSING"}`)
	}))
	defer worker.Close()
	p.Workloads[0].URL = worker.URL
	r := newRig(p.AppID, p.Workloads, profiles.SingleStagePlanner(p.Workloads[0]), nil)
	r.runner.Engines = &engine.HTTPClient{}
	task, _, err := r.ledger.CreateOrReplay(operator.Task{Tool: "h3motion.transfer", ProjectID: "p"})
	if err != nil {
		t.Fatal(err)
	}
	r.runner.Execute(context.Background(), task.TaskID)
	task, err = r.ledger.Get("", task.TaskID)
	if err != nil || task.Status != "failed" || task.ErrorCode != "MODEL_WEIGHTS_MISSING" || len(r.leases.Held) != 0 || r.rt.Replicas[p.Workloads[0].Name] != 0 {
		t.Fatal(task, err, r.j.Snapshot())
	}
	calls := r.j.Snapshot()
	reclaimed := indexOf(calls, "runtime.reclaim:"+p.Workloads[0].Name)
	released := indexOf(calls, "lease.release:")
	if reclaimed < 0 || released <= reclaimed {
		t.Fatalf("warm failure must retire the worker before releasing the reservation: %v", calls)
	}
}

func TestResumeRunningMotionCancellationUsesOriginalStage(t *testing.T) {
	p := profiles.MotionTransferProfile()
	r := newRig(p.AppID, p.Workloads, profiles.SingleStagePlanner(p.Workloads[0]), nil)
	task, _, err := r.ledger.CreateOrReplay(operator.Task{Tool: "h3motion.transfer", ProjectID: "prj"})
	if err != nil {
		t.Fatal(err)
	}
	_, err = r.ledger.Update(task.TaskID, func(task *operator.Task) {
		task.Status, task.LeaseID = "running", "original"
		task.RequestCancellation()
	})
	if err != nil {
		t.Fatal(err)
	}
	r.leases.Held = map[string]lease.Lease{"original": {LeaseID: "original", HolderTaskID: task.TaskID, StageID: "motion_transfer", State: "leased"}}
	eng := &motionCancelEngine{Engines: r.eng, request: func() {}}
	r.runner.Engines = eng
	if err := r.runner.ResumeMotion(context.Background(), task.TaskID); err != nil {
		t.Fatal(err)
	}
	got, err := r.ledger.Get("", task.TaskID)
	if err != nil || got.Status != "cancelled" || got.LeaseID != "" || len(eng.cancellations) != 3 {
		t.Fatal(got, err, eng.cancellations)
	}
	for _, stage := range eng.cancellations {
		if stage != task.TaskID+"-s1" {
			t.Fatal(stage)
		}
	}
	for _, entry := range r.j.Snapshot() {
		if strings.Contains(entry, "submit") || strings.Contains(entry, "acquire") || strings.Contains(entry, "warm") {
			t.Fatal(entry)
		}
	}
}

func (e *motionCancelEngine) Cancel(_ context.Context, _ engine.Workload, stage string) error {
	e.cancellations = append(e.cancellations, stage)
	return nil
}

func (e *motionCancelEngine) Poll(_ context.Context, _ engine.Workload, _ string, _ string) (engine.StageResult, error) {
	e.polls++
	if e.polls == 1 {
		e.request()
		return engine.StageResult{Status: "running"}, nil
	}
	return engine.StageResult{Status: "cancelled", WorkerSettled: e.polls >= 3}, nil
}

func TestMotionCancelWaitsForWorkerSettlement(t *testing.T) {
	p := profiles.MotionTransferProfile()
	r := newRig(p.AppID, p.Workloads, profiles.SingleStagePlanner(p.Workloads[0]), nil)
	task, _, err := r.ledger.CreateOrReplay(operator.Task{Tool: "h3motion.transfer", OrganizationID: "org", ProjectID: "prj", Params: map[string]any{"source_artifact_id": "dance"}})
	if err != nil {
		t.Fatal(err)
	}
	eng := &motionCancelEngine{Engines: r.eng, request: func() {
		if _, err := r.ledger.Update(task.TaskID, func(task *operator.Task) { task.RequestCancellation() }); err != nil {
			t.Fatal(err)
		}
	}}
	r.runner.Engines = eng
	r.runner.Execute(context.Background(), task.TaskID)
	got, err := r.ledger.Get("org", task.TaskID)
	if err != nil || got.Status != "cancelled" || !got.CancelRequested || eng.polls != 3 || len(eng.cancellations) != 2 {
		t.Fatal(got, err, eng.polls, eng.cancellations)
	}
	for _, stage := range eng.cancellations {
		if stage != task.TaskID+"-s1" {
			t.Fatal(stage)
		}
	}
}

type receiptEngine struct{ *testfakes.Engines }

func (e receiptEngine) Poll(_ context.Context, w engine.Workload, id, projectID string) (engine.StageResult, error) {
	prev := map[string]string{"regenerate_2k": "generation", "postprocess_rife": "regenerate_2k"}
	return engine.StageResult{Status: "succeeded", WorkerSettled: true, ArtifactID: "art-" + w.StageID,
		Output: map[string]any{"input_sha256": prev[w.StageID], "output_sha256": w.StageID,
			"media": map[string]any{"sha256": w.StageID}}}, nil
}

func TestH3FinalStageEvidence(t *testing.T) {
	r := clusterRig(nil)
	r.runner.Engines = receiptEngine{r.eng}
	task := r.run(t, "videoh3.generate", map[string]any{"project_id": "prj", "prompt": "rain", "postprocess": map[string]any{"regenerate_2k": true, "rife": true}})
	s := task.StageOutputs
	if task.Status != "succeeded" || s["output_sha256"] != "postprocess_rife" || s["media"].(map[string]any)["sha256"] != "postprocess_rife" ||
		s["generation_sha256"] != "generation" || s["regenerate_2k_input_sha256"] != "generation" ||
		s["regenerate_2k_sha256"] != "regenerate_2k" || s["postprocess_rife_input_sha256"] != "regenerate_2k" ||
		s["postprocess_rife_sha256"] != "postprocess_rife" {
		t.Fatal(s)
	}
}
