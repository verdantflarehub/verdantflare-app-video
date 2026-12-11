package cluster_test

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/lease"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/testfakes"
)

type firstStageGuard struct {
	*testfakes.Engines
	rig   *rig
	bound *bool
}

func (f *firstStageGuard) Submit(ctx context.Context, w engine.Workload, id string, p map[string]any, h map[string]string) error {
	if !*f.bound || f.rig.rt.Replicas[w.Name] != 1 || h["X-VF-GPU-Lease-ID"] != "L2" || h["X-VF-GPU-UUID"] != "GPU-0" || h["X-VF-GPU-Pod-UID"] != "pod-"+w.Name {
		return fmt.Errorf("gpu_uuid_mismatch or missing ready bound Pod: %v", h)
	}
	return f.Engines.Submit(ctx, w, id, p, h)
}

func TestFirstStageCrossCardReacquiresWithoutReclaimingReadyPod(t *testing.T) {
	for _, tc := range []struct {
		name         string
		abortStatus  int
		acquireFails bool
	}{
		{name: "abort-unstarted"},
		{name: "legacy-400", abortStatus: 400},
		{name: "legacy-409", abortStatus: 409},
		{name: "reacquire-fails", acquireFails: true},
		{name: "release-fails", abortStatus: 500},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := clusterRig(nil)
			bound, releasedOld, releasedNew := false, false, false
			acquires, aborts, fallbacks := 0, 0, 0
			var initialKey string
			var current lease.Lease
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				if req.Method == http.MethodGet {
					json.NewEncoder(w).Encode(current)
					return
				}
				var body map[string]any
				if err := json.NewDecoder(req.Body).Decode(&body); err != nil {
					t.Error(err)
					w.WriteHeader(400)
					return
				}
				switch {
				case strings.HasSuffix(req.URL.Path, "/acquire"):
					acquires++
					gpu, id := "GPU-1", "L1"
					if acquires == 1 {
						initialKey, _ = body["idempotency_key"].(string)
						if _, ok := body["candidate_gpu_uuids"]; ok {
							t.Error("initial acquire unexpectedly constrained")
						}
					} else {
						if !releasedOld || r.rt.Replicas[profiles.WorkloadFastH3] != 1 || count(r.j.Snapshot(), "runtime.reclaim:") != 0 {
							t.Error("old lease not released or ready Pod reclaimed before reacquire")
						}
						if body["idempotency_key"] != initialKey+":GPU-0" || !reflect.DeepEqual(body["candidate_gpu_uuids"], []any{"GPU-0"}) {
							t.Errorf("conflicting key or wrong candidates: %v", body)
							w.WriteHeader(409)
							return
						}
						if tc.acquireFails {
							w.WriteHeader(503)
							fmt.Fprint(w, `{"code":"GPU_UNAVAILABLE"}`)
							return
						}
						gpu, id = "GPU-0", "L2"
					}
					current = lease.Lease{LeaseID: id, State: "leased", GPUUUIDs: []string{gpu}, StageID: "generation", FencingToken: int64(acquires), Version: 1}
					r.j.Add("scheduler.acquire:" + id)
				case strings.HasSuffix(req.URL.Path, "/L1/release"):
					if bound || r.rt.Replicas[profiles.WorkloadFastH3] != 1 {
						t.Error("wrong-card lease bound or ready Pod reclaimed during release")
					}
					if body["worker_settled"] == false && body["reclaim_mode"] == "abort_unstarted" {
						aborts++
						if tc.abortStatus != 0 {
							w.WriteHeader(tc.abortStatus)
							fmt.Fprint(w, `{"code":"UNSUPPORTED_ABORT"}`)
							return
						}
					} else {
						fallbacks++
						if body["worker_settled"] != true || body["reclaim_mode"] != nil || (tc.abortStatus != 400 && tc.abortStatus != 409) {
							t.Errorf("unexpected release fallback: %v", body)
						}
					}
					releasedOld = true
					current.State = "released"
					r.j.Add("scheduler.release:L1")
				case strings.HasSuffix(req.URL.Path, "/L2/bind-target"):
					if body["pod_uid"] != "pod-"+profiles.WorkloadFastH3 || body["container_id"] != "c" || body["boot_id"] != "b" {
						t.Errorf("wrong binding identity: %v", body)
					}
					bound = true
					r.j.Add("scheduler.bind:L2")
				case strings.HasSuffix(req.URL.Path, "/L2/release"):
					if !bound || r.rt.Replicas[profiles.WorkloadFastH3] != 1 || body["worker_settled"] != true {
						t.Errorf("final release before worker settled: %v", body)
					}
					releasedNew = true
					current.State = "released"
					r.j.Add("scheduler.release:L2")
				default:
					t.Errorf("unexpected scheduler call: %s", req.URL.Path)
					w.WriteHeader(500)
					return
				}
				json.NewEncoder(w).Encode(current)
			}))
			defer srv.Close()
			r.runner.Leases = &lease.HTTPClient{BaseURL: srv.URL, Holder: r.runner.AppID}
			r.runner.Engines = &firstStageGuard{Engines: r.eng, rig: r, bound: &bound}
			task := r.run(t, "videoh3.generate", map[string]any{"project_id": "prj", "prompt": "rain"})
			calls := r.j.Snapshot()
			if aborts == 0 || count(calls, "runtime.warm:") != 1 || count(calls, "runtime.reclaim:") != 1 || r.rt.Replicas[profiles.WorkloadFastH3] != 0 {
				t.Fatalf("invalid Pod lifecycle: aborts=%d calls=%v", aborts, calls)
			}
			if tc.abortStatus == 500 || tc.acquireFails {
				wantCode := "LEASE_RELEASE_FAILED"
				if tc.acquireFails {
					wantCode = "GPU_UNAVAILABLE"
				}
				if task.Status != "failed" || task.ErrorCode != wantCode || bound || releasedNew || count(calls, "engine.submit:") != 0 {
					t.Fatalf("unsafe failure cleanup: %+v calls=%v", task, calls)
				}
				if tc.abortStatus == 500 && (acquires != 1 || fallbacks != 0) {
					t.Fatal("release failure must stop reacquisition without fallback")
				}
				return
			}
			if task.Status != "succeeded" || task.OutputArtifact != "art-generation" || acquires != 2 || !releasedOld || !releasedNew {
				t.Fatalf("incomplete pipeline: %+v calls=%v", task, calls)
			}
			if (tc.abortStatus == 400 || tc.abortStatus == 409) && fallbacks != 1 {
				t.Fatalf("fallback count=%d", fallbacks)
			}
			if indexOf(task.Trace, "release:L1") < 0 || indexOf(task.Trace, "release:L2") < 0 || indexOf(calls, "runtime.reclaim:") < indexOf(calls, "engine.submit:") {
				t.Fatalf("missing release trace or premature reclaim: trace=%v calls=%v", task.Trace, calls)
			}
		})
	}
}

type versionedLeases struct {
	*testfakes.Leases
	t     *testing.T
	beats int
}

func (f *versionedLeases) check(l lease.Lease) {
	f.t.Helper()
	cur := f.Held[l.LeaseID]
	if l.Version != cur.Version || l.ExpiresAt != cur.ExpiresAt {
		f.t.Fatalf("stale lease: got %+v, current %+v", l, cur)
	}
}
func (f *versionedLeases) Heartbeat(ctx context.Context, l lease.Lease) (lease.Lease, error) {
	f.check(l)
	f.beats++
	l.Version++
	l.ExpiresAt = fmt.Sprintf("expiry-%d", l.Version)
	f.Held[l.LeaseID] = l
	return l, nil
}
func (f *versionedLeases) StageHandoff(ctx context.Context, l lease.Lease, r lease.TransitionRequest) (lease.Lease, error) {
	f.check(l)
	out, err := f.Leases.StageHandoff(ctx, l, r)
	f.Held[l.LeaseID] = out
	return out, err
}
func (f *versionedLeases) Downgrade(ctx context.Context, l lease.Lease, r lease.TransitionRequest) (lease.Lease, error) {
	f.check(l)
	out, err := f.Leases.Downgrade(ctx, l, r)
	f.Held[l.LeaseID] = out
	return out, err
}
func (f *versionedLeases) Release(ctx context.Context, l lease.Lease, r lease.ReleaseRequest) (lease.Lease, error) {
	f.check(l)
	return f.Leases.Release(ctx, l, r)
}

type delayedEngines struct {
	*testfakes.Engines
	leases        *versionedLeases
	health, polls map[string]int
}

func (f *delayedEngines) Health(ctx context.Context, w engine.Workload) (engine.Identity, error) {
	f.health[w.Name]++
	if f.health[w.Name] <= 3 {
		return engine.Identity{}, nil
	}
	return f.Engines.Health(ctx, w)
}
func (f *delayedEngines) Poll(ctx context.Context, w engine.Workload, id, projectID string) (engine.StageResult, error) {
	f.polls[id]++
	if f.polls[id] <= 3 {
		return engine.StageResult{Status: "running"}, nil
	}
	return f.Engines.Poll(ctx, w, id, projectID)
}
func (f *delayedEngines) Submit(ctx context.Context, w engine.Workload, id string, p map[string]any, h map[string]string) error {
	l := f.leases.Held[h["X-VF-GPU-Lease-ID"]]
	if h["X-VF-GPU-Expires-At"] != l.ExpiresAt {
		f.leases.t.Fatalf("stale expiry header: %v vs %+v", h, l)
	}
	return f.Engines.Submit(ctx, w, id, p, h)
}
func TestPipelinePreservesHeartbeatVersionAndExpiry(t *testing.T) {
	r := clusterRig(nil)
	ls := &versionedLeases{Leases: r.leases, t: t}
	r.runner.Leases = ls
	r.runner.Engines = &delayedEngines{Engines: r.eng, leases: ls, health: map[string]int{}, polls: map[string]int{}}
	task := r.run(t, "videoh3.generate", map[string]any{"project_id": "prj", "prompt": "rain", "postprocess": map[string]any{"regenerate_2k": true, "rife": true}})
	if task.Status != "succeeded" {
		t.Fatalf("pipeline failed: %+v", task)
	}
	if ls.beats != 18 {
		t.Fatalf("got %d heartbeats, want 18 (warm and run for three stages)", ls.beats)
	}
	calls := r.j.Snapshot()
	if count(calls, "lease.handoff:") != 1 || count(calls, "lease.downgrade:") != 1 || count(calls, "lease.release:") != 1 || len(ls.Held) != 0 {
		t.Fatalf("incomplete lifecycle: %v", calls)
	}
}

type proofJournal struct{ *testfakes.Engines }

type unavailableProof struct{ *testfakes.Engines }

func (f *unavailableProof) ReclaimProof(context.Context, engine.Workload, lease.Lease) (map[string]any, int64, error) {
	f.J.Add("proof:unavailable")
	return nil, 0, fmt.Errorf("engine unavailable")
}

func TestDepthReleaseLiveProofAndFallback(t *testing.T) {
	for _, scenario := range []string{"live", "proof-unavailable", "online-failed", "already-released", "already-expired", "warm-failed", "warm-failed-400", "warm-failed-409"} {
		t.Run(scenario, func(t *testing.T) {
			r := clusterRig(nil)
			r.runner.Engines = &proofJournal{r.eng}
			if scenario == "proof-unavailable" {
				r.runner.Engines = &unavailableProof{r.eng}
			}
			warmFailed := strings.HasPrefix(scenario, "warm-failed")
			if warmFailed {
				r.rt.Desired = "stopped"
			}
			var current lease.Lease
			online, exited, aborts, legacy, gets := 0, 0, 0, 0, 0
			keys := map[string]string{}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				if req.Method == http.MethodGet {
					gets++
					r.j.Add("scheduler.get")
					json.NewEncoder(w).Encode(current)
					return
				}
				var b map[string]any
				if err := json.NewDecoder(req.Body).Decode(&b); err != nil {
					t.Error(err)
					w.WriteHeader(400)
					return
				}
				switch {
				case strings.HasSuffix(req.URL.Path, "/acquire"):
					current = lease.Lease{LeaseID: "L1", State: "leased", GPUUUID: "GPU-0", Version: 1, FencingToken: 7}
				case strings.HasSuffix(req.URL.Path, "/bind-target"):
					// Deliberately omit identity from the receipt: release must use the engine identity.
					current.Version++
				case strings.HasSuffix(req.URL.Path, "/release"):
					mode, _ := b["reclaim_mode"].(string)
					key := b["idempotency_key"].(string)
					if old, ok := keys[key]; ok && old != mode {
						t.Errorf("mode key collision: %v", b)
					}
					keys[key] = mode
					r.j.Add("scheduler.release:" + mode)
					if !warmFailed && (b["pod_uid"] != "pod-"+profiles.WorkloadDepth || b["container_id"] != "c" || b["boot_id"] != "b") {
						t.Errorf("missing target identity: %v", b)
					}
					switch mode {
					case "abort_unstarted":
						aborts++
						if !warmFailed || b["worker_settled"] != false || b["pod_uid"] != nil || count(r.j.Snapshot(), "runtime.reclaim:") != 0 {
							t.Errorf("invalid abort: %v", b)
						}
						if strings.HasSuffix(scenario, "400") || strings.HasSuffix(scenario, "409") {
							status := 400
							if strings.HasSuffix(scenario, "409") {
								status = 409
							}
							w.WriteHeader(status)
							fmt.Fprint(w, `{"code":"UNSUPPORTED_ABORT"}`)
							return
						}
					case "":
						legacy++
						if !warmFailed || b["worker_settled"] != true {
							t.Errorf("invalid legacy fallback: %v", b)
						}
					case "warm_idle_settled":
						online++
						if r.rt.Replicas[profiles.WorkloadDepth] != 1 || b["supervisor_pid"] != float64(123) || b["supervisor_starttime_ticks"] != float64(456) || b["gpu_epoch"] != float64(3) || b["worker_settled"] != true {
							t.Errorf("invalid live release: %v", b)
						}
						if scenario != "live" {
							current.Version++
							current.State = "quarantined"
							if strings.HasPrefix(scenario, "already-") {
								current.State = strings.TrimPrefix(scenario, "already-")
							}
							w.WriteHeader(503)
							fmt.Fprint(w, `{"code":"RECLAIM_FAILED_QUARANTINED"}`)
							return
						}
					case "container_exited":
						exited++
						if r.rt.Replicas[profiles.WorkloadDepth] != 0 || b["worker_settled"] != true || b["reclaim_proof"] != nil || b["gpu_epoch"] != nil || b["expected_version"] != float64(current.Version) {
							t.Errorf("invalid exited fallback: %v", b)
						}
					default:
						t.Errorf("unexpected mode: %s", mode)
					}
					current.State = "released"
				default:
					t.Errorf("unexpected call: %s", req.URL.Path)
				}
				json.NewEncoder(w).Encode(current)
			}))
			defer srv.Close()
			r.runner.Leases = &lease.HTTPClient{BaseURL: srv.URL, Holder: r.runner.AppID}
			task := r.run(t, "videoh3.depth", map[string]any{"project_id": "prj", "source_artifact_id": "art_src"})
			calls := r.j.Snapshot()
			if warmFailed {
				if task.Status != "failed" || task.ErrorCode != "APP_STOPPED" || aborts == 0 || online != 0 || exited != 0 {
					t.Fatalf("bad warm cleanup: %+v %v", task, calls)
				}
				if scenario != "warm-failed" && legacy != 1 {
					t.Fatalf("missing legacy fallback: %v", calls)
				}
			} else if task.Status != "succeeded" {
				t.Fatalf("release failed: %+v %v", task, calls)
			}
			if count(calls, "runtime.reclaim:") != 1 || r.rt.Replicas[profiles.WorkloadDepth] != 0 {
				t.Fatalf("not scaled to zero: %v", calls)
			}
			if scenario == "live" || scenario == "online-failed" || strings.HasPrefix(scenario, "already-") {
				if online != 1 || indexOf(calls, "proof:") > indexOf(calls, "scheduler.release:warm_idle_settled") || indexOf(calls, "scheduler.release:warm_idle_settled") > indexOf(calls, "runtime.reclaim:") {
					t.Fatalf("bad online order: %v", calls)
				}
			}
			if scenario == "proof-unavailable" || scenario == "online-failed" {
				if exited != 1 || indexOf(calls, "runtime.reclaim:") > indexOf(calls, "scheduler.release:container_exited") {
					t.Fatalf("bad fallback order: %v", calls)
				}
			} else if exited != 0 {
				t.Fatalf("unnecessary exited release: %v", calls)
			}
			if scenario == "online-failed" || strings.HasPrefix(scenario, "already-") {
				if gets != 1 || indexOf(calls, "scheduler.get") < indexOf(calls, "runtime.reclaim:") {
					t.Fatalf("missing refresh after reclaim: %v", calls)
				}
			}
		})
	}
}

func (f *proofJournal) ReclaimProof(ctx context.Context, w engine.Workload, l lease.Lease) (map[string]any, int64, error) {
	f.J.Add("proof:" + w.Name)
	proof, epoch, err := f.Engines.ReclaimProof(ctx, w, l)
	proof["supervisor_pid"] = int64(123)
	proof["supervisor_starttime_ticks"] = uint64(456)
	return proof, epoch, err
}

func TestMultiStageAtomicRebinding(t *testing.T) {
	for _, cross := range []bool{false, true} {
		t.Run(fmt.Sprintf("cross=%v", cross), func(t *testing.T) {
			gpus := map[string]string{}
			if cross {
				gpus[profiles.WorkloadRegen2K] = "GPU-1"
				gpus[profiles.WorkloadRIFE] = "GPU-1"
			}
			r := clusterRig(gpus)
			r.runner.Engines = &proofJournal{r.eng}
			var current lease.Lease
			acquires, binds, transitions := 0, 0, 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				if req.Method == http.MethodGet {
					json.NewEncoder(w).Encode(current)
					return
				}
				var b map[string]any
				if err := json.NewDecoder(req.Body).Decode(&b); err != nil {
					t.Error(err)
					w.WriteHeader(400)
					return
				}
				switch {
				case strings.HasSuffix(req.URL.Path, "/acquire"):
					acquires++
					gpu := "GPU-0"
					if acquires > 1 {
						gpu = "GPU-1"
						if !reflect.DeepEqual(b["candidate_gpu_uuids"], []any{gpu}) || current.State != "released" || r.rt.Replicas[profiles.WorkloadRegen2K] != 1 {
							t.Errorf("unsafe reacquire: %v current=%+v", b, current)
						}
					}
					current = lease.Lease{LeaseID: fmt.Sprintf("L%d", acquires), State: "leased", GPUUUIDs: []string{gpu}, StageID: b["stage_id"].(string), FencingToken: int64(acquires), Version: 1, PeakBudgetMiB: 30000}
					r.j.Add("scheduler.acquire:" + current.LeaseID)
				case strings.HasSuffix(req.URL.Path, "/bind-target"):
					binds++
					if current.PodUID != "" {
						t.Error("write-once binding repeated")
						w.WriteHeader(409)
						return
					}
					current.PodUID = b["pod_uid"].(string)
					current.ContainerID = b["container_id"].(string)
					current.BootID = b["boot_id"].(string)
					r.j.Add("scheduler.bind:" + current.PodUID)
				case b["new_stage_id"] != nil:
					transitions++
					prev := strings.TrimPrefix(current.PodUID, "pod-")
					nextPod, _ := b["next_pod_uid"].(string)
					next := strings.TrimPrefix(nextPod, "pod-")
					if b["pod_uid"] != current.PodUID || b["container_id"] != "c" || b["boot_id"] != "b" || b["next_container_id"] != "c" || b["next_boot_id"] != "b" || nextPod == "" || r.rt.Replicas[prev] != 1 || r.rt.Replicas[next] != 1 || b["gpu_epoch"] != float64(3) {
						t.Errorf("invalid atomic transition: %v replicas=%v current=%+v", b, r.rt.Replicas, current)
					}
					if next == profiles.WorkloadRIFE && (!strings.HasSuffix(req.URL.Path, "/downgrade") || b["downgrade_to_mib"] != float64(4096)) {
						t.Errorf("missing downgrade: %v", b)
					}
					current.PodUID = nextPod
					current.StageID = b["new_stage_id"].(string)
					r.j.Add("scheduler.transition:" + next)
				case strings.HasSuffix(req.URL.Path, "/release"):
					if r.rt.Replicas[strings.TrimPrefix(current.PodUID, "pod-")] != 1 || b["worker_settled"] != true || b["pod_uid"] != current.PodUID || b["supervisor_pid"] != float64(123) || b["supervisor_starttime_ticks"] != float64(456) {
						t.Errorf("invalid release: %v current=%+v", b, current)
					}
					current.State = "released"
					r.j.Add("scheduler.release:" + current.LeaseID)
				default:
					t.Errorf("unexpected call %s", req.URL.Path)
					w.WriteHeader(500)
					return
				}
				current.Version++
				json.NewEncoder(w).Encode(current)
			}))
			defer srv.Close()
			r.runner.Leases = &lease.HTTPClient{BaseURL: srv.URL, Holder: r.runner.AppID}
			task := r.run(t, "videoh3.generate", map[string]any{"project_id": "prj", "prompt": "rain", "postprocess": map[string]any{"regenerate_2k": true, "rife": true}})
			if task.Status != "succeeded" {
				t.Fatalf("failed: %+v", task)
			}
			calls := r.j.Snapshot()
			order := []string{"proof:" + profiles.WorkloadFastH3, "runtime.warm:" + profiles.WorkloadRegen2K}
			if cross {
				order = append(order, "scheduler.release:L1", "runtime.reclaim:"+profiles.WorkloadFastH3, "scheduler.acquire:L2", "scheduler.bind:pod-"+profiles.WorkloadRegen2K)
				if acquires != 2 || binds != 2 || transitions != 1 {
					t.Fatalf("wrong counts: %d %d %d", acquires, binds, transitions)
				}
			} else {
				order = append(order, "scheduler.transition:"+profiles.WorkloadRegen2K, "runtime.reclaim:"+profiles.WorkloadFastH3)
				if acquires != 1 || binds != 1 || transitions != 2 {
					t.Fatalf("wrong counts: %d %d %d", acquires, binds, transitions)
				}
			}
			order = append(order, "proof:"+profiles.WorkloadRegen2K, "runtime.warm:"+profiles.WorkloadRIFE, "scheduler.transition:"+profiles.WorkloadRIFE, "runtime.reclaim:"+profiles.WorkloadRegen2K)
			last := -1
			for _, o := range order {
				i := indexOf(calls[last+1:], o)
				if i < 0 {
					t.Fatalf("missing/out-of-order %s: %v", o, calls)
				}
				last += i + 1
			}
			if count(calls, "runtime.warm:") != 3 {
				t.Fatalf("ready Pod warmed twice: %v", calls)
			}
		})
	}
}

type bindingLeases struct {
	*testfakes.Leases
	t         *testing.T
	failStage string
	calls     int
}

func (f *bindingLeases) BindTarget(ctx context.Context, l lease.Lease, pod, container, boot string, gpus ...string) (lease.Lease, error) {
	f.calls++
	want := "GPU-1"
	if l.StageID == "generation" {
		want = "GPU-0"
	}
	if !reflect.DeepEqual(gpus, []string{want}) {
		f.t.Errorf("stage %s GPUs=%v want %s", l.StageID, gpus, want)
	}
	if l.StageID == f.failStage {
		return lease.Lease{}, &lease.Error{Status: 400, Code: "INVALID_REQUEST"}
	}
	l.StageID = ""
	l.PodUID = ""
	l.ContainerID = ""
	l.BootID = ""
	return l, nil
}
func TestCrossCardBindForwardingAndFailure(t *testing.T) {
	for _, failStage := range []string{"", "generation", "regenerate_2k"} {
		t.Run("fail="+failStage, func(t *testing.T) {
			r := clusterRig(map[string]string{profiles.WorkloadRegen2K: "GPU-1"})
			r.leases.GPUFor = func(stage string, candidates []string) string {
				if len(candidates) > 0 {
					return candidates[0]
				}
				return "GPU-wrong"
			}
			ls := &bindingLeases{Leases: r.leases, t: t, failStage: failStage}
			r.runner.Leases = ls
			task := r.run(t, "videoh3.generate", map[string]any{"project_id": "prj", "prompt": "rain", "postprocess": map[string]any{"regenerate_2k": true}})
			calls := r.j.Snapshot()
			wantSubmits, wantBinds := 2, 2
			if failStage != "" {
				wantSubmits = 1
				if failStage == "generation" {
					wantSubmits = 0
					wantBinds = 1
				}
				if task.Status != "failed" || task.ErrorCode != "INVALID_REQUEST" {
					t.Fatalf("task=%+v", task)
				}
			} else if task.Status != "succeeded" {
				t.Fatalf("task=%+v", task)
			}
			if ls.calls != wantBinds || count(calls, "engine.submit:") != wantSubmits || len(ls.Held) != 0 {
				t.Fatalf("binds=%d held=%v calls=%v", ls.calls, ls.Held, calls)
			}
			for _, replicas := range r.rt.Replicas {
				if replicas != 0 {
					t.Fatal("worker not reclaimed")
				}
			}
		})
	}
}

type backgroundLeases struct {
	*testfakes.Leases
	started chan struct{}
	stopped chan struct{}
}

func (f *backgroundLeases) Heartbeat(ctx context.Context, l lease.Lease) (lease.Lease, error) {
	close(f.started)
	<-ctx.Done()
	l.Version++
	close(f.stopped)
	return l, nil
}

type blockedPollEngine struct {
	*testfakes.Engines
	started <-chan struct{}
}

func (f *blockedPollEngine) Poll(ctx context.Context, w engine.Workload, id, projectID string) (engine.StageResult, error) {
	select {
	case <-f.started:
		return f.Engines.Poll(ctx, w, id, projectID)
	case <-time.After(35 * time.Second):
		return engine.StageResult{Status: "failed", ErrorCode: "HEARTBEAT_MISSING"}, nil
	}
}
func TestBackgroundHeartbeatDuringBlockedPollStopsBeforeRelease(t *testing.T) {
	r := clusterRig(nil)
	ls := &backgroundLeases{Leases: r.leases, started: make(chan struct{}), stopped: make(chan struct{})}
	r.runner.Leases = ls
	r.runner.Engines = &blockedPollEngine{Engines: r.eng, started: ls.started}
	r.runner.Sleep = nil
	task := r.run(t, "videoh3.generate", map[string]any{"project_id": "prj", "prompt": "rain"})
	if task.Status != "succeeded" {
		t.Fatalf("task=%+v", task)
	}
	select {
	case <-ls.stopped:
	default:
		t.Fatal("heartbeat still running after pipeline return")
	}
	if len(ls.Held) != 0 {
		t.Fatal("lease not released")
	}
}
