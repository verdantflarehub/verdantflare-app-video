// Package cluster executes operator tasks as GPU stage pipelines: engine slot
// first, then a :5056 lease under the operator's own holder app id, Runtime
// operator-engine warm, engine call, and stage transitions that keep the
// legacy Video MCP semantics:
//
//   - same card: P1 -> P2 stage handoff, P2 -> P3 lock downgrade (4096 MiB);
//   - cross card: release the current lease first, then acquire for the next stage;
//   - H3 route switch: FastH3 and the Singularity cold standby share one
//     exclusive group, the other member is reclaimed before warming;
//   - idle reaper: operator-owned scale-to-zero for non-resident workloads.
//
// No Kubernetes Lease objects and no direct Deployment scale calls exist here.
package cluster

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/lease"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/runtimeengine"
)

var manualStartSequence atomic.Uint64

// Stage is one GPU step of a task.
type Stage struct {
	Workload engine.Workload
	Payload  map[string]any
	// ChainSource feeds the previous stage artifact as source_artifact_id.
	ChainSource bool
	// DowngradeToMiB > 0 requests a same-card lock downgrade into this stage.
	DowngradeToMiB int64
}

// Planner turns a task into stages.
type Planner func(t operator.Task) ([]Stage, error)

// Runner implements operator.Executor and operator.WorkloadController.
type Runner struct {
	AppID     string
	Ledger    operator.TaskLedger
	Leases    lease.Client
	Runtime   runtimeengine.Client
	Engines   engine.Client
	Workloads []engine.Workload
	Plan      Planner
	IsStopped func(ctx context.Context) bool

	PollInterval  time.Duration
	ReadyTimeout  time.Duration
	QueueTimeout  time.Duration
	StageTimeout  time.Duration
	Now           func() time.Time
	Sleep         func(time.Duration)
	slot          sync.Mutex // single engine slot per operator app (concurrency 1)
	mu            sync.Mutex
	lastActive    map[string]time.Time
	inflight      map[string]int
	manual        map[string]lease.Lease
	started       time.Time
	ReaperJournal []string
}

func (r *Runner) init() {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lastActive == nil {
		r.lastActive = map[string]time.Time{}
		r.inflight = map[string]int{}
		r.manual = map[string]lease.Lease{}
		r.started = r.now()
	}
}

func (r *Runner) now() time.Time {
	if r.Now != nil {
		return r.Now()
	}
	return time.Now()
}

func (r *Runner) sleep(d time.Duration) {
	if r.Sleep != nil {
		r.Sleep(d)
		return
	}
	time.Sleep(d)
}

func (r *Runner) poll() time.Duration {
	if r.PollInterval > 0 {
		return r.PollInterval
	}
	return 2 * time.Second
}

func dur(d, def time.Duration) time.Duration {
	if d > 0 {
		return d
	}
	return def
}

func (r *Runner) workload(name string) (engine.Workload, bool) {
	for _, w := range r.Workloads {
		if w.Name == name {
			return w, true
		}
	}
	return engine.Workload{}, false
}

func (r *Runner) trace(id, entry string) {
	_, _ = r.Ledger.Update(id, func(t *operator.Task) { t.Trace = append(t.Trace, entry) })
}

type taskError struct{ code, msg string }

func (e *taskError) Error() string { return e.code + ": " + e.msg }

func fail(code, format string, a ...any) error { return &taskError{code, fmt.Sprintf(format, a...)} }

// Execute runs one task end to end.
func (r *Runner) Execute(ctx context.Context, taskID string) {
	r.init()
	r.slot.Lock() // engine slot first, lease second
	defer r.slot.Unlock()
	task, err := r.Ledger.Get("", taskID)
	if err != nil || task.Status != "queued" {
		return
	}
	if task.Tool == "h3motion.transfer" {
		claimed := false
		task, err = r.Ledger.Update(taskID, func(t *operator.Task) {
			if t.Status == "queued" && !t.CancelRequested && t.Stage == "" {
				claimed = true
				t.Stage = "starting"
				t.Version++
			}
		})
		if err != nil || !claimed {
			return
		}
	}
	if r.IsStopped != nil && r.IsStopped(ctx) {
		r.finish(taskID, fail("APP_STOPPED", "application is stopped"))
		return
	}
	stages, err := r.Plan(task)
	if err != nil {
		r.finish(taskID, fail("INVALID_ARGUMENT", "%v", err))
		return
	}
	r.finish(taskID, r.runStages(ctx, taskID, stages))
}

func (r *Runner) finish(taskID string, err error) {
	_, _ = r.Ledger.Update(taskID, func(t *operator.Task) {
		if t.Tool == "h3motion.transfer" {
			if t.Terminal() {
				return
			}
			t.Version++
			if t.CancelRequested && (err == nil || errors.Is(err, errMotionCancelled)) {
				t.Status, t.Stage = "cancelled", "cancelled"
				return
			}
		}
		if err == nil {
			t.Status, t.Stage = "succeeded", "completed"
			return
		}
		t.Status = "failed"
		var te *taskError
		if errors.As(err, &te) {
			t.ErrorCode, t.ErrorMessage = te.code, te.msg
		} else {
			t.ErrorCode, t.ErrorMessage = "ENGINE_ERROR", err.Error()
		}
	})
}

func (r *Runner) mark(workload string, delta int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.inflight[workload] += delta
	r.lastActive[workload] = r.now()
}

func (r *Runner) reclaimWorkload(ctx context.Context, taskID, workload string, activeLease *lease.Lease) error {
	if workload == "" {
		return nil
	}
	deadline := r.now().Add(dur(r.ReadyTimeout, 3*time.Minute))
	for {
		settled, err := r.Runtime.Reclaim(ctx, workload)
		if err != nil {
			return fail(firstCode(runtimeengine.CodeOf(err), "RUNTIME_RECLAIM_FAILED"), "%v", err)
		}
		if settled {
			r.trace(taskID, "reclaim:"+workload)
			return nil
		}
		if !r.now().Before(deadline) {
			return fail("WORKER_NOT_SETTLED", "%s did not settle after reclaim", workload)
		}
		if activeLease != nil && activeLease.LeaseID != "" {
			if hb, hbErr := r.Leases.Heartbeat(ctx, *activeLease); hbErr == nil && hb.LeaseID != "" {
				*activeLease = hb
			}
		}
		r.sleep(r.poll())
	}
}

func (r *Runner) runStages(ctx context.Context, taskID string, stages []Stage) error {
	var cur lease.Lease
	var prev engine.Workload
	var prevIdent engine.Identity
	var prevArtifact string
	held := false
	release := func(w engine.Workload, targetIdent engine.Identity, settled bool, cachedProof map[string]any, cachedEpoch int64) error {
		if !held {
			if w.Name != "" {
				_ = r.reclaimWorkload(ctx, taskID, w.Name, nil)
			}
			return nil
		}
		err := r.releaseStage(ctx, taskID, cur, w, targetIdent, settled, cachedProof, cachedEpoch)
		if err == nil {
			held = false
		}
		return err
	}
	for i, st := range stages {
		w := st.Workload
		r.mark(w.Name, 1)
		_, _ = r.Ledger.Update(taskID, func(t *operator.Task) { t.Stage = w.StageID })
		var ident engine.Identity
		reboundInTransition := false
		var err error
		if !held {
			if cur, err = r.acquire(ctx, taskID, w, nil); err != nil {
				r.mark(w.Name, -1)
				return err
			}
			held = true
			if ident, err = r.warm(ctx, taskID, w, &cur); err != nil {
				r.mark(w.Name, -1)
				if releaseErr := release(w, ident, false, nil, 0); releaseErr != nil {
					return releaseErr
				}
				return err
			}
			if crossCard(cur, ident) {
				// The new Pod has not been bound to this lease. Keep it warm
				// while replacing the scheduler's reservation on the wrong card.
				_, err = r.Leases.Release(ctx, cur, lease.ReleaseRequest{ReclaimMode: "abort_unstarted"})
				var schedulerErr *lease.Error
				if errors.As(err, &schedulerErr) && (schedulerErr.Status == 400 || schedulerErr.Status == 409) {
					_, err = r.Leases.Release(ctx, cur, lease.ReleaseRequest{WorkerSettled: true})
				}
				if err != nil {
					r.mark(w.Name, -1)
					_ = r.reclaimWorkload(ctx, taskID, w.Name, &cur)
					return fail("LEASE_RELEASE_FAILED", "%v", err)
				}
				r.trace(taskID, "release:"+cur.LeaseID)
				held = false
				if cur, err = r.acquire(ctx, taskID, w, ident.VisibleGPUUUIDs); err != nil {
					r.mark(w.Name, -1)
					_ = r.reclaimWorkload(ctx, taskID, w.Name, nil)
					return err
				}
				held = true
			}
		} else {
			prevProof, prevEpoch, prevProofErr := r.Engines.ReclaimProof(ctx, prev, cur)
			// Keep the bound Pod alive until the next Pod is ready and rebound.
			if ident, err = r.warm(ctx, taskID, w, &cur); err != nil {
				r.mark(w.Name, -1)
				_ = r.reclaimWorkload(ctx, taskID, w.Name, &cur)
				_ = release(prev, prevIdent, false, prevProof, prevEpoch)
				return err
			}
			if crossCard(cur, ident) {
				// Cross card: settle the old Pod and release before reacquiring.
				if err := release(prev, prevIdent, false, prevProof, prevEpoch); err != nil {
					r.mark(w.Name, -1)
					_ = r.reclaimWorkload(ctx, taskID, w.Name, nil)
					return err
				}
				if cur, err = r.acquire(ctx, taskID, w, ident.VisibleGPUUUIDs); err != nil {
					r.mark(w.Name, -1)
					_ = r.reclaimWorkload(ctx, taskID, w.Name, nil)
					return err
				}
				held = true
				if ready, healthErr := r.Engines.Health(ctx, w); healthErr == nil && ready.Ready && ready.PodUID != "" {
					ident = ready
				} else if ident, err = r.warm(ctx, taskID, w, &cur); err != nil {
					r.mark(w.Name, -1)
					_ = release(w, ident, false, nil, 0)
					return err
				}
			} else if cur, err = r.transitionWithProof(ctx, taskID, prev, st, cur, prevIdent, ident, prevProof, prevEpoch, prevProofErr); err != nil {
				r.mark(w.Name, -1)
				_ = r.reclaimWorkload(ctx, taskID, w.Name, &cur)
				_ = release(prev, prevIdent, false, prevProof, prevEpoch)
				return err
			} else {
				reboundInTransition = true
				if prev.Name != "" && prev.Name != w.Name {
					if err := r.reclaimWorkload(ctx, taskID, prev.Name, &cur); err != nil {
						r.mark(w.Name, -1)
						_ = release(w, ident, false, nil, 0)
						return err
					}
				}
			}
		}
		if cur.StageID == "" || cur.StageID != w.StageID {
			cur.StageID = w.StageID
		}
		if !reboundInTransition && ident.PodUID != "" {
			var bound lease.Lease
			var bErr error
			switch binder := r.Leases.(type) {
			case interface {
				BindTarget(context.Context, lease.Lease, string, string, string, ...string) (lease.Lease, error)
			}:
				bound, bErr = binder.BindTarget(ctx, cur, ident.PodUID, ident.ContainerID, ident.BootID, ident.VisibleGPUUUIDs...)
			case interface {
				BindTarget(context.Context, lease.Lease, string, string, string) (lease.Lease, error)
			}:
				bound, bErr = binder.BindTarget(ctx, cur, ident.PodUID, ident.ContainerID, ident.BootID)
			}
			if bErr != nil {
				r.mark(w.Name, -1)
				_ = release(w, ident, false, nil, 0)
				return fail(firstCode(lease.CodeOf(bErr), "LEASE_BIND_FAILED"), "bind target: %v", bErr)
			}
			if bound.LeaseID != "" {
				cur = bound
				cur.StageID = firstCode(cur.StageID, w.StageID)
				cur.PodUID = firstCode(cur.PodUID, ident.PodUID)
				cur.ContainerID = firstCode(cur.ContainerID, ident.ContainerID)
				cur.BootID = firstCode(cur.BootID, ident.BootID)
			}
		}
		payload := map[string]any{}
		for k, v := range st.Payload {
			payload[k] = v
		}
		if st.ChainSource && prevArtifact != "" {
			payload["source_artifact_id"] = prevArtifact
		}
		stageTask := fmt.Sprintf("%s-s%d", taskID, i+1)
		_, err = r.Ledger.Update(taskID, func(t *operator.Task) {
			t.Status = "running"
			t.Stage = w.StageID
			t.LeaseID = cur.LeaseID
		})
		if err != nil {
			r.mark(w.Name, -1)
			if releaseErr := release(w, ident, false, nil, 0); releaseErr != nil {
				return releaseErr
			}
			return err
		}
		res, err := r.runEngine(ctx, taskID, w, stageTask, payload, &cur, ident)
		r.mark(w.Name, -1)
		if err != nil {
			if releaseErr := release(w, ident, res.WorkerSettled, nil, 0); releaseErr != nil {
				return releaseErr
			}
			return err
		}
		prevArtifact = res.ArtifactID
		if w.StageID == "motion_transfer" {
			// Commit both roles and success while the lease is still held.
			// An ambiguous database commit is retried against the same row.
			for {
				err = r.commitMotionResult(taskID, res)
				if err == nil || errors.Is(err, errMotionCancelled) {
					break
				}
				var permanent *taskError
				if errors.As(err, &permanent) || ctx.Err() != nil {
					break
				}
				if hb, beatErr := r.Leases.Heartbeat(ctx, cur); beatErr == nil && hb.LeaseID != "" {
					cur = hb
				}
				r.sleep(r.poll())
			}
			if releaseErr := release(w, ident, res.WorkerSettled, nil, 0); releaseErr != nil {
				r.trace(taskID, "release-failed:"+cur.LeaseID)
				return releaseErr
			}
			return err
		}
		_, _ = r.Ledger.Update(taskID, func(t *operator.Task) {
			if t.StageOutputs == nil {
				t.StageOutputs = map[string]any{}
			}
			t.StageOutputs[w.StageID] = res.ArtifactID
			t.OutputArtifact = res.ArtifactID
		})
		prev = w
		prevIdent = ident
	}
	return release(prev, prevIdent, true, nil, 0)
}

func (r *Runner) commitMotionResult(taskID string, res engine.StageResult) error {
	comparison, _ := res.Output["comparison_artifact_id"].(string)
	outputHash, _ := res.Output["output_sha256"].(string)
	comparisonHash, _ := res.Output["comparison_sha256"].(string)
	if res.ArtifactID == "" || comparison == "" || comparison == res.ArtifactID || outputHash == "" || comparisonHash == "" {
		return fail("ENGINE_FAILED", "incomplete motion artifact receipt")
	}
	task, err := r.Ledger.Update(taskID, func(t *operator.Task) {
		if t.Terminal() || t.CancelRequested {
			return
		}
		t.StageOutputs = map[string]any{"motion_transfer": res.ArtifactID, "comparison_artifact_id": comparison,
			"output_sha256": outputHash, "comparison_sha256": comparisonHash}
		t.OutputArtifact = res.ArtifactID
		t.Status, t.Stage = "succeeded", "completed"
		t.Version++
	})
	if err != nil {
		return err
	}
	if task.CancelRequested {
		return errMotionCancelled
	}
	if task.Status != "succeeded" || task.OutputArtifact != res.ArtifactID || task.StageOutputs["comparison_artifact_id"] != comparison || task.StageOutputs["output_sha256"] != outputHash || task.StageOutputs["comparison_sha256"] != comparisonHash {
		return fail("ENGINE_FAILED", "persisted motion receipt conflicts with worker result")
	}
	return nil
}

func (r *Runner) releaseStage(ctx context.Context, taskID string, cur lease.Lease, w engine.Workload, targetIdent engine.Identity, settled bool, cachedProof map[string]any, cachedEpoch int64) error {
	finish := func() {
		_, _ = r.Ledger.Update(taskID, func(t *operator.Task) {
			t.Trace = append(t.Trace, "release:"+cur.LeaseID)
			if w.StageID == "motion_transfer" && t.LeaseID == cur.LeaseID && t.Terminal() {
				t.LeaseID = ""
			}
		})
	}
	podUID := firstCode(targetIdent.PodUID, cur.PodUID)
	cid := firstCode(targetIdent.ContainerID, cur.ContainerID)
	bootID := firstCode(targetIdent.BootID, cur.BootID)
	if podUID == "" {
		// A failed warm may already have created a pod before target binding.
		// Keep the motion reservation until Runtime confirms scale-to-zero.
		if w.StageID == "motion_transfer" {
			if err := r.reclaimWorkload(ctx, taskID, w.Name, &cur); err != nil {
				return err
			}
		}
		_, err := r.Leases.Release(ctx, cur, lease.ReleaseRequest{ReclaimMode: "abort_unstarted"})
		var schedulerErr *lease.Error
		if errors.As(err, &schedulerErr) && (schedulerErr.Status == 400 || schedulerErr.Status == 409) {
			_, err = r.Leases.Release(ctx, cur, lease.ReleaseRequest{WorkerSettled: true})
		}
		if w.Name != "" && w.StageID != "motion_transfer" {
			_ = r.reclaimWorkload(ctx, taskID, w.Name, nil)
		}
		if err != nil {
			return fail("LEASE_RELEASE_FAILED", "%v", err)
		}
		finish()
		return nil
	}
	proof, epoch := cachedProof, cachedEpoch
	if proof == nil && w.Name != "" {
		proof, epoch, _ = r.Engines.ReclaimProof(ctx, w, cur)
	}
	var releaseErr error
	if proof != nil {
		// Live reclaim modes verify the supervisor in a running container.
		_, releaseErr = r.Leases.Release(ctx, cur, lease.ReleaseRequest{PodUID: podUID, ContainerID: cid, BootID: bootID, WorkerSettled: true, ReclaimMode: w.ReclaimMode, ReclaimProof: proof, GPUEpoch: epoch})
		if releaseErr == nil {
			finish()
			if w.Name != "" {
				_ = r.reclaimWorkload(ctx, taskID, w.Name, nil)
			}
			return nil
		}
	}
	// Without live proof, retire the container and use tombstone verification.
	if w.Name != "" {
		if err := r.reclaimWorkload(ctx, taskID, w.Name, &cur); err == nil {
			settled = true
		} else if w.StageID == "motion_transfer" {
			return err
		}
	}
	if releaseErr != nil {
		fresh, err := r.Leases.Get(ctx, cur.LeaseID)
		if err != nil {
			return fail("LEASE_RELEASE_FAILED", "%v; refresh: %v", releaseErr, err)
		}
		if fresh.LeaseID != cur.LeaseID || fresh.FencingToken != cur.FencingToken {
			return fail("LEASE_RELEASE_FAILED", "lease ownership changed during release")
		}
		cur = fresh
		if cur.State == "released" || cur.State == "expired" {
			finish()
			return nil
		}
	}
	if _, err := r.Leases.Release(ctx, cur, lease.ReleaseRequest{PodUID: podUID, ContainerID: cid, BootID: bootID, WorkerSettled: settled, ReclaimMode: "container_exited"}); err != nil {
		return fail("LEASE_RELEASE_FAILED", "%v", err)
	}
	finish()
	return nil
}

func crossCard(l lease.Lease, ident engine.Identity) bool {
	gpu := l.PrimaryGPU()
	if gpu == "" || len(ident.VisibleGPUUUIDs) == 0 {
		return false
	}
	for _, v := range ident.VisibleGPUUUIDs {
		if v == gpu {
			return false
		}
	}
	return true
}

func (r *Runner) transitionWithProof(ctx context.Context, taskID string, prev engine.Workload, st Stage, cur lease.Lease, prevIdent, ident engine.Identity, proof map[string]any, epoch int64, proofErr error) (lease.Lease, error) {
	if proof == nil {
		proof, epoch, proofErr = r.Engines.ReclaimProof(ctx, prev, cur)
	}
	if proofErr != nil || proof == nil {
		return cur, fail("RECLAIM_PROOF_UNAVAILABLE", "stage transition blocked: %v", proofErr)
	}
	req := lease.TransitionRequest{PodUID: prevIdent.PodUID, ContainerID: prevIdent.ContainerID, BootID: prevIdent.BootID, NextPodUID: ident.PodUID, NextContainerID: ident.ContainerID, NextBootID: ident.BootID, NewStageID: st.Workload.StageID, ReclaimMode: prev.ReclaimMode, ReclaimProof: proof, GPUEpoch: epoch}
	if st.DowngradeToMiB > 0 && (cur.Budget() == 0 || cur.Budget() > st.DowngradeToMiB) {
		req.DowngradeToMiB = st.DowngradeToMiB
		next, err := r.Leases.Downgrade(ctx, cur, req)
		if err != nil {
			return cur, fail("GPU_STAGE_TRANSITION_FAILED", "%v", err)
		}
		if next.DowngradeSkipped {
			r.trace(taskID, fmt.Sprintf("handoff-fallback:%s", st.Workload.StageID))
		} else {
			r.trace(taskID, fmt.Sprintf("downgrade:%s:%d", st.Workload.StageID, st.DowngradeToMiB))
		}
		return next, nil
	}
	next, err := r.Leases.StageHandoff(ctx, cur, req)
	if err != nil {
		return cur, fail("GPU_STAGE_TRANSITION_FAILED", "%v", err)
	}
	r.trace(taskID, "handoff:"+st.Workload.StageID)
	return next, nil
}

func (r *Runner) acquire(ctx context.Context, taskID string, w engine.Workload, candidates []string) (lease.Lease, error) {
	if err := r.checkMotionCancellation(taskID, w); err != nil {
		return lease.Lease{}, err
	}
	if r.IsStopped != nil && r.IsStopped(ctx) {
		return lease.Lease{}, fail("APP_STOPPED", "application is stopped")
	}
	l, err := r.Leases.Acquire(ctx, lease.AcquireRequest{
		TaskID: taskID, AttemptID: "att-1", StageID: w.StageID, ConsumerKind: w.ConsumerKind, CandidateGPUs: candidates,
	})
	if err != nil {
		return l, fail(firstCode(lease.CodeOf(err), "GPU_SCHEDULER_UNAVAILABLE"), "%v", err)
	}
	deadline := r.now().Add(dur(r.QueueTimeout, 20*time.Minute))
	if w.StageID == "motion_transfer" {
		if _, err := r.Ledger.Update(taskID, func(t *operator.Task) { t.LeaseID = l.LeaseID }); err != nil {
			_, releaseErr := r.Leases.Release(ctx, l, lease.ReleaseRequest{ReclaimMode: "abort_unstarted"})
			return l, errors.Join(err, releaseErr)
		}
	}
	for !l.Granted() {
		if l.Terminal() {
			return l, fail("GPU_LEASE_LOST", "lease %s ended in %s", l.LeaseID, l.State)
		}
		if err := r.checkMotionCancellation(taskID, w); err != nil {
			if _, releaseErr := r.Leases.Release(ctx, l, lease.ReleaseRequest{ReclaimMode: "abort_unstarted"}); releaseErr != nil {
				return l, fail("LEASE_RELEASE_FAILED", "%v", releaseErr)
			}
			return l, err
		}
		_, _ = r.Ledger.Update(taskID, func(t *operator.Task) { t.Status = "queued"; t.Stage = "waiting_gpu" })
		if !r.now().Before(deadline) {
			_, _ = r.Leases.Release(ctx, l, lease.ReleaseRequest{WorkerSettled: true})
			return l, fail("GPU_QUEUE_TIMEOUT", "waiting for GPU lease timed out")
		}
		r.sleep(r.poll())
		if l, err = r.Leases.Get(ctx, l.LeaseID); err != nil {
			return l, fail("GPU_SCHEDULER_UNAVAILABLE", "%v", err)
		}
	}
	r.trace(taskID, fmt.Sprintf("acquire:%s:%s", w.StageID, l.LeaseID))
	return l, nil
}

// warm switches routes inside an exclusive group, then warms via Runtime and
// waits until the engine reports ready with a concrete identity.
func (r *Runner) warm(ctx context.Context, taskID string, w engine.Workload, l *lease.Lease) (engine.Identity, error) {
	if err := r.checkMotionCancellation(taskID, w); err != nil {
		return engine.Identity{}, err
	}
	if err := r.switchRoute(ctx, taskID, w); err != nil {
		return engine.Identity{}, err
	}
	skip := false
	if w.Resident {
		if st, err := r.Runtime.Status(ctx, w.Name); err == nil && st.ReadyReplicas >= 1 {
			skip = true
		}
	}
	if !skip {
		if err := r.Runtime.Warm(ctx, w.Name, *l, r.AppID, taskID); err != nil {
			return engine.Identity{}, fail(firstCode(runtimeengine.CodeOf(err), "RUNTIME_WARM_FAILED"), "%v", err)
		}
		r.trace(taskID, "warm:"+w.Name)
		_, _ = r.Ledger.Update(taskID, func(t *operator.Task) { t.Status = "warming" })
	}
	deadline := r.now().Add(dur(r.ReadyTimeout, 15*time.Minute))
	for {
		if err := r.checkMotionCancellation(taskID, w); err != nil {
			return engine.Identity{}, err
		}
		ident, err := r.Engines.Health(ctx, w)
		if err == nil && w.StageID == "motion_transfer" {
			switch ident.ModelError {
			case "MODEL_WEIGHTS_MISSING", "MODEL_DIGEST_MISMATCH", "RECIPE_NOT_READY":
				return engine.Identity{}, fail(ident.ModelError, "worker rejected the mounted model recipe")
			}
		}
		if err == nil && ident.Ready && ident.PodUID != "" {
			return ident, nil
		}
		if !r.now().Before(deadline) {
			return engine.Identity{}, fail("RUNTIME_NOT_READY", "%s did not become ready", w.Name)
		}
		if l.LeaseID != "" {
			if hb, err := r.Leases.Heartbeat(ctx, *l); err == nil && hb.LeaseID != "" {
				*l = hb
			}
		}
		r.sleep(r.poll())
	}
}

func (r *Runner) switchRoute(ctx context.Context, taskID string, w engine.Workload) error {
	if w.ExclusiveGroup == "" {
		return nil
	}
	for _, other := range r.Workloads {
		if other.Name == w.Name || other.ExclusiveGroup != w.ExclusiveGroup {
			continue
		}
		st, err := r.Runtime.Status(ctx, other.Name)
		if err != nil || st.Replicas == 0 {
			continue
		}
		if err := r.reclaimWorkload(ctx, taskID, other.Name, nil); err != nil {
			return fail("ROUTE_SWITCH_BLOCKED", "%s still holds the H3 slot", other.Name)
		}
		r.trace(taskID, "route-switch:reclaim:"+other.Name)
	}
	return nil
}

var errMotionCancelled = errors.New("motion task cancelled")

func (r *Runner) checkMotionCancellation(taskID string, w engine.Workload) error {
	if w.StageID != "motion_transfer" {
		return nil
	}
	t, err := r.Ledger.Get("", taskID)
	if err == nil && t.CancelRequested {
		return errMotionCancelled
	}
	return err
}

func (r *Runner) runEngine(ctx context.Context, taskID string, w engine.Workload, stageTask string, payload map[string]any, l *lease.Lease, ident engine.Identity) (engine.StageResult, error) {
	if w.StageID == "motion_transfer" {
		task, err := r.Ledger.Get("", taskID)
		if err != nil {
			return engine.StageResult{WorkerSettled: true}, err
		}
		if task.CancelRequested {
			return engine.StageResult{WorkerSettled: true}, errMotionCancelled
		}
	}
	if err := r.Engines.Submit(ctx, w, stageTask, payload, l.GrantHeadersWithIdentity(r.AppID, taskID, ident.PodUID, ident.ContainerID, ident.BootID)); err != nil {
		return engine.StageResult{WorkerSettled: true}, fail("RUNTIME_REJECTED", "%v", err)
	}
	r.trace(taskID, "submit:"+w.Name)
	return r.pollEngine(ctx, taskID, w, stageTask, l)
}

func (r *Runner) pollEngine(ctx context.Context, taskID string, w engine.Workload, stageTask string, l *lease.Lease) (engine.StageResult, error) {
	// Poll may synchronously download a large artifact. Serialize renewals and
	// join the background worker before the caller transitions or releases l.
	var leaseMu sync.Mutex
	heartbeat := func(beatCtx context.Context) {
		leaseMu.Lock()
		defer leaseMu.Unlock()
		if hb, err := r.Leases.Heartbeat(beatCtx, *l); err == nil && hb.LeaseID != "" {
			*l = hb
		}
	}
	if r.Sleep == nil {
		beatCtx, cancel := context.WithCancel(ctx)
		done := make(chan struct{})
		go func() {
			defer close(done)
			ticker := time.NewTicker(25 * time.Second)
			defer ticker.Stop()
			for {
				select {
				case <-beatCtx.Done():
					return
				case <-ticker.C:
					heartbeat(beatCtx)
				}
			}
		}()
		defer func() { cancel(); <-done }()
	}
	task, err := r.Ledger.Get("", taskID)
	if err != nil {
		return engine.StageResult{}, err
	}
	deadline := r.now().Add(dur(r.StageTimeout, 2*time.Hour))
	for {
		if err := ctx.Err(); err != nil {
			return engine.StageResult{}, err
		}
		if w.StageID == "motion_transfer" {
			task, err := r.Ledger.Get("", taskID)
			if err == nil && task.CancelRequested {
				if canceller, ok := r.Engines.(interface {
					Cancel(context.Context, engine.Workload, string) error
				}); ok {
					// Idempotent. Retry an unknown outcome while retaining the lease.
					_ = canceller.Cancel(ctx, w, stageTask)
				}
			}
		}
		res, err := r.Engines.Poll(ctx, w, stageTask, task.ProjectID)
		if w.StageID == "motion_transfer" && err == nil && (res.Status == "cancelled" || res.Status == "canceled") {
			if res.WorkerSettled {
				return res, errMotionCancelled
			}
			res.Status = "cancelling"
		}
		if err == nil && res.Terminal() {
			if res.Status != "succeeded" {
				if w.StageID == "motion_transfer" && res.ErrorCode == "RECIPE_UNAVAILABLE" {
					return res, fail(res.ErrorCode, "Tela render log did not confirm both a single inference window and the expected output path")
				}
				return res, fail(firstCode(res.ErrorCode, "ENGINE_FAILED"), "%s ended %s", w.Name, res.Status)
			}
			return res, nil
		}
		if !r.now().Before(deadline) {
			return engine.StageResult{WorkerSettled: false}, fail("STAGE_TIMEOUT", "%s timed out", w.Name)
		}
		heartbeat(ctx)
		r.sleep(r.poll())
	}
}

// Start implements ▶: lease first, then warm the workload to one replica.
func (r *Runner) Start(ctx context.Context, name string) error {
	r.init()
	w, ok := r.workload(name)
	if !ok {
		return fail("OUT_OF_SCOPE", "%s", name)
	}
	r.slot.Lock()
	defer r.slot.Unlock()
	r.mu.Lock()
	previous, exists := r.manual[name]
	r.mu.Unlock()
	if exists {
		current, err := r.Leases.Get(ctx, previous.LeaseID)
		if err != nil {
			return err
		}
		if current.Granted() {
			return nil
		}
		return fail("MANUAL_LEASE_NOT_ACTIVE", "stop and reconcile %s before starting again", name)
	}
	// A new start after stop is a new reservation. Reusing a permanent acquire
	// key would replay the previously released lease forever.
	id := fmt.Sprintf("manual-%s-%d-%d", name, r.now().UnixNano(), manualStartSequence.Add(1))
	l, err := r.Leases.Acquire(ctx, lease.AcquireRequest{TaskID: id, AttemptID: "att-1", StageID: w.StageID, ConsumerKind: w.ConsumerKind})
	if err != nil {
		return fail(firstCode(lease.CodeOf(err), "GPU_SCHEDULER_UNAVAILABLE"), "%v", err)
	}
	if !l.Granted() {
		_, _ = r.Leases.Release(ctx, l, lease.ReleaseRequest{WorkerSettled: true})
		return fail("GPU_BUSY", "no GPU budget available now")
	}
	if err := r.switchRouteManual(ctx, w); err != nil {
		_, _ = r.Leases.Release(ctx, l, lease.ReleaseRequest{WorkerSettled: true})
		return err
	}
	if err := r.Runtime.Warm(ctx, w.Name, l, r.AppID, id); err != nil {
		_, _ = r.Leases.Release(ctx, l, lease.ReleaseRequest{WorkerSettled: true})
		return err
	}
	r.mu.Lock()
	r.manual[name] = l
	r.lastActive[name] = r.now()
	r.mu.Unlock()
	return nil
}

func (r *Runner) switchRouteManual(ctx context.Context, w engine.Workload) error {
	if w.ExclusiveGroup == "" {
		return nil
	}
	for _, other := range r.Workloads {
		if other.Name == w.Name || other.ExclusiveGroup != w.ExclusiveGroup {
			continue
		}
		if st, err := r.Runtime.Status(ctx, other.Name); err == nil && st.Replicas > 0 {
			if err := r.Stop(ctx, other.Name); err != nil {
				return err
			}
		}
	}
	return nil
}

// Stop implements ■: Runtime reclaim (seal, settle, scale to zero), then release
// any lease the operator held for a manual start. Busy workloads are refused.
func (r *Runner) Stop(ctx context.Context, name string) error {
	r.init()
	if _, ok := r.workload(name); !ok {
		return fail("OUT_OF_SCOPE", "%s", name)
	}
	r.mu.Lock()
	busy := r.inflight[name] > 0
	r.mu.Unlock()
	if busy {
		return fail("WORKLOAD_BUSY", "%s is running a task", name)
	}
	settled, err := r.Runtime.Reclaim(ctx, name)
	if err != nil {
		return err
	}
	if !settled {
		return fail("WORKER_NOT_SETTLED", "%s did not settle", name)
	}
	r.mu.Lock()
	l, ok := r.manual[name]
	delete(r.manual, name)
	r.mu.Unlock()
	if ok {
		if _, err := r.Leases.Release(ctx, l, lease.ReleaseRequest{WorkerSettled: true}); err != nil {
			return err
		}
	}
	return nil
}

// ReapIdle scales idle non-resident workloads to zero through Runtime reclaim.
// It is the operator-owned replacement of the Video MCP idle retirement.
func (r *Runner) ReapIdle(ctx context.Context) []string {
	r.init()
	var reaped []string
	for _, w := range r.Workloads {
		if !w.IdleScaleToZero || w.Resident {
			continue
		}
		r.mu.Lock()
		busy := r.inflight[w.Name] > 0
		_, manual := r.manual[w.Name]
		last := r.lastActive[w.Name]
		if last.IsZero() {
			last = r.started
		}
		r.mu.Unlock()
		idle := time.Duration(w.IdleSeconds) * time.Second
		if idle <= 0 {
			idle = 10 * time.Minute
		}
		if busy || manual || r.now().Sub(last) < idle {
			continue
		}
		st, err := r.Runtime.Status(ctx, w.Name)
		if err != nil || st.Replicas == 0 {
			continue
		}
		if !r.slot.TryLock() { // never reap while a pipeline is between stages
			continue
		}
		settled, err := r.Runtime.Reclaim(ctx, w.Name)
		r.slot.Unlock()
		if err == nil && settled {
			reaped = append(reaped, w.Name)
			r.mu.Lock()
			r.ReaperJournal = append(r.ReaperJournal, "idle-reclaim:"+w.Name)
			r.mu.Unlock()
		}
	}
	return reaped
}

func firstCode(v ...string) string {
	for _, s := range v {
		if s != "" {
			return s
		}
	}
	return ""
}
