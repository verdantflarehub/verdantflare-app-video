package cluster

import (
	"context"
	"fmt"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/lease"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
)

// ResumeMotion reconciles the original worker task. Only an unclaimed queue
// entry may go through Execute and submit a new stage.
func (r *Runner) ResumeMotion(ctx context.Context, id string) error {
	r.init()
	task, err := r.Ledger.Get("", id)
	if err != nil {
		return err
	}
	if task.Status == "queued" && task.Stage == "" && !task.CancelRequested {
		r.Execute(ctx, id)
		return nil
	}
	r.slot.Lock()
	defer r.slot.Unlock()
	task, err = r.Ledger.Get("", id)
	if err != nil || task.Terminal() && task.LeaseID == "" {
		return err
	}
	if task.Tool != "h3motion.transfer" || len(r.Workloads) != 1 {
		return fmt.Errorf("unexpected motion recovery scope")
	}
	w := r.Workloads[0]
	var cur lease.Lease
	if task.LeaseID != "" {
		cur, err = r.Leases.Get(ctx, task.LeaseID)
		if err != nil {
			return err
		}
		if cur.HolderTaskID != id || cur.LeaseID != task.LeaseID || cur.StageID != w.StageID {
			return fmt.Errorf("original motion lease ownership could not be confirmed")
		}
	}
	var result engine.StageResult
	var outcome error
	switch {
	case task.Terminal():
		// Success was persisted before the previous process released the lease.
	case task.Status == "running" && task.ProjectID != "":
		result, outcome = r.pollEngine(ctx, id, w, id+"-s1", &cur)
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if outcome == nil {
			outcome = r.commitMotionResult(id, result)
			if outcome != nil && outcome != errMotionCancelled {
				return outcome
			}
		}
	case task.CancelRequested:
		outcome = errMotionCancelled
	default:
		outcome = fail("ENGINE_FAILED", "control interrupted before worker submission")
	}
	if cur.LeaseID != "" && !cur.Terminal() {
		if err := r.releaseStage(ctx, id, cur, w, engine.Identity{}, result.WorkerSettled, nil, 0); err != nil {
			return err
		}
	}
	r.finish(id, outcome)
	final, err := r.Ledger.Update(id, func(t *operator.Task) {
		if t.Terminal() && t.LeaseID == task.LeaseID {
			t.LeaseID = ""
		}
	})
	if err == nil && !final.Terminal() {
		return fmt.Errorf("motion recovery outcome has not been persisted")
	}
	return err
}
