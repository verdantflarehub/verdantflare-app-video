package cluster_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/lease"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/testfakes"
)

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
func (f *delayedEngines) Poll(ctx context.Context, w engine.Workload, id string) (engine.StageResult, error) {
	f.polls[id]++
	if f.polls[id] <= 3 {
		return engine.StageResult{Status: "running"}, nil
	}
	return f.Engines.Poll(ctx, w, id)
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
