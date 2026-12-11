package cluster_test

import (
	"context"
	"fmt"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/lease"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/testfakes"
	"testing"
)

type replayManualLeases struct {
	*testfakes.Leases
	cache        map[string]lease.Lease
	acquisitions int
}

func (f *replayManualLeases) Acquire(ctx context.Context, r lease.AcquireRequest) (lease.Lease, error) {
	key := fmt.Sprintf("%s/%s/%s", r.TaskID, r.AttemptID, r.StageID)
	if old, ok := f.cache[key]; ok {
		return old, nil
	}
	f.acquisitions++
	l, err := f.Leases.Acquire(ctx, r)
	if err == nil {
		f.cache[key] = l
	}
	return l, err
}
func (f *replayManualLeases) Release(ctx context.Context, l lease.Lease, r lease.ReleaseRequest) (lease.Lease, error) {
	out, err := f.Leases.Release(ctx, l, r)
	if err == nil {
		for k, v := range f.cache {
			if v.LeaseID == l.LeaseID {
				f.cache[k] = out
			}
		}
	}
	return out, err
}
func TestManualRestartDoesNotReplayReleasedLease(t *testing.T) {
	rig := clusterRig(nil)
	f := &replayManualLeases{Leases: rig.leases, cache: map[string]lease.Lease{}}
	rig.runner.Leases = f
	ctx := context.Background()
	if err := rig.runner.Start(ctx, profiles.WorkloadDepth); err != nil {
		t.Fatal(err)
	}
	if err := rig.runner.Start(ctx, profiles.WorkloadDepth); err != nil {
		t.Fatal(err)
	}
	if f.acquisitions != 1 {
		t.Fatal("repeat start acquired another lease")
	}
	if err := rig.runner.Stop(ctx, profiles.WorkloadDepth); err != nil {
		t.Fatal(err)
	}
	if err := rig.runner.Start(ctx, profiles.WorkloadDepth); err != nil {
		t.Fatalf("restart replayed old lease: %v", err)
	}
	if f.acquisitions != 2 {
		t.Fatal("restart did not request a new reservation")
	}
}
