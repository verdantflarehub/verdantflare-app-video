package cluster

import (
	"context"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/lease"
	"testing"
	"time"
)

type warmBeats struct {
	lease.Client
	done chan error
}

func (b warmBeats) Heartbeat(ctx context.Context, l lease.Lease) (lease.Lease, error) {
	l.Version++
	if l.Version == 2 {
		close(b.done)
	}
	return l, nil
}
func TestTelaColdPullRenewsBeforeBinding(t *testing.T) {
	done := make(chan error)
	r := Runner{Leases: warmBeats{done: done}}
	l := lease.Lease{LeaseID: "cold"}
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	if err := r.awaitTelaWarm(ctx, done, &l, time.Millisecond); err != nil || l.Version < 2 {
		t.Fatal("cold start failed to preserve renewal", err)
	}
}
