package tela

import (
	"context"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/lease"
	"net/http"
	"testing"
	"time"
)

type snapshot struct{ lease.Lease }

func (s snapshot) Get(context.Context, string) (lease.Lease, error) { return s.Lease, nil }
func TestGrant(t *testing.T) {
	now := time.Now()
	d := DeviceIdentity{"pod", "container", "boot", "GPU-dev"}
	l := lease.Lease{LeaseID: "lease", HolderTaskID: "job", StageID: "render", AttemptID: "att-1", FencingToken: 3, State: "running", GPUUUID: d.GPU, PodUID: d.Pod, ContainerID: d.Container, BootID: d.Boot, ExpiresAt: now.Add(time.Minute).Format(time.RFC3339Nano)}
	h := http.Header{}
	for k, v := range l.GrantHeadersWithIdentity("tela", "job", d.Pod, d.Container, d.Boot) {
		h.Set(k, v)
	}
	if e := d.VerifyGrant(t.Context(), snapshot{l}, h, now); e != nil {
		t.Fatal(e)
	}
	for key := range h {
		bad := h.Clone()
		bad.Set(key, "wrong")
		if d.VerifyGrant(t.Context(), snapshot{l}, bad, now) == nil {
			t.Fatal(key)
		}
	}
	if d.VerifyGrant(t.Context(), snapshot{l}, h, now.Add(time.Minute)) == nil {
		t.Fatal("expired")
	}
	l.State = "released"
	if d.VerifyGrant(t.Context(), snapshot{l}, h, now) == nil {
		t.Fatal("released")
	}
}
