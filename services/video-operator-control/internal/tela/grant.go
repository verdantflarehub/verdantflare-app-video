package tela

import (
	"context"
	"errors"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/lease"
)

type LeaseReader interface {
	Get(context.Context, string) (lease.Lease, error)
}

// DeviceIdentity is determined on the worker independently of request headers.
type DeviceIdentity struct{ Pod, Container, Boot, GPU string }

func (d DeviceIdentity) VerifyGrant(ctx context.Context, station LeaseReader, h http.Header, now time.Time) error {

	id := h.Get("X-VF-GPU-Lease-ID")
	if !validID.MatchString(id) || d.Pod == "" || d.Container == "" || d.Boot == "" || d.GPU == "" {
		return errors.New("GRANT_IDENTITY")
	}
	l, err := station.Get(ctx, id)
	if err != nil {
		var sched *lease.Error
		if errors.As(err, &sched) {
			return errors.New("LEASE_LOOKUP_" + strconv.Itoa(sched.Status))
		}
		return errors.New("LEASE_LOOKUP_UNAVAILABLE")
	}
	expires, e := time.Parse(time.RFC3339Nano, l.ExpiresAt)
	if e != nil || !expires.After(now) || l.LeaseID != id || !l.Granted() || l.FencingToken <= 0 || l.HolderTaskID == "" || l.StageID != "render" || l.AttemptID == "" {
		return errors.New("GRANT_STATE")
	}
	if l.PodUID != d.Pod || l.ContainerID != d.Container || l.BootID != d.Boot {
		return errors.New("GRANT_TARGET")
	}
	if (l.GPUUUID != "" && l.GPUUUID != d.GPU) || len(l.GPUUUIDs) > 1 {
		return errors.New("GRANT_DEVICE")
	}
	expected := l.GrantHeadersWithIdentity("tela", l.HolderTaskID, d.Pod, d.Container, d.Boot)
	if expected["X-VF-GPU-UUID"] != d.GPU {
		return errors.New("GRANT_UUID")
	}
	for name, value := range expected {
		if name == "X-VF-GPU-Expires-At" {
			continue
		}
		if len(h.Values(name)) != 1 || strings.TrimSpace(h.Get(name)) != value {
			return errors.New("GRANT_HEADER_" + name)
		}
	}
	// A heartbeat may extend the lease after the original request.
	until, e := time.Parse(time.RFC3339Nano, h.Get("X-VF-GPU-Expires-At"))
	if e != nil || !until.After(now) || until.After(expires) {
		return errors.New("GRANT_EXPIRY")
	}
	return nil
}
