// Package app wires one operator control plane from environment variables.
package app

import (
	"context"
	"log"
	"net/http"
	"os"
	"strconv"
	"sync"
	"time"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/cluster"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/lease"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/runtimeengine"
)

func env(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

// StopGate caches the app desired_state reported by Runtime for a few seconds.
type StopGate struct {
	Runtime  runtimeengine.Client
	Workload string
	TTL      time.Duration
	mu       sync.Mutex
	at       time.Time
	stopped  bool
}

// IsStopped reports desired_state == stopped (fail-open only on transport error
// because :5056 and Runtime re-check the gate on every lease and warm).
func (g *StopGate) IsStopped(ctx context.Context) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	if time.Since(g.at) < g.TTL {
		return g.stopped
	}
	st, err := g.Runtime.Status(ctx, g.Workload)
	if err == nil {
		g.stopped = st.DesiredState == "stopped"
	} else if runtimeengine.CodeOf(err) == "APP_STOPPED" {
		g.stopped = true
	}
	g.at = time.Now()
	return g.stopped
}

// Run starts the control plane for a profile and blocks.
func Run(profile operator.Profile, plan func([]engine.Workload) cluster.Planner) {
	appID := env("VF_APP_ID", profile.AppID)
	profile.ArtifactBase = env("ARTIFACT_CONTENT_BASE", profile.ArtifactBase)
	tokenPath := env("OPERATOR_ENGINE_TOKEN_PATH", "/var/run/secrets/verdantflare/operator-engine/token")
	runtimeURL := env("STATION_RUNTIME_URL", "http://station-runtime.verdantflare-station.svc:5056")
	rt := &runtimeengine.HTTPClient{BaseURL: runtimeURL, AppID: appID, TokenPath: tokenPath}
	ttl, _ := strconv.Atoi(env("GPU_LEASE_TTL_SECONDS", "90"))
	leases := &lease.HTTPClient{BaseURL: env("STATION_GPU_SCHEDULER_URL", runtimeURL), Holder: appID, TokenPath: tokenPath, TTL: ttl}
	ledger := operator.NewLedger(profile.TaskPrefix)
	gate := &StopGate{Runtime: rt, Workload: profile.Workloads[0].Name, TTL: 5 * time.Second}
	runner := &cluster.Runner{
		AppID: appID, Ledger: ledger, Leases: leases, Runtime: rt, Engines: &engine.HTTPClient{},
		Workloads: profile.Workloads, Plan: plan(profile.Workloads), IsStopped: gate.IsStopped,
	}
	srv := &operator.Server{Profile: profile, Ledger: ledger, Runtime: rt, Exec: runner, Controller: runner, IsStopped: gate.IsStopped, Async: true}
	go func() {
		for range time.Tick(30 * time.Second) {
			for _, w := range runner.ReapIdle(context.Background()) {
				log.Printf("%s idle reclaim: %s scaled to zero", appID, w)
			}
		}
	}()
	addr := env("LISTEN_ADDR", ":8080")
	log.Printf("%s control plane listening on %s", appID, addr)
	if err := http.ListenAndServe(addr, srv); err != nil {
		log.Fatal(err)
	}
}
