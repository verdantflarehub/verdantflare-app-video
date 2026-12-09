// Package app wires one operator control plane from environment variables.
package app

import (
	"context"
	"errors"
	"log"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/cluster"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/dashboard"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/lease"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/mcpreg"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/pgledger"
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

// Run starts the control plane for a profile and blocks until SIGTERM/SIGINT.
func Run(profile operator.Profile, plan func([]engine.Workload) cluster.Planner) {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM, os.Interrupt)
	defer stop()

	appID := env("VF_APP_ID", profile.AppID)
	profile.AppVersion = env("VF_APP_VERSION", profile.AppVersion)
	profile.ArtifactBase = env("ARTIFACT_CONTENT_BASE", profile.ArtifactBase)
	tokenPath := env("OPERATOR_ENGINE_TOKEN_PATH", "/var/run/secrets/verdantflare/operator-engine/token")
	runtimeURL := env("STATION_RUNTIME_URL", "http://station-runtime.verdantflare-station.svc:5056")
	rt := &runtimeengine.HTTPClient{BaseURL: runtimeURL, AppID: appID, TokenPath: tokenPath}
	ttl, _ := strconv.Atoi(env("GPU_LEASE_TTL_SECONDS", "90"))
	leases := &lease.HTTPClient{BaseURL: env("STATION_GPU_SCHEDULER_URL", runtimeURL), Holder: appID, TokenPath: tokenPath, TTL: ttl}
	ledger := openLedger(ctx, appID, profile.TaskPrefix)
	gate := &StopGate{Runtime: rt, Workload: profile.Workloads[0].Name, TTL: 5 * time.Second}
	runner := &cluster.Runner{
		AppID: appID, Ledger: ledger, Leases: leases, Runtime: rt, Engines: &engine.HTTPClient{},
		Workloads: profile.Workloads, Plan: plan(profile.Workloads), IsStopped: gate.IsStopped,
	}
	studioToken := strings.TrimSpace(os.Getenv(dashboard.TokenEnv(profile.AppID)))
	if !dashboard.ValidToken(studioToken) {
		log.Printf("%s: %s not configured; Studio dashboard endpoints answer 503", appID, dashboard.TokenEnv(profile.AppID))
	}
	srv := &operator.Server{Profile: profile, Ledger: ledger, Runtime: rt, Exec: runner, Controller: runner, IsStopped: gate.IsStopped, Async: true,
		Studio: dashboard.NewHandler(profile.Release(), studioToken)}
	go func() {
		t := time.NewTicker(30 * time.Second)
		defer t.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-t.C:
				for _, w := range runner.ReapIdle(context.Background()) {
					log.Printf("%s idle reclaim: %s scaled to zero", appID, w)
				}
			}
		}
	}()

	var regDone chan struct{}
	if pub := newPublisher(profile); pub != nil {
		regDone = make(chan struct{})
		go func() { pub.Run(ctx); close(regDone) }()
	}

	addr := env("LISTEN_ADDR", ":8080")
	httpSrv := &http.Server{Addr: addr, Handler: srv, ReadHeaderTimeout: 10 * time.Second}
	errc := make(chan error, 1)
	go func() { errc <- httpSrv.ListenAndServe() }()
	log.Printf("%s %s control plane listening on %s", appID, profile.AppVersion, addr)
	select {
	case err := <-errc:
		log.Fatal(err)
	case <-ctx.Done():
	}
	shutdown, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	if regDone != nil {
		<-regDone // lease revoked: Studio drops the tools before the listener closes
	}
	_ = httpSrv.Shutdown(shutdown)
	if c, ok := ledger.(interface{ Close() error }); ok {
		_ = c.Close()
	}
}

// openLedger uses the Core-issued PostgreSQL schema when <appId>-db-secret is
// mounted, otherwise the in-process ledger. A configured but unreachable
// database is fatal: silently falling back would split the task ledger.
func openLedger(ctx context.Context, appID, prefix string) operator.TaskLedger {
	cfg, err := pgledger.ConfigFromEnv(appID, os.Getenv)
	if errors.Is(err, pgledger.ErrNotConfigured) {
		log.Printf("%s: no operator database configured, using in-memory task ledger", appID)
		return operator.NewLedger(prefix)
	}
	if err != nil {
		log.Fatalf("%s: %v", appID, err)
	}
	var l *pgledger.Ledger
	for attempt := 1; ; attempt++ {
		l, err = pgledger.Open(ctx, cfg, prefix)
		if err == nil {
			break
		}
		if attempt >= 6 || ctx.Err() != nil {
			log.Fatalf("%s: operator database: %v", appID, err)
		}
		log.Printf("%s: operator database not ready (attempt %d): %v", appID, attempt, err)
		time.Sleep(time.Duration(attempt) * 2 * time.Second)
	}
	if ids, err := l.RecoverOrphans(ctx); err != nil {
		log.Printf("%s: orphan task recovery failed: %v", appID, err)
	} else if len(ids) > 0 {
		log.Printf("%s: failed %d task(s) orphaned by the previous control plane", appID, len(ids))
	}
	log.Printf("%s: task ledger persisted in PostgreSQL schema %s", appID, cfg.Schema)
	return l
}

// RegistrationTools returns the MCP tools exactly as tools/list serves them.
func RegistrationTools(profile operator.Profile) []mcpreg.Tool {
	out := make([]mcpreg.Tool, 0, len(profile.Tools)+1)
	for _, t := range profile.Tools {
		out = append(out, mcpreg.Tool{Name: t.Name, Description: t.Description, InputSchema: t.InputSchema})
	}
	return append(out, mcpreg.Tool{Name: profile.StatusTool, Description: operator.StatusToolDescription, InputSchema: operator.StatusToolSchema()})
}

// newPublisher returns the etcd MCP self-registration when ETCD_ENDPOINTS is set.
func newPublisher(profile operator.Profile) *mcpreg.Publisher {
	endpoints := strings.TrimSpace(os.Getenv("ETCD_ENDPOINTS"))
	if endpoints == "" {
		log.Printf("%s: ETCD_ENDPOINTS not set, MCP runtime registration disabled", profile.AppID)
		return nil
	}
	cli, err := mcpreg.NewClient(endpoints, strings.TrimSpace(os.Getenv("ETCD_USERNAME")), os.Getenv("ETCD_PASSWORD"))
	if err != nil {
		log.Fatalf("%s: %v", profile.AppID, err)
	}
	installationID := strings.TrimSpace(os.Getenv("INSTALLATION_ID"))
	if installationID == "" {
		log.Printf("%s: INSTALLATION_ID empty; Studio will not bind this registration to the installed release", profile.AppID)
	}
	endpoint := env("MCP_SERVICE_ENDPOINT", dashboard.MCPEndpoint(profile.Service()))
	tools := RegistrationTools(profile)
	if _, err := mcpreg.Build(profile.AppID, installationID, endpoint, profile.AppVersion, tools, time.Now()); err != nil {
		log.Fatalf("%s: %v", profile.AppID, err)
	}
	ttl, _ := strconv.ParseInt(env("MCP_REGISTRATION_TTL_SECONDS", "30"), 10, 64)
	return &mcpreg.Publisher{
		Client: cli, TTL: ttl,
		Registration: func(now time.Time) (mcpreg.Registration, error) {
			return mcpreg.Build(profile.AppID, installationID, endpoint, profile.AppVersion, tools, now)
		},
	}
}
