package telaworker

import (
	"context"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/lease"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/tela"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

type station struct{ l lease.Lease }

func (s station) Get(context.Context, string) (lease.Lease, error) { return s.l, nil }
func TestControlWorker(t *testing.T) {
	for _, cancel := range []bool{false, true} {
		ctx := t.Context()
		d := tela.DeviceIdentity{Pod: "pod", Container: "container", Boot: "boot", GPU: "GPU-dev"}
		l := lease.Lease{LeaseID: "lease", HolderTaskID: "task", StageID: "render", AttemptID: "att-1", FencingToken: 3, State: "running", GPUUUID: d.GPU, PodUID: d.Pod, ContainerID: d.Container, BootID: d.Boot, ExpiresAt: time.Now().Add(time.Minute).Format(time.RFC3339Nano)}
		h := l.GrantHeadersWithIdentity("tela", "task", d.Pod, d.Container, d.Boot)
		token := strings.Repeat("t", 32)
		dir := t.TempDir()
		var called atomic.Int32
		s := &Server{Device: d, Token: token, Station: station{l}, Run: func(ctx context.Context, p map[string]any) (Result, error) {
			called.Add(1)
			if cancel {
				<-ctx.Done()
				return Result{}, ctx.Err()
			}
			path := dir + "/result.mp4"
			if err := os.WriteFile(path, []byte("test output"), 0600); err != nil {
				return Result{}, err
			}
			digest, e := checksum(path)
			return Result{Path: path, Digest: digest}, e
		}}
		server := httptest.NewServer(s.Handler())
		t.Setenv("TELA_WORKER_TOKEN", token)
		c := engine.HTTPClient{ArtifactRoot: dir}
		w := engine.Workload{Endpoint: "tela", StageID: "render", TokenEnv: "TELA_WORKER_TOKEN", URL: server.URL}
		payload := map[string]any{"project_id": "p", "input_sha256": map[string]any{}}
		for i := 0; i < 2; i++ {
			if e := c.Submit(ctx, w, "task-s1", payload, h); e != nil {
				t.Fatal(e)
			}
		}
		if cancel {
			if e := c.Cancel(ctx, w, "task-s1"); e != nil {
				t.Fatal(e)
			}
		}
		for i := 0; ; i++ {
			r, e := c.Poll(ctx, w, "task-s1", "p")
			if e != nil || i > 100 {
				t.Fatal(e, r)
			}
			if r.Terminal() {
				if !r.WorkerSettled || called.Load() != 1 || cancel && r.Status != "cancelled" || !cancel && r.ArtifactID == "" {
					t.Fatal(r)
				}
				break
			}
			time.Sleep(time.Millisecond * 10)
		}
		server.Close()
	}
}

func TestProbeIsolation(t *testing.T) {
	h := (&Server{Token: strings.Repeat("a", 32)}).Handler()
	for path, status := range map[string]int{"/readyz": 204, "/health": 401, "/v1/tela/task": 401} {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("GET", path, nil))
		if w.Code != status || w.Body.Len() != 0 {
			t.Fatal(path, w.Code)
		}
	}
}
