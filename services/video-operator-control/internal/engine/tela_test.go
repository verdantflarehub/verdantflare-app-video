package engine

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func TestTelaSingleResult(t *testing.T) {
	ctx := t.Context()
	c := &HTTPClient{ArtifactRoot: t.TempDir()}
	var settled atomic.Bool
	var downloads atomic.Int32
	key := deterministicVideoTaskKey("stage")
	data := []byte("test artifact")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer fixture" {
			t.Error("service identity missing")
		}
		switch r.URL.Path {
		case "/v1/tela":
			var body map[string]any
			if json.NewDecoder(r.Body).Decode(&body) != nil || body["window_frames"] != float64(124) {
				t.Error("window size missing in worker request")
			}
			if r.Header.Get("X-VF-GPU-Lease-ID") != "lease" {
				t.Error("grant missing")
			}
			json.NewEncoder(w).Encode(map[string]any{"id": key})
		case "/v1/tela/" + key:
			json.NewEncoder(w).Encode(map[string]any{"id": key, "project_id": "p", "status": "succeeded", "worker_settled": settled.Load(), "output_sha256": fmt.Sprintf("%x", sha256.Sum256(data))})
		case "/v1/tela/" + key + "/cancel":
			if r.Method != "POST" {
				t.Error("cancel")
			}
			fmt.Fprint(w, "{}")
		case "/v1/tela/" + key + "/content":
			downloads.Add(1)
			w.Write(data)
		default:
			t.Error(r.URL.Path)
			w.WriteHeader(404)
		}
	}))
	defer server.Close()
	t.Setenv("TELA_WORKER_TOKEN", "fixture")
	w := Workload{Endpoint: "tela", StageID: "render", TokenEnv: "TELA_WORKER_TOKEN", URL: server.URL}
	args := map[string]any{"project_id": "p", "window_frames": 124, "input_sha256": map[string]any{}}
	if c.Submit(ctx, w, "stage", args, nil) == nil {
		t.Fatal("missing grant")
	}
	grant := map[string]string{"X-VF-GPU-Lease-ID": "lease", "X-VF-GPU-Fencing-Token": "1", "X-GPU-Holder-App-Id": "tela"}
	if err := c.Submit(ctx, w, "stage", args, grant); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Poll(ctx, w, "stage", "other"); err == nil {
		t.Fatal("cross-project poll")
	}
	if r, e := c.Poll(ctx, w, "stage", "p"); e != nil || r.Terminal() || downloads.Load() != 0 {
		t.Fatal(r, e)
	}
	settled.Store(true)
	for i := 0; i < 2; i++ {
		r, e := c.Poll(ctx, w, "stage", "p")
		if e != nil || !r.WorkerSettled || r.ArtifactID == "" || downloads.Load() != 1 {
			t.Fatal(r, e)
		}
		args["source"] = r.ArtifactID
		if _, _, e := c.buildEnginePayload(w, key, args); e == nil || !strings.Contains(e.Error(), "changed") {
			t.Fatal(e)
		}
	}
	if e := c.Cancel(ctx, w, "stage"); e != nil {
		t.Fatal(e)
	}
}
