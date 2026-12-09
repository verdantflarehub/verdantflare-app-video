package lease

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestDowngradeFallbackAndHolderHeader(t *testing.T) {
	var paths []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		paths = append(paths, r.URL.Path)
		if r.Header.Get("X-GPU-Holder-App-Id") != "video-engine-cluster" {
			t.Errorf("holder header missing")
		}
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		switch {
		case strings.HasSuffix(r.URL.Path, "/downgrade"):
			w.WriteHeader(409)
			_, _ = w.Write([]byte(`{"code":"LOCK_DOWNGRADE_DISABLED_BEFORE_CUTOVER"}`))
		case strings.HasSuffix(r.URL.Path, "/heartbeat"):
			if body["new_stage_id"] != "postprocess_rife" {
				t.Errorf("handoff lost stage: %v", body)
			}
			_, _ = w.Write([]byte(`{"lease_id":"L1","state":"leased","fencing_token":1,"version":3}`))
		case strings.HasSuffix(r.URL.Path, "/release"):
			_, _ = w.Write([]byte(`{"lease_id":"L1","state":"released"}`))
		}
	}))
	defer srv.Close()
	c := &HTTPClient{BaseURL: srv.URL, Holder: "video-engine-cluster"}
	l := Lease{LeaseID: "L1", FencingToken: 1, Version: 2, State: "leased"}
	out, err := c.Downgrade(context.Background(), l, TransitionRequest{NewStageID: "postprocess_rife", DowngradeToMiB: 4096})
	if err != nil || !out.DowngradeSkipped {
		t.Fatalf("fallback failed: %+v %v", out, err)
	}
	if _, err := c.Release(context.Background(), l, ReleaseRequest{WorkerSettled: true}); err != nil {
		t.Fatal(err)
	}
	if len(paths) != 3 || !strings.Contains(paths[0], "/internal/v1/gpu-scheduler/leases/L1/downgrade") {
		t.Fatalf("unexpected scheduler calls: %v", paths)
	}
}

func TestGrantHeaders(t *testing.T) {
	h := Lease{LeaseID: "L9", FencingToken: 4, State: "leased", StageID: "generation", GPUUUIDs: []string{"GPU-0"}}.GrantHeaders("video-engine-cluster", "vec-1")
	if h["X-VF-GPU-Lease-ID"] != "L9" || h["X-GPU-Holder-App-Id"] != "video-engine-cluster" || h["X-VF-GPU-UUID"] != "GPU-0" {
		t.Fatalf("bad headers %v", h)
	}
}
