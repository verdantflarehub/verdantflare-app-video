package engine

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/lease"
)

func TestContinuationPayload(t *testing.T) {
	c := HTTPClient{ArtifactRoot: t.TempDir()}
	w := Workload{Endpoint: "videos", Name: "video-minimax-h3-fasth3"}
	payload := map[string]any{"project_id": "test", "duration_seconds": 10, "continuation_prompt": "walk"}
	out, _, err := c.buildEnginePayload(w, "test", payload)
	if err != nil || out["continuation_prompt"] != "walk" {
		t.Fatalf("continuation not forwarded: %v", err)
	}
	for _, seconds := range []int{5, 15, 20} {
		payload["duration_seconds"] = seconds
		if _, _, err := c.buildEnginePayload(w, "test", payload); err == nil {
			t.Fatalf("unexpected duration %d", seconds)
		}
	}
}

func TestReclaimProofSealedEpochFallback(t *testing.T) {
	for _, tc := range []struct {
		name string
		body map[string]any
		want int64
	}{
		{"nested", map[string]any{"reclaim_proof": map[string]any{"sealed_gpu_epoch": 7}}, 7},
		{"zero", map[string]any{"gpu_epoch": 0, "reclaim_proof": map[string]any{"sealed_gpu_epoch": 8}}, 8},
		{"top-precedence", map[string]any{"gpu_epoch": 9, "reclaim_proof": map[string]any{"sealed_gpu_epoch": 8}}, 9},
		{"flat", map[string]any{"sealed_gpu_epoch": 10}, 10},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { json.NewEncoder(w).Encode(tc.body) }))
			defer srv.Close()
			c := &HTTPClient{}
			proof, epoch, err := c.ReclaimProof(context.Background(), Workload{Name: "test", URL: srv.URL}, lease.Lease{LeaseID: "L1"})
			if err != nil || proof == nil || epoch != tc.want {
				t.Fatalf("proof=%v epoch=%d err=%v", proof, epoch, err)
			}
		})
	}
	for _, v := range []any{float64(11), int64(11), int(11)} {
		if got := asInt(v, 0); got != 11 {
			t.Fatalf("%T epoch decoded as %d", v, got)
		}
	}
}
