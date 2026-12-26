package engine

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestSwapVerifiesBothInputsAndOutputs(t *testing.T) {
	c := &HTTPClient{ArtifactRoot: t.TempDir()}
	src, err := c.saveArtifactBytes("p", stationCache, "source.mp4", "video/mp4", []byte("source"))
	if err != nil {
		t.Fatal(err)
	}
	img, err := c.saveArtifactBytes("p", stationCache, "face.png", "image/png", []byte("reference"))
	if err != nil {
		t.Fatal(err)
	}
	hashes := map[string]any{"source_artifact_id": src.SHA256, "character_image_artifact_id": img.SHA256}
	payload := map[string]any{"source_artifact_id": src.ArtifactID, "character_image_artifact_id": img.ArtifactID,
		"project_id": "p", "prompt": "actor", "input_sha256": hashes, "station_inputs": true}
	output, preview := []byte("video"), []byte("preview")
	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == "POST":
			json.NewDecoder(r.Body).Decode(&body)
			json.NewEncoder(w).Encode(map[string]any{"video_task_id": body["idempotency_key"]})
		case strings.HasSuffix(r.URL.Path, "/content"):
			w.Write(output)
		case strings.HasSuffix(r.URL.Path, "/preview"):
			w.Write(preview)
		default:
			json.NewEncoder(w).Encode(map[string]any{"video_task_id": body["idempotency_key"], "status": "succeeded", "worker_settled": true,
				"result": map[string]any{"parameters": body, "input_sha256": src.SHA256,
					"output_sha256": fmt.Sprintf("%x", sha256.Sum256(output)), "preview_sha256": fmt.Sprintf("%x", sha256.Sum256(preview))}})
		}
	}))
	defer srv.Close()
	wl := Workload{StageID: "character_swap", Endpoint: "character-swap", URL: srv.URL}
	ctx := context.Background()
	if err := c.Submit(ctx, wl, "swap", payload, nil); err != nil {
		t.Fatal(err)
	}
	if body["station_inputs"] != nil || body["input_sha256"] != nil || body["source_sha256"] != src.SHA256 || body["character_image_sha256"] != img.SHA256 {
		t.Fatal("bad runtime contract")
	}
	res, err := c.Poll(ctx, wl, "swap", "p")
	if err != nil || res.Status != "succeeded" || res.ArtifactID == "" || res.Output["comparison_artifact_id"] == res.ArtifactID || res.Output["comparison_size"] != len(preview) {
		t.Fatal(res, err)
	}
	body["character_image_sha256"] = src.SHA256
	res, err = c.Poll(ctx, wl, "swap", "p")
	if err != nil || res.Status != "failed" || res.ArtifactID != "" {
		t.Fatal("accepted changed reference")
	}
	hashes["source_artifact_id"] = img.SHA256
	if err := c.Submit(ctx, wl, "other", payload, nil); err == nil {
		t.Fatal("accepted changed video")
	}
}
