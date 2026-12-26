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

func TestH3ResultBindsActualFileAndDuration(t *testing.T) {
	const data = "simulated-output"
	sum := fmt.Sprintf("%x", sha256.Sum256([]byte(data)))
	for _, digest := range []string{sum, strings.Repeat("a", 64)} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if strings.HasSuffix(r.URL.Path, "/content") {
				_, _ = w.Write([]byte(data))
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"id": deterministicVideoTaskKey("task"), "status": "completed",
				"result": map[string]any{"content_sha256": digest,
					"media": map[string]any{"duration_seconds": 5.167, "path": "/private"}},
			})
		}))
		client := &HTTPClient{ArtifactRoot: t.TempDir()}
		res, err := client.Poll(context.Background(), Workload{Endpoint: "videos", URL: srv.URL}, "task", "proj")
		srv.Close()
		if err != nil {
			t.Fatal(err)
		}
		if digest != sum {
			if res.ErrorCode != "ARTIFACT_DIGEST_MISMATCH" || res.ArtifactID != "" {
				t.Fatalf("incorrectly accepted: %+v", res)
			}
			continue
		}
		media, _ := res.Output["media"].(map[string]any)
		if media["size"] != len(data) || media["duration_seconds"] != 5.167 || media["path"] != nil || res.Output["output_sha256"] != sum || res.ArtifactID == "" {
			t.Fatalf("invalid metadata: %+v", res)
		}
	}
}

func TestH3PostprocessVerifiesSettledOutput(t *testing.T) {
	const data = "final mp4"
	digest := fmt.Sprintf("%x", sha256.Sum256([]byte(data)))
	input := strings.Repeat("b", 64)
	for _, endpoint := range []string{"regenerate-2k", "interpolate", "depth"} {
		for _, mode := range []string{"ok", "wrong task", "wrong input", "wrong output", "unsettled"} {
			t.Run(endpoint+"/"+mode, func(t *testing.T) {
				result := map[string]any{"input_sha256": input, "output_sha256": digest, "preview_sha256": input}
				raw := map[string]any{"video_task_id": "remote", "status": "succeeded", "worker_settled": true,
					"result": result, "artifact_id": "runtime-private"}
				switch mode {
				case "wrong task":
					raw["video_task_id"] = "other"
				case "wrong input":
					result["input_sha256"] = digest
				case "wrong output":
					result["output_sha256"] = input
				case "unsettled":
					raw["worker_settled"] = false
				}
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if strings.HasSuffix(r.URL.Path, "/content") {
						if mode == "unsettled" || mode == "wrong task" {
							t.Error("premature download")
						}
						_, _ = w.Write([]byte(data))
						return
					}
					_ = json.NewEncoder(w).Encode(raw)
				}))
				defer srv.Close()
				c := &HTTPClient{ArtifactRoot: t.TempDir(), tracked: map[string]*trackedStage{"task": {remoteID: "remote", endpoint: endpoint, sourceSHA: input, projectID: "project"}}}
				res, err := c.Poll(context.Background(), Workload{Endpoint: endpoint, URL: srv.URL}, "task", "project")
				if err != nil {
					t.Fatal(err)
				}
				if mode == "ok" {
					if res.ArtifactID == "" || res.ArtifactID == "runtime-private" || res.Output["input_sha256"] != input ||
						res.Output["output_sha256"] != digest || res.Output["media"].(map[string]any)["size"] != len(data) {
						t.Fatal(res)
					}
				} else if res.ArtifactID != "" || (mode == "unsettled" && res.Status != "collecting") || (mode != "unsettled" && res.Status != "failed") {
					t.Fatal(res)
				}
			})
		}
	}
}
