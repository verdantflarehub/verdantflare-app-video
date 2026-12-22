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
		if media["duration_seconds"] != 5.167 || media["path"] != nil || res.Output["output_sha256"] != sum || res.ArtifactID == "" {
			t.Fatalf("invalid metadata: %+v", res)
		}
	}
}
