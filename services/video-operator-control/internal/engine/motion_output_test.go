package engine

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestMotionCollectResumesSecondFileAfterRestart(t *testing.T) {
	const project = "project-a"
	const stage = "hmt-1-s1"
	const content = "rendered-video"
	const preview = "comparison-video"
	digest := func(s string) string { return fmt.Sprintf("%x", sha256.Sum256([]byte(s))) }
	contentReads, previewReads := 0, 0
	outputDigest := digest(content)
	remote := "/v1/motion-transfer/" + deterministicVideoTaskKey(stage)
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case remote:
			_ = json.NewEncoder(w).Encode(map[string]any{"status": "succeeded", "worker_settled": true, "output_sha256": outputDigest, "comparison_sha256": digest(preview)})
		case remote + "/content":
			contentReads++
			fmt.Fprint(w, content)
		case remote + "/preview":
			previewReads++
			if previewReads == 1 {
				http.Error(w, "temporarily unavailable", 503)
				return
			}
			fmt.Fprint(w, preview)
		default:
			http.NotFound(w, r)
		}
	}))
	defer worker.Close()
	root := t.TempDir()
	poll := func(project string) (StageResult, error) {
		client := &HTTPClient{ArtifactRoot: root, HTTP: worker.Client()}
		return client.Poll(context.Background(), Workload{URL: worker.URL, Endpoint: "motion-transfer", StageID: "motion_transfer"}, stage, project)
	}
	if _, err := poll(""); err == nil {
		t.Fatal("missing project accepted")
	}
	if _, err := poll(project); err == nil {
		t.Fatal("partial pair accepted")
	}
	result, err := poll(project)
	if err != nil || result.Status != "succeeded" || result.ArtifactID == "" || result.Output["comparison_artifact_id"] == result.ArtifactID {
		t.Fatal(result, err)
	}
	again, err := poll(project)
	if err != nil || result.ArtifactID != again.ArtifactID || again.Output["comparison_artifact_id"] != result.Output["comparison_artifact_id"] || contentReads != 1 || previewReads != 2 {
		t.Fatal(again, err, contentReads, previewReads)
	}
	outputDigest = digest("replacement")
	changed, err := poll(project)
	if err != nil || changed.Status != "failed" || changed.ErrorCode != "ARTIFACT_DIGEST_MISMATCH" {
		t.Fatal(changed, err)
	}
}
