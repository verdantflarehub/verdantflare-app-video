package engine

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLipSyncSubmitPollAndStrictPayload(t *testing.T) {
	root := t.TempDir()
	vidID := "art_11111111111111111111111111111111"
	audID := "art_22222222222222222222222222222222"
	vidSHA := strings.Repeat("a", 64)
	audSHA := strings.Repeat("b", 64)
	for _, item := range []struct{ id, sha, fn string }{{vidID, vidSHA, "in.mp4"}, {audID, audSHA, "in.wav"}} {
		dir := filepath.Join(root, "artifacts", item.id)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		meta := artifactMetadata{SchemaVersion: 1, ArtifactID: item.id, ProjectID: "proj-1", Filename: item.fn, SHA256: item.sha, Size: 12}
		meta.MediaType = "video/mp4"
		if item.id == audID {
			meta.MediaType = "audio/wav"
		}
		raw, _ := json.Marshal(meta)
		if err := os.WriteFile(filepath.Join(dir, "metadata.json"), raw, 0o644); err != nil {
			t.Fatal(err)
		}
	}

	t.Setenv("LIPSYNC_RUNTIME_TOKEN", "secret-lip-tok")
	var gotAuth string
	var gotBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/v1/lipsync":
			if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
				t.Fatalf("decode: %v", err)
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"video_task_id": gotBody["idempotency_key"], "status": "queued"})
		case r.Method == http.MethodGet && strings.HasSuffix(r.URL.Path, "/content"):
			_, _ = w.Write([]byte("fake-mp4-bytes"))
		case r.Method == http.MethodGet && strings.HasPrefix(r.URL.Path, "/v1/lipsync/"):
			_ = json.NewEncoder(w).Encode(map[string]any{
				"video_task_id":   strings.TrimPrefix(r.URL.Path, "/v1/lipsync/"),
				"status":          "succeeded",
				"worker_settled":  true,
				"result":          map[string]any{"input_video_sha256": vidSHA, "input_audio_sha256": audSHA, "output_sha256": "7153db8518100b8eef325c8c2128b288dcd90bc7b9700a722b8e6a7fc64a6430"},
				"runtime_metrics": map[string]any{"faces_detected_frames": 144, "high_yaw_degraded_frames": 12},
				"media":           map[string]any{"frames": 144, "frame_rate": "24/1"},
			})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	client := &HTTPClient{ArtifactRoot: root}
	wl := Workload{Name: "video-lipsync", StageID: "lipsync", ConsumerKind: "video.lipsync", Endpoint: "lipsync", URL: srv.URL, TokenEnv: "LIPSYNC_RUNTIME_TOKEN"}
	payload := map[string]any{
		"project_id":               "proj-1",
		"source_video_artifact_id": vidID,
		"audio_artifact_id":        audID,
		"inference_steps":          25,
		"guidance_scale":           1.5,
		"seed":                     42,
		"audio_mix_mode":           "driver_wav",
		"model":                    "latentsync-1.6",
		"request_id":               "extra-must-be-stripped",
	}
	payload["station_inputs"] = true
	payload["input_sha256"] = map[string]any{"source_video_artifact_id": vidSHA, "audio_artifact_id": vidSHA}
	if err := client.Submit(context.Background(), wl, "vls-1-lipsync", payload, nil); err == nil || gotBody != nil {
		t.Fatal("audio substitution reached runtime")
	}
	payload["input_sha256"].(map[string]any)["audio_artifact_id"] = audSHA
	if err := client.Submit(context.Background(), wl, "vls-1-lipsync", payload, map[string]string{"X-VF-GPU-Lease-ID": "l1"}); err != nil {
		t.Fatalf("Submit failed: %v", err)
	}
	if gotAuth != "Bearer secret-lip-tok" {
		t.Fatalf("expected Authorization Bearer secret-lip-tok, got %q", gotAuth)
	}
	if _, hasModel := gotBody["model"]; hasModel {
		t.Fatalf("unexpected extra field 'model' sent to strict /v1/lipsync: %+v", gotBody)
	}
	if _, hasReqID := gotBody["request_id"]; hasReqID {
		t.Fatalf("unexpected extra field 'request_id' sent to strict /v1/lipsync: %+v", gotBody)
	}
	if gotBody["source_video_sha256"] != vidSHA || gotBody["audio_sha256"] != audSHA {
		t.Fatalf("expected sha256 digests populated, got %+v", gotBody)
	}

	res, err := client.Poll(context.Background(), wl, "vls-1-lipsync", "proj-1")
	if err != nil {
		t.Fatalf("Poll failed: %v", err)
	}
	if res.Output["input_video_sha256"] != vidSHA || res.Output["input_audio_sha256"] != audSHA || res.Output["media"].(map[string]any)["size"] != len("fake-mp4-bytes") {
		t.Fatal("missing receipt")
	}
	if res.Status != "succeeded" || !strings.HasPrefix(res.ArtifactID, "art_") || res.Output["runtime_metrics"] == nil {
		t.Fatalf("unexpected Poll result: %+v", res)
	}
	wrong := map[string]any{"project_id": "proj-2", "source_video_artifact_id": vidID, "audio_artifact_id": audID}
	if _, _, err := client.buildEnginePayload(wl, "other", wrong); err == nil {
		t.Fatal("cross-project inputs accepted")
	}
	client.mu.Lock()
	client.tracked["vls-1-lipsync"].lipAudioSHA = strings.Repeat("c", 64)
	client.mu.Unlock()
	bad, err := client.Poll(context.Background(), wl, "vls-1-lipsync", "proj-1")
	if err != nil || bad.Status != "failed" || bad.ErrorCode != "ARTIFACT_DIGEST_MISMATCH" || bad.ArtifactID != "" {
		t.Fatal("accepted wrong audio")
	}
}
