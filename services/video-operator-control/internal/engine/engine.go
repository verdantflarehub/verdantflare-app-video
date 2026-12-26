// Package engine describes the heavy GPU workloads an operator owns and the
// HTTP adapter that drives the existing Python inference services.
package engine

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/lease"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/tela"
)

// Workload is one heavy Deployment inside an operator's resource scope.
type Workload struct {
	Name         string `json:"name"`
	DisplayName  string `json:"displayName"`
	StageID      string `json:"stageId"`
	ConsumerKind string `json:"consumerKind"`
	ReclaimMode  string `json:"reclaimMode"`
	// Endpoint is the engine REST path segment, e.g. "videos", "regenerate-2k".
	Endpoint string `json:"endpoint"`
	URL      string `json:"-"`
	// TokenEnv names the env var holding the engine bearer token (FastH3, Singularity).
	TokenEnv string `json:"-"`
	// RequireLeasedGPU waits for the pinned Pod during a card change.
	RequireLeasedGPU bool `json:"-"`
	// Resident workloads keep one replica. They are never idle-reaped.
	Resident bool `json:"resident"`
	// ColdStandby workloads stay at zero and are only warmed when explicitly routed.
	ColdStandby bool `json:"coldStandby"`
	// IdleScaleToZero enables the operator-owned idle reaper.
	IdleScaleToZero bool `json:"idleScaleToZero"`
	IdleSeconds     int  `json:"idleSeconds"`
	// ExclusiveGroup marks workloads that cannot be warm at the same time on one
	// card (FastH3 and Singularity share the H3 generation slot).
	ExclusiveGroup string `json:"exclusiveGroup,omitempty"`
}

// Identity is the runtime identity an engine reports on /health.
type Identity struct {
	ModelError      string   `json:"-"`
	Ready           bool     `json:"ready"`
	PodUID          string   `json:"pod_uid"`
	ContainerID     string   `json:"container_id"`
	BootID          string   `json:"boot_id"`
	VisibleGPUUUIDs []string `json:"visible_gpu_uuids"`
}

// StageResult is the engine view of one submitted stage task.
type StageResult struct {
	Status         string         `json:"status"`
	ArtifactID     string         `json:"artifact_id,omitempty"`
	Output         map[string]any `json:"output,omitempty"`
	WorkerSettled  bool           `json:"worker_settled"`
	ErrorCode      string         `json:"error_code,omitempty"`
	ErrorMessage   string         `json:"error_message,omitempty"`
	ErrorStage     string         `json:"error_stage,omitempty"`
	ErrorRetryable *bool          `json:"error_retryable,omitempty"`
}

// Terminal reports whether the stage has finished.
func (r StageResult) Terminal() bool {
	switch r.Status {
	case "succeeded", "completed", "failed", "cancelled", "canceled":
		return true
	}
	return false
}

// Client drives one engine.
type Client interface {
	Health(ctx context.Context, w Workload) (Identity, error)
	Submit(ctx context.Context, w Workload, taskID string, payload map[string]any, grant map[string]string) error
	Poll(ctx context.Context, w Workload, taskID, projectID string) (StageResult, error)
	ReclaimProof(ctx context.Context, w Workload, l lease.Lease) (map[string]any, int64, error)
}

type trackedStage struct {
	swapRequest              [32]byte
	sourceSHA                string
	lipVideoSHA, lipAudioSHA string
	remoteID                 string
	projectID                string
	endpoint                 string
	reclaimProof             map[string]any
	gpuEpoch                 int64
}

// HTTPClient is the production adapter for the Python engines.
type HTTPClient struct {
	HTTP             *http.Client
	ArtifactRoot     string
	ReferenceBaseURL string
	SchedulerToken   string

	mu      sync.Mutex
	tracked map[string]*trackedStage
	proofs  map[string]trackedStage
}

func (c *HTTPClient) hc() *http.Client {
	if c.HTTP != nil {
		return c.HTTP
	}
	return &http.Client{Timeout: 60 * time.Second}
}

func (c *HTTPClient) artifactRoot() string {
	if strings.TrimSpace(c.ArtifactRoot) != "" {
		return strings.TrimSpace(c.ArtifactRoot)
	}
	if v := strings.TrimSpace(os.Getenv("VIDEO_ARTIFACT_ROOT")); v != "" {
		return v
	}
	return "/data/projects/video"
}

func (c *HTTPClient) referenceBaseURL() string {
	if strings.TrimSpace(c.ReferenceBaseURL) != "" {
		return strings.TrimRight(strings.TrimSpace(c.ReferenceBaseURL), "/")
	}
	if v := strings.TrimSpace(os.Getenv("VIDEO_REFERENCE_BASE_URL")); v != "" {
		return strings.TrimRight(v, "/")
	}
	return "http://video-mcp-server.verdantflare-app.svc.cluster.local:8000"
}

func auth(w Workload, extra map[string]string) map[string]string {
	h := map[string]string{}
	for k, v := range extra {
		h[k] = v
	}
	if w.TokenEnv != "" {
		if tok := strings.TrimSpace(os.Getenv(w.TokenEnv)); tok != "" {
			h["Authorization"] = "Bearer " + tok
		}
	}
	return h
}

func (c *HTTPClient) call(ctx context.Context, method, url string, body any, headers map[string]string, out any) error {
	var rdr io.Reader
	if body != nil {
		raw, err := json.Marshal(body)
		if err != nil {
			return err
		}
		rdr = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, method, url, rdr)
	if err != nil {
		return err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := c.hc().Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode >= 400 {
		return fmt.Errorf("engine %s %s: HTTP %d (%s)", method, url, resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	if out != nil {
		return json.Unmarshal(raw, out)
	}
	return nil
}

func (c *HTTPClient) Health(ctx context.Context, w Workload) (Identity, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(w.URL, "/")+"/health", nil)
	if err != nil {
		return Identity{}, err
	}
	for k, v := range auth(w, nil) {
		req.Header.Set(k, v)
	}
	resp, err := c.hc().Do(req)
	if err != nil {
		return Identity{}, err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	var body struct {
		ModelError string   `json:"model_error"`
		Code       string   `json:"code"`
		Detail     any      `json:"detail"`
		Ready      *bool    `json:"ready"`
		Status     string   `json:"status"`
		Identity   Identity `json:"runtime_identity"`
	}
	_ = json.Unmarshal(raw, &body)
	extractModelErr := func() string {
		if body.ModelError != "" {
			return body.ModelError
		}
		if body.Code != "" {
			return body.Code
		}
		if m, ok := body.Detail.(map[string]any); ok {
			if code := asStr(m["code"]); code != "" {
				return code
			}
		} else if s, ok := body.Detail.(string); ok && s != "" {
			return s
		}
		return ""
	}
	if resp.StatusCode >= 400 {
		if me := extractModelErr(); isFatalWeightError(me) {
			return Identity{Ready: false, ModelError: me}, nil
		}
		return Identity{}, fmt.Errorf("engine GET %s/health: HTTP %d (%s)", strings.TrimRight(w.URL, "/"), resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	if body.Ready != nil {
		body.Identity.Ready = *body.Ready
	} else {
		body.Identity.Ready = strings.EqualFold(body.Status, "ok") || body.Identity.PodUID != ""
	}
	if me := extractModelErr(); me != "" && (w.StageID == "motion_transfer" || isFatalWeightError(me)) {
		body.Identity.ModelError = me
	}
	return body.Identity, nil
}

func isFatalWeightError(code string) bool {
	switch code {
	case "MODEL_WEIGHTS_MISSING", "MODEL_DIGEST_MISMATCH", "RECIPE_NOT_READY":
		return true
	}
	return strings.HasPrefix(code, "weight_missing:") ||
		strings.HasPrefix(code, "weight_revision_invalid:") ||
		strings.HasPrefix(code, "weight_index_invalid:")
}

func deterministicVideoTaskKey(stageTask string) string {
	sum := sha256.Sum256([]byte(stageTask))
	return "video_task_" + hex.EncodeToString(sum[:])[:32]
}

type artifactMetadata struct {
	SchemaVersion int    `json:"schema_version"`
	ArtifactID    string `json:"artifact_id"`
	ProjectID     string `json:"project_id"`
	Operation     string `json:"operation"`
	Filename      string `json:"filename"`
	MediaType     string `json:"media_type"`
	Size          int    `json:"size"`
	SHA256        string `json:"sha256"`
	CreatedAt     string `json:"created_at"`
}

func (c *HTTPClient) readArtifactMeta(artifactID string) (artifactMetadata, error) {
	metaPath := filepath.Join(c.artifactRoot(), "artifacts", artifactID, "metadata.json")
	raw, err := os.ReadFile(metaPath)
	if err != nil {
		return artifactMetadata{}, fmt.Errorf("artifact %s not found in %s: %w", artifactID, c.artifactRoot(), err)
	}
	var m artifactMetadata
	if err := json.Unmarshal(raw, &m); err != nil {
		return artifactMetadata{}, err
	}
	return m, nil
}

func (c *HTTPClient) saveArtifactBytes(projectID, operation, filename, mediaType string, data []byte) (artifactMetadata, error) {
	var rnd [16]byte
	_, _ = rand.Read(rnd[:])
	artID := "art_" + hex.EncodeToString(rnd[:])
	sum := sha256.Sum256(data)
	shaHex := hex.EncodeToString(sum[:])
	if strings.TrimSpace(projectID) == "" {
		projectID = "default"
	}
	artifactsDir := filepath.Join(c.artifactRoot(), "artifacts")
	if err := os.MkdirAll(artifactsDir, 0o755); err != nil {
		return artifactMetadata{}, err
	}
	tmpDir, err := os.MkdirTemp(artifactsDir, ".pending-")
	if err != nil {
		return artifactMetadata{}, err
	}
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.RemoveAll(tmpDir)
		}
	}()
	if err := os.WriteFile(filepath.Join(tmpDir, filename), data, 0o644); err != nil {
		return artifactMetadata{}, err
	}
	rec := artifactMetadata{
		SchemaVersion: 1,
		ArtifactID:    artID,
		ProjectID:     projectID,
		Operation:     operation,
		Filename:      filename,
		MediaType:     mediaType,
		Size:          len(data),
		SHA256:        shaHex,
		CreatedAt:     time.Now().UTC().Format(time.RFC3339),
	}
	metaBytes, _ := json.MarshalIndent(rec, "", "  ")
	metaBytes = append(metaBytes, '\n')
	if err := os.WriteFile(filepath.Join(tmpDir, "metadata.json"), metaBytes, 0o644); err != nil {
		return artifactMetadata{}, err
	}
	finalDir := filepath.Join(artifactsDir, artID)
	if err := os.Rename(tmpDir, finalDir); err != nil {
		return artifactMetadata{}, err
	}
	cleanup = false
	return rec, nil
}

func (c *HTTPClient) ensureDefaultReferenceImage(projectID string) (artifactMetadata, error) {
	img := image.NewRGBA(image.Rect(0, 0, 768, 432))
	for y := 0; y < 432; y++ {
		for x := 0; x < 768; x++ {
			img.SetRGBA(x, y, color.RGBA{R: uint8(32 + (x*96)/768), G: uint8(48 + (y*96)/432), B: 88, A: 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return artifactMetadata{}, err
	}
	return c.saveArtifactBytes(projectID, "videoh3.reference", "reference.png", "image/png", buf.Bytes())
}

func asInt(v any, def int) int {
	switch n := v.(type) {
	case int:
		return n
	case float64:
		return int(n)
	case int64:
		return int(n)
	}
	return def
}

func asStr(v any) string {
	if s, ok := v.(string); ok {
		return strings.TrimSpace(s)
	}
	return ""
}

func (c *HTTPClient) buildEnginePayload(w Workload, engineKey string, payload map[string]any) (map[string]any, string, error) {
	proj := asStr(payload["project_id"])
	switch w.Endpoint {
	case "tela":
		if proj == "" {
			return nil, "", errors.New("project ID required for Tela")
		}
		admitted, ok := payload["input_sha256"].(map[string]any)
		if !ok {
			return nil, "", errors.New("missing input digest inventory")
		}
		body := map[string]any{"project_id": proj, "idempotency_key": engineKey, "input_sha256": admitted}
		for _, k := range []string{"mode", "version", "weights", "seed", "prompt", "width", "height", "seconds", "frames", "denoise", "window_frames", "example", "dataset", "recipe", "rightsRef"} {
			if v, present := payload[k]; present {
				body[k] = v
			}
		}
		for field, kind := range tela.InputKinds() {
			id, exists := payload[field]
			if !exists {
				continue
			}
			hash, err := c.verifyDigest(proj, asStr(id), kind, admittedTelaInput)
			if err != nil {
				return nil, "", err
			}
			if hash != admitted[field] {
				return nil, "", fmt.Errorf("INVALID_ARGUMENT: %s content changed after admission", field)
			}
			body[field] = id
		}
		return body, proj, nil
	case "motion-transfer":
		if proj == "" {
			return nil, "", fmt.Errorf("project ID required for motion transfer")
		}
		body := map[string]any{"idempotency_key": engineKey, "project_id": proj}
		for _, field := range []string{"prompt", "seed", "audio_mode", "quality_preset", "environment_mode"} {
			body[field] = payload[field]
		}
		admitted, _ := payload["input_sha256"].(map[string]any)
		digests := map[string]string{}
		for _, ref := range []struct{ field, kind string }{{"source_artifact_id", "video"}, {"character_image_artifact_id", "image"}, {"outfit_image_artifact_id", "image"}, {"environment_image_artifact_id", "image"}} {
			id := asStr(payload[ref.field])
			if (ref.field == "environment_image_artifact_id" || ref.field == "outfit_image_artifact_id") && id == "" {
				continue
			}
			verify := c.VerifyInputDigest
			if payload["station_inputs"] == true {
				verify = c.VerifyTelaCache
			}
			digest, err := verify(proj, id, ref.kind)
			if err != nil {
				return nil, "", err
			}
			if admitted[ref.field] != digest {
				return nil, "", fmt.Errorf("INVALID_ARGUMENT: %s content changed after admission", ref.field)
			}
			body[ref.field] = id
			digests[ref.field] = digest
		}
		body["input_sha256"] = digests
		return body, proj, nil
	case "videos":
		secs := asInt(payload["duration_seconds"], 5)
		if value, ok := payload["continuation_prompt"]; ok {
			prompt, valid := value.(string)
			if w.Name != "video-minimax-h3-fasth3" || secs != 10 || !valid || strings.TrimSpace(prompt) == "" ||
				payload["image_guides"] != nil || asStr(payload["image_guidance"]) == "first_frame" {
				return nil, "", fmt.Errorf("INVALID_ARGUMENT: invalid continuation request")
			}
		}
		if secs < 4 {
			secs = 4
		} else if secs > 15 {
			secs = 15
		}
		ratio := asStr(payload["aspect_ratio"])
		if ratio == "" {
			ratio = "16:9"
		}
		qp := asStr(payload["quality_profile"])
		steps := 8
		if w.Name == "video-minimax-h3-singularity" {
			if qp == "" {
				qp = "du-0"
			}
			steps = 4
		} else {
			if qp == "" {
				qp = "fasth3-nvfp4"
			}
			steps = 8
		}
		var conditions []map[string]any
		refBase := c.referenceBaseURL()
		if refs, ok := payload["references"].(map[string]any); ok {
			for _, pair := range []struct{ key, typ string }{{"images", "image"}, {"videos", "video"}, {"audios", "audio"}} {
				rawList, ok := refs[pair.key].([]any)
				if !ok {
					continue
				}
				for _, elem := range rawList {
					m, ok := elem.(map[string]any)
					if !ok {
						continue
					}
					artID := asStr(m["artifact_id"])
					if artID == "" {
						continue
					}
					meta, err := c.readArtifactMeta(artID)
					if err != nil {
						return nil, "", err
					}
					conditions = append(conditions, map[string]any{
						"type":   pair.typ,
						"role":   "reference",
						"uri":    refBase + "/runtime-artifacts/" + artID + "/content",
						"size":   meta.Size,
						"sha256": meta.SHA256,
					})
				}
			}
		}
		if len(conditions) == 0 {
			synth, err := c.ensureDefaultReferenceImage(proj)
			if err != nil {
				return nil, "", err
			}
			conditions = append(conditions, map[string]any{
				"type":   "image",
				"role":   "reference",
				"uri":    refBase + "/runtime-artifacts/" + synth.ArtifactID + "/content",
				"size":   synth.Size,
				"sha256": synth.SHA256,
			})
		}
		out := map[string]any{
			"idempotency_key":        engineKey,
			"model":                  "MiniMaxAI/MiniMax-H3",
			"task":                   "ref2va",
			"prompt":                 asStr(payload["prompt"]),
			"seconds":                secs,
			"conditions":             conditions,
			"target":                 map[string]any{"short_edge": 768, "aspect_ratio": ratio, "duration_seconds": secs},
			"num_outputs_per_prompt": 1,
			"num_inference_steps":    steps,
			"flow_shift":             12.0,
			"audio_flow_shift":       3.0,
			"seed":                   asInt(payload["seed"], 7),
			"quality_profile":        qp,
		}
		for _, k := range []string{"image_guidance", "audio_guidance", "image_guides", "continuation_prompt"} {
			if v, ok := payload[k]; ok && v != nil {
				out[k] = v
			}
		}
		if expected, ok := payload["shot_delivery_sha256"]; ok {
			if err := checkEngineShot(expected, out, w.Name, refBase); err != nil {
				return nil, "", err
			}
		}
		return out, proj, nil

	case "regenerate-2k":
		srcArt := asStr(payload["source_artifact_id"])
		meta, err := c.readArtifactMeta(srcArt)
		if err != nil {
			return nil, "", err
		}
		grid := asStr(payload["grid_mode"])
		if grid == "" {
			grid = "budget_1440p"
		}
		return map[string]any{
			"project_id":         proj,
			"idempotency_key":    engineKey,
			"source_artifact_id": srcArt,
			"source_sha256":      meta.SHA256,
			"profile":            "open_h3_2k_ic",
			"grid_mode":          grid,
			"prompt":             asStr(payload["prompt"]),
			"seed":               asInt(payload["seed"], 7),
		}, proj, nil

	case "interpolate":
		srcArt := asStr(payload["source_artifact_id"])
		meta, err := c.readArtifactMeta(srcArt)
		if err != nil {
			return nil, "", err
		}
		return map[string]any{
			"project_id":         proj,
			"idempotency_key":    engineKey,
			"source_artifact_id": srcArt,
			"source_sha256":      meta.SHA256,
			"backend":            "rife",
			"target_fps_num":     asInt(payload["target_fps_num"], 48),
			"target_fps_den":     asInt(payload["target_fps_den"], 1),
		}, proj, nil

	case "depth":
		srcArt := asStr(payload["source_artifact_id"])
		meta, err := c.readArtifactMeta(srcArt)
		if err != nil {
			return nil, "", err
		}
		return map[string]any{
			"project_id":         proj,
			"idempotency_key":    engineKey,
			"source_artifact_id": srcArt,
			"source_sha256":      meta.SHA256,
			"model":              "video-depth-anything",
			"output_format":      "mp4",
		}, proj, nil

	case "character-swap":
		if proj == "" {
			return nil, "", errors.New("project ID required for character swap")
		}
		body := map[string]any{"project_id": proj, "idempotency_key": engineKey}
		for _, field := range []string{"prompt", "seed", "seed_mode", "character_lora_version", "lora_strength", "turbo_variant", "resolution_preset"} {
			if value, ok := payload[field]; ok {
				body[field] = value
			}
		}
		hashes, _ := payload["input_sha256"].(map[string]any)
		verify := c.VerifyInputDigest
		fixed := payload["station_inputs"] == true
		if fixed {
			verify = c.VerifyTelaCache
		}
		for role, kind := range map[string]string{"source": "video", "character_image": "image"} {
			field := role + "_artifact_id"
			id := asStr(payload[field])
			digest, err := verify(proj, id, kind)
			if err != nil || fixed && hashes[field] != digest {
				return nil, "", errors.New("invalid character swap input")
			}
			body[field] = id
			body[role+"_sha256"] = digest
		}
		return body, proj, nil
	case "lipsync":
		if proj == "" {
			return nil, "", errors.New("project ID required for lipsync")
		}
		srcVid := asStr(payload["source_video_artifact_id"])
		vidMeta, err := c.readArtifactMeta(srcVid)
		if err != nil {
			return nil, "", err
		}
		audioArt := asStr(payload["audio_artifact_id"])
		audMeta, err := c.readArtifactMeta(audioArt)
		if err != nil {
			return nil, "", err
		}
		if vidMeta.ProjectID != proj || audMeta.ProjectID != proj || vidMeta.ArtifactID != srcVid || audMeta.ArtifactID != audioArt ||
			vidMeta.MediaType != "video/mp4" || audMeta.MediaType != "audio/wav" || len(vidMeta.SHA256) != 64 || len(audMeta.SHA256) != 64 {
			return nil, "", errors.New("invalid lip sync source")
		}
		if payload["station_inputs"] == true {
			admitted, _ := payload["input_sha256"].(map[string]any)
			if len(admitted) != 2 || admitted["source_video_artifact_id"] != vidMeta.SHA256 || admitted["audio_artifact_id"] != audMeta.SHA256 {
				return nil, "", errors.New("lip sync input changed after admission")
			}
		}
		guidance := 1.5
		switch g := payload["guidance_scale"].(type) {
		case float64:
			guidance = g
		case int:
			guidance = float64(g)
		}
		mix := asStr(payload["audio_mix_mode"])
		if mix == "" {
			mix = "driver_wav"
		}
		return map[string]any{
			"project_id":               proj,
			"idempotency_key":          engineKey,
			"source_video_artifact_id": srcVid,
			"source_video_sha256":      vidMeta.SHA256,
			"audio_artifact_id":        audioArt,
			"audio_sha256":             audMeta.SHA256,
			"inference_steps":          asInt(payload["inference_steps"], 20),
			"guidance_scale":           guidance,
			"seed":                     asInt(payload["seed"], 1247),
			"audio_mix_mode":           mix,
		}, proj, nil

	default:
		p := map[string]any{}
		for k, v := range payload {
			p[k] = v
		}
		p["idempotency_key"] = engineKey
		if srcArt := asStr(p["source_artifact_id"]); srcArt != "" && asStr(p["source_sha256"]) == "" {
			if meta, err := c.readArtifactMeta(srcArt); err == nil {
				p["source_sha256"] = meta.SHA256
			}
		}
		if srcVid := asStr(p["source_video_artifact_id"]); srcVid != "" && asStr(p["source_video_sha256"]) == "" {
			if meta, err := c.readArtifactMeta(srcVid); err == nil {
				p["source_video_sha256"] = meta.SHA256
			}
		}
		return p, proj, nil
	}
}

func (c *HTTPClient) Submit(ctx context.Context, w Workload, taskID string, payload map[string]any, grant map[string]string) error {
	if w.Endpoint == "tela" {
		if auth(w, nil)["Authorization"] == "" || grant["X-GPU-Holder-App-Id"] != "tela" || grant["X-VF-GPU-Lease-ID"] == "" || grant["X-VF-GPU-Fencing-Token"] == "" {
			return errors.New("missing Tela service credential or GPU grant")
		}
	}
	engineKey := deterministicVideoTaskKey(taskID)
	body, proj, err := c.buildEnginePayload(w, engineKey, payload)
	if err != nil {
		return err
	}
	var resp map[string]any
	if err := c.call(ctx, http.MethodPost, strings.TrimRight(w.URL, "/")+"/v1/"+w.Endpoint, body, auth(w, grant), &resp); err != nil {
		return err
	}
	remoteID := engineKey
	if id := asStr(resp["id"]); id != "" {
		remoteID = id
	} else if vid := asStr(resp["video_task_id"]); vid != "" {
		remoteID = vid
	}
	c.mu.Lock()
	if c.tracked == nil {
		c.tracked = map[string]*trackedStage{}
	}
	c.tracked[taskID] = &trackedStage{remoteID: remoteID, projectID: proj, endpoint: w.Endpoint, sourceSHA: asStr(body["source_sha256"]), lipVideoSHA: asStr(body["source_video_sha256"]), lipAudioSHA: asStr(body["audio_sha256"])}
	if w.Endpoint == "character-swap" {
		canonical, _ := json.Marshal(body)
		c.tracked[taskID].swapRequest = sha256.Sum256(canonical)
	}
	c.mu.Unlock()
	return nil
}

func (c *HTTPClient) downloadContent(ctx context.Context, w Workload, remoteID string) ([]byte, error) {
	u := strings.TrimRight(w.URL, "/") + "/v1/" + w.Endpoint + "/" + remoteID + "/content"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	for k, v := range auth(w, nil) {
		req.Header.Set(k, v)
	}
	resp, err := c.hc().Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return nil, fmt.Errorf("download %s: HTTP %d (%s)", u, resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	return io.ReadAll(io.LimitReader(resp.Body, 512<<20))
}

// Cancel requests termination of an active stage. Poll confirms settlement.
func (c *HTTPClient) Cancel(ctx context.Context, w Workload, stageTask string) error {
	remoteID := deterministicVideoTaskKey(stageTask)
	c.mu.Lock()
	if tr := c.tracked[stageTask]; tr != nil {
		remoteID = tr.remoteID
	}
	c.mu.Unlock()
	var response map[string]any
	if w.StageID == "motion_transfer" || w.Endpoint == "tela" {
		return c.call(ctx, http.MethodPost, strings.TrimRight(w.URL, "/")+"/v1/"+w.Endpoint+"/"+url.PathEscape(remoteID)+"/cancel", nil, auth(w, nil), &response)
	}
	if w.Endpoint == "videos" || w.Endpoint == "lipsync" {
		return c.call(ctx, http.MethodDelete, strings.TrimRight(w.URL, "/")+"/v1/"+w.Endpoint+"/"+url.PathEscape(remoteID), nil, auth(w, nil), &response)
	}
	return fmt.Errorf("cancel unsupported for %s", w.StageID)
}

func (c *HTTPClient) Poll(ctx context.Context, w Workload, taskID, projectID string) (StageResult, error) {
	c.mu.Lock()
	tr := c.tracked[taskID]
	c.mu.Unlock()
	remoteID := deterministicVideoTaskKey(taskID)
	proj := projectID
	if strings.TrimSpace(proj) == "" {
		return StageResult{}, fmt.Errorf("project ID required to poll stage")
	}
	if tr != nil {
		remoteID = tr.remoteID
		if tr.projectID != "" && tr.projectID != projectID {
			return StageResult{}, fmt.Errorf("stage project mismatch")
		}
	}
	var raw map[string]any
	if err := c.call(ctx, http.MethodGet, strings.TrimRight(w.URL, "/")+"/v1/"+w.Endpoint+"/"+remoteID, nil, auth(w, nil), &raw); err != nil {
		return StageResult{}, err
	}
	st := strings.ToLower(asStr(raw["status"]))
	if st == "completed" {
		st = "succeeded"
	}
	settled, _ := raw["worker_settled"].(bool)
	var errCode, errMsg, errStage string
	var errRetryable *bool
	if eObj, ok := raw["error"].(map[string]any); ok {
		errCode = asStr(eObj["code"])
		errMsg = asStr(eObj["message"])
		errStage = asStr(eObj["stage"])
		if r, ok := eObj["retryable"].(bool); ok {
			errRetryable = &r
		}
	} else if eStr := asStr(raw["error"]); eStr != "" {
		errCode = eStr
	}
	if w.Endpoint == "tela" && (asStr(raw["project_id"]) != proj || asStr(raw["id"]) != remoteID) {
		return StageResult{}, errors.New("Tela result identity mismatch")
	}
	if proof, ok := raw["reclaim_proof"].(map[string]any); ok {
		var epoch int64
		if ep, ok := raw["gpu_epoch"].(float64); ok {
			epoch = int64(ep)
		}
		c.mu.Lock()
		if c.proofs == nil {
			c.proofs = map[string]trackedStage{}
		}
		c.proofs[w.Name] = trackedStage{reclaimProof: proof, gpuEpoch: epoch}
		c.mu.Unlock()
	}
	res := StageResult{
		Status:         st,
		ArtifactID:     asStr(raw["artifact_id"]),
		WorkerSettled:  settled || st == "succeeded" || st == "failed" || st == "cancelled",
		ErrorCode:      errCode,
		ErrorMessage:   errMsg,
		ErrorStage:     errStage,
		ErrorRetryable: errRetryable,
	}
	if w.Endpoint == "tela" {
		res.ArtifactID = ""
		res.Output = map[string]any{"execution": raw["execution"]}
		res.WorkerSettled = settled
		if res.Terminal() && !settled {
			return StageResult{Status: "collecting"}, nil
		}
		if st == "succeeded" {
			saved, err := c.collectMotionFile(ctx, w, proj, taskID, remoteID, "output", "content", asStr(raw["output_sha256"]))
			if errors.Is(err, errMotionDigest) {
				return StageResult{Status: "failed", WorkerSettled: true, ErrorCode: "ARTIFACT_DIGEST_MISMATCH"}, nil
			}
			if err != nil {
				return StageResult{}, err
			}
			res.ArtifactID = saved.ArtifactID
			res.Output = map[string]any{"output_artifact_id": saved.ArtifactID, "output_sha256": saved.SHA256, "execution": raw["execution"]}
		}
		return res, nil
	}
	if w.StageID == "motion_transfer" || w.Endpoint == "character-swap" {
		res.WorkerSettled = settled
		if st == "succeeded" {
			if !settled {
				return StageResult{Status: "collecting"}, nil
			}
			for _, key := range []string{"id", "video_task_id"} {
				if id := asStr(raw[key]); id != "" && id != remoteID {
					return StageResult{Status: "failed", WorkerSettled: true, ErrorCode: "ARTIFACT_IDENTITY_MISMATCH"}, nil
				}
			}
			if w.Endpoint == "character-swap" {
				result, _ := raw["result"].(map[string]any)
				params, _ := result["parameters"].(map[string]any)
				canonical, _ := json.Marshal(params)
				video, image := asStr(params["source_sha256"]), asStr(params["character_image_sha256"])
				if asStr(raw["video_task_id"]) != remoteID || params["project_id"] != proj ||
					params["idempotency_key"] != deterministicVideoTaskKey(taskID) || len(video) != 64 || len(image) != 64 ||
					result["input_sha256"] != video || tr != nil && (tr.endpoint != w.Endpoint || tr.swapRequest != sha256.Sum256(canonical)) {
					return StageResult{Status: "failed", WorkerSettled: true, ErrorCode: "ARTIFACT_IDENTITY_MISMATCH"}, nil
				}
				raw["output_sha256"] = result["output_sha256"]
				raw["comparison_sha256"] = result["preview_sha256"]
				res.Output = map[string]any{"input_sha256": map[string]any{"source_artifact_id": video, "character_image_artifact_id": image}}
			}
			for _, file := range []struct{ role, endpoint string }{{"output", "content"}, {"comparison", "preview"}} {
				saved, err := c.collectMotionFile(ctx, w, proj, taskID, remoteID, file.role, file.endpoint, asStr(raw[file.role+"_sha256"]))
				if errors.Is(err, errMotionDigest) {
					return StageResult{Status: "failed", WorkerSettled: true, ErrorCode: "ARTIFACT_DIGEST_MISMATCH"}, nil
				}
				if err != nil {
					return StageResult{}, err
				}
				if res.Output == nil {
					res.Output = map[string]any{}
				}
				res.Output[file.role+"_artifact_id"] = saved.ArtifactID
				res.Output[file.role+"_sha256"] = saved.SHA256
				res.Output[file.role+"_size"] = saved.Size
				if file.role == "output" {
					res.ArtifactID = saved.ArtifactID
				}
			}
		}
		return res, nil
	}
	post := w.Endpoint == "interpolate" || w.Endpoint == "regenerate-2k" || w.Endpoint == "depth"
	if (post || w.Endpoint == "lipsync") && st == "succeeded" {
		if asStr(raw["video_task_id"]) != remoteID {
			return StageResult{Status: "failed", WorkerSettled: settled, ErrorCode: "ARTIFACT_IDENTITY_MISMATCH"}, nil
		}
		if !settled {
			return StageResult{Status: "collecting"}, nil
		}
		// A runtime-local identifier is not a collected operator artifact.
		res.ArtifactID = ""
	}
	if st == "succeeded" && res.ArtifactID == "" {
		mp4, dlErr := c.downloadContent(ctx, w, remoteID)
		if dlErr != nil {
			return StageResult{Status: "failed", WorkerSettled: true, ErrorCode: "CONTENT_DOWNLOAD_FAILED"}, nil
		}
		opPrefix := "videoh3."
		if post {
			result, _ := raw["result"].(map[string]any)
			sum := sha256.Sum256(mp4)
			actual := hex.EncodeToString(sum[:])
			input := asStr(result["input_sha256"])
			if len(mp4) == 0 || asStr(result["output_sha256"]) != actual || len(input) != 64 ||
				(tr != nil && (tr.endpoint != w.Endpoint || tr.sourceSHA != input)) {
				return StageResult{Status: "failed", WorkerSettled: true, ErrorCode: "ARTIFACT_DIGEST_MISMATCH"}, nil
			}
			res.Output = map[string]any{"input_sha256": input, "output_sha256": actual,
				"media": map[string]any{"sha256": actual, "size": len(mp4)}}
		}
		if w.Endpoint == "videos" {
			// The generation runtime reports the muxed file under result,
			// not at the outer task level. Never substitute the requested length.
			result, _ := raw["result"].(map[string]any)
			media, _ := result["media"].(map[string]any)
			sum := sha256.Sum256(mp4)
			actual := hex.EncodeToString(sum[:])
			if id := asStr(raw["id"]); id != "" && id != remoteID {
				return StageResult{Status: "failed", WorkerSettled: true, ErrorCode: "ARTIFACT_IDENTITY_MISMATCH"}, nil
			}
			for _, claimed := range []any{result["content_sha256"], media["sha256"]} {
				if claimed != nil && asStr(claimed) != actual {
					return StageResult{Status: "failed", WorkerSettled: true, ErrorCode: "ARTIFACT_DIGEST_MISMATCH"}, nil
				}
			}
			if asStr(result["content_sha256"]) == actual {
				verified := map[string]any{"sha256": actual, "size": len(mp4)}
				for _, key := range []string{"duration_seconds", "video_duration_seconds", "frames", "width", "height"} {
					if v, ok := media[key].(float64); ok && v > 0 {
						verified[key] = v
					}
				}
				res.Output = map[string]any{"media": verified, "output_sha256": actual}
			}
		}
		if w.Endpoint == "lipsync" {
			result, _ := raw["result"].(map[string]any)
			video, audio := asStr(result["input_video_sha256"]), asStr(result["input_audio_sha256"])
			sum := sha256.Sum256(mp4)
			if len(mp4) == 0 || asStr(result["output_sha256"]) != hex.EncodeToString(sum[:]) || len(video) != 64 || len(audio) != 64 ||
				(tr != nil && (tr.endpoint != w.Endpoint || tr.lipVideoSHA != video || tr.lipAudioSHA != audio)) {
				return StageResult{Status: "failed", WorkerSettled: true, ErrorCode: "ARTIFACT_DIGEST_MISMATCH"}, nil
			}
			res.Output = map[string]any{"input_video_sha256": video, "input_audio_sha256": audio}
			opPrefix = "videolipsync."
		}
		saved, sErr := c.saveArtifactBytes(proj, opPrefix+w.StageID, remoteID+".mp4", "video/mp4", mp4)
		if sErr != nil {
			return StageResult{Status: "failed", WorkerSettled: true, ErrorCode: "ARTIFACT_STORE_WRITE_FAILED"}, nil
		}
		res.ArtifactID = saved.ArtifactID
		if w.Endpoint == "lipsync" {
			res.Output["output_sha256"] = saved.SHA256
			res.Output["media"] = map[string]any{"size": saved.Size, "sha256": saved.SHA256}
			if rm, ok := raw["runtime_metrics"]; ok && rm != nil {
				res.Output["runtime_metrics"] = rm
			}

		}
	}
	return res, nil
}

func (c *HTTPClient) ReclaimProof(ctx context.Context, w Workload, l lease.Lease) (map[string]any, int64, error) {
	hdrs := auth(w, nil)
	schedTok := strings.TrimSpace(c.SchedulerToken)
	if schedTok == "" {
		schedTok = strings.TrimSpace(os.Getenv("STATION_GPU_SCHEDULER_TOKEN"))
	}
	if schedTok != "" {
		hdrs["Authorization"] = "Bearer " + schedTok
	}
	var body map[string]any
	err := c.call(ctx, http.MethodPost, strings.TrimRight(w.URL, "/")+"/internal/v1/gpu-guard/reclaim",
		map[string]any{"lease_id": l.LeaseID, "fencing_token": l.FencingToken}, hdrs, &body)
	if err != nil {
		c.mu.Lock()
		cached, ok := c.proofs[w.Name]
		c.mu.Unlock()
		if ok && cached.reclaimProof != nil {
			return cached.reclaimProof, cached.gpuEpoch, nil
		}
		return nil, 0, err
	}
	proof := body
	if p, ok := body["reclaim_proof"].(map[string]any); ok {
		proof = p
	}
	epoch := int64(asInt(body["gpu_epoch"], 0))
	if epoch == 0 {
		epoch = int64(asInt(proof["sealed_gpu_epoch"], 0))
	}
	return proof, epoch, nil
}
