// Package engine describes the heavy GPU workloads an operator owns and the
// HTTP adapter that drives the existing Python inference services.
package engine

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/lease"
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
	// Resident workloads keep one replica (RIFE). They are never idle-reaped.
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
	Ready           bool     `json:"ready"`
	PodUID          string   `json:"pod_uid"`
	ContainerID     string   `json:"container_id"`
	BootID          string   `json:"boot_id"`
	VisibleGPUUUIDs []string `json:"visible_gpu_uuids"`
}

// StageResult is the engine view of one submitted stage task.
type StageResult struct {
	Status        string         `json:"status"`
	ArtifactID    string         `json:"artifact_id,omitempty"`
	Output        map[string]any `json:"output,omitempty"`
	WorkerSettled bool           `json:"worker_settled"`
	ErrorCode     string         `json:"error_code,omitempty"`
}

// Terminal reports whether the stage has finished.
func (r StageResult) Terminal() bool {
	switch r.Status {
	case "succeeded", "failed", "cancelled", "canceled":
		return true
	}
	return false
}

// Client drives one engine.
type Client interface {
	Health(ctx context.Context, w Workload) (Identity, error)
	Submit(ctx context.Context, w Workload, taskID string, payload map[string]any, grant map[string]string) error
	Poll(ctx context.Context, w Workload, taskID string) (StageResult, error)
	ReclaimProof(ctx context.Context, w Workload, l lease.Lease) (map[string]any, int64, error)
}

// HTTPClient is the production adapter for the Python engines.
type HTTPClient struct {
	HTTP *http.Client
}

func (c *HTTPClient) hc() *http.Client {
	if c.HTTP != nil {
		return c.HTTP
	}
	return &http.Client{Timeout: 30 * time.Second}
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
		return fmt.Errorf("engine %s %s: HTTP %d", method, url, resp.StatusCode)
	}
	if out != nil {
		return json.Unmarshal(raw, out)
	}
	return nil
}

func (c *HTTPClient) Health(ctx context.Context, w Workload) (Identity, error) {
	var body struct {
		Ready    bool     `json:"ready"`
		Identity Identity `json:"runtime_identity"`
	}
	if err := c.call(ctx, http.MethodGet, strings.TrimRight(w.URL, "/")+"/health", nil, auth(w, nil), &body); err != nil {
		return Identity{}, err
	}
	body.Identity.Ready = body.Ready
	return body.Identity, nil
}

func (c *HTTPClient) Submit(ctx context.Context, w Workload, taskID string, payload map[string]any, grant map[string]string) error {
	p := map[string]any{}
	for k, v := range payload {
		p[k] = v
	}
	p["video_task_id"] = taskID
	return c.call(ctx, http.MethodPost, strings.TrimRight(w.URL, "/")+"/v1/"+w.Endpoint, p, auth(w, grant), nil)
}

func (c *HTTPClient) Poll(ctx context.Context, w Workload, taskID string) (StageResult, error) {
	var r StageResult
	err := c.call(ctx, http.MethodGet, strings.TrimRight(w.URL, "/")+"/v1/"+w.Endpoint+"/"+taskID, nil, auth(w, nil), &r)
	return r, err
}

func (c *HTTPClient) ReclaimProof(ctx context.Context, w Workload, l lease.Lease) (map[string]any, int64, error) {
	var body map[string]any
	err := c.call(ctx, http.MethodPost, strings.TrimRight(w.URL, "/")+"/internal/v1/gpu-guard/reclaim",
		map[string]any{"lease_id": l.LeaseID, "fencing_token": l.FencingToken}, auth(w, nil), &body)
	if err != nil {
		return nil, 0, err
	}
	proof := body
	if p, ok := body["reclaim_proof"].(map[string]any); ok {
		proof = p
	}
	var epoch int64
	if v, ok := body["gpu_epoch"].(float64); ok {
		epoch = int64(v)
	}
	return proof, epoch, nil
}
