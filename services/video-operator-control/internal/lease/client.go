// Package lease is the operator-side client of the Station Runtime :5056 GPU
// scheduler. Operator control planes hold leases under their own holder app id
// (for example "video-engine-cluster"); they never touch Kubernetes Lease objects.
package lease

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

var hbSeq atomic.Uint64

// Lease is the scheduler lease document returned by :5056.
type Lease struct {
	PodUID          string   `json:"pod_uid,omitempty"`
	ContainerID     string   `json:"container_id,omitempty"`
	BootID          string   `json:"boot_id,omitempty"`
	LeaseID         string   `json:"lease_id"`
	FencingToken    int64    `json:"fencing_token"`
	Version         int64    `json:"version"`
	State           string   `json:"state"`
	StageID         string   `json:"stage_id,omitempty"`
	AttemptID       string   `json:"attempt_id,omitempty"`
	HolderTaskID    string   `json:"holder_task_id,omitempty"`
	GPUUUID         string   `json:"gpu_uuid,omitempty"`
	GPUUUIDs        []string `json:"gpu_uuids,omitempty"`
	PeakBudgetMiB   int64    `json:"peak_budget_mib,omitempty"`
	ReservedVRAMMiB int64    `json:"reserved_vram_mib,omitempty"`
	ExpiresAt       string   `json:"expires_at,omitempty"`
	QueuePosition   int      `json:"queue_position,omitempty"`
	BlockingReason  string   `json:"blocking_reason,omitempty"`
	// DowngradeSkipped is set locally when :5056 refused a downgrade before
	// cutover and the transition fell back to a same-budget stage handoff.
	DowngradeSkipped bool `json:"downgrade_skipped_before_cutover,omitempty"`
}

var grantedStates = map[string]bool{"leased": true, "running": true, "granted": true}

// Granted reports whether the lease currently authorizes GPU work.
func (l Lease) Granted() bool { return l.LeaseID != "" && grantedStates[strings.ToLower(l.State)] }

// Terminal reports whether the lease can no longer be used.
func (l Lease) Terminal() bool {
	switch strings.ToLower(l.State) {
	case "released", "expired", "revoked":
		return true
	}
	return false
}

// PrimaryGPU returns the physical card the lease is bound to.
func (l Lease) PrimaryGPU() string {
	if l.GPUUUID != "" {
		return l.GPUUUID
	}
	if len(l.GPUUUIDs) > 0 {
		return l.GPUUUIDs[0]
	}
	return ""
}

// Budget returns the current VRAM budget of the lease.
func (l Lease) Budget() int64 {
	if l.PeakBudgetMiB > 0 {
		return l.PeakBudgetMiB
	}
	return l.ReservedVRAMMiB
}

// GrantHeaders builds the grant headers forwarded to Runtime warm and engines.
func (l Lease) GrantHeaders(holderAppID, parentTaskID string) map[string]string {
	return l.GrantHeadersWithIdentity(holderAppID, parentTaskID, "", "", "")
}

// GrantHeadersWithIdentity builds the full 12-header GPU grant 6-tuple for Runtime and engines.
func (l Lease) GrantHeadersWithIdentity(holderAppID, parentTaskID, podUID, containerID, bootID string) map[string]string {
	if l.LeaseID == "" {
		return map[string]string{}
	}
	h := map[string]string{
		"X-VF-GPU-Lease-ID":       l.LeaseID,
		"X-VF-GPU-Fencing-Token":  strconv.FormatInt(l.FencingToken, 10),
		"X-VF-GPU-Attempt-ID":     firstNonEmpty(l.AttemptID, "att-1"),
		"X-VF-GPU-Stage-ID":       firstNonEmpty(l.StageID, "default"),
		"X-GPU-Holder-App-Id":     holderAppID,
		"X-VF-GPU-Parent-Task-ID": parentTaskID,
	}
	if podUID != "" {
		h["X-VF-GPU-Pod-UID"] = podUID
	}
	if containerID != "" {
		h["X-VF-GPU-Container-Id"] = containerID
	}
	if bootID != "" {
		h["X-VF-GPU-Boot-Id"] = bootID
	}
	if gpus := strings.Join(l.GPUUUIDs, ","); gpus != "" {
		h["X-VF-GPU-UUID"] = gpus
	} else if l.GPUUUID != "" {
		h["X-VF-GPU-UUID"] = l.GPUUUID
	}
	if l.ExpiresAt != "" {
		h["X-VF-GPU-Expires-At"] = l.ExpiresAt
	}
	return h
}

// AcquireRequest asks :5056 for a new lease for one stage of a task.
type AcquireRequest struct {
	TaskID              string
	AttemptID           string
	StageID             string
	ConsumerKind        string
	CandidateGPUs       []string
	CardCount           int
	PeakBudgetMiB       int64
	StartupFreeMinMiB   int64
	HeadroomOverrideMiB *int64
	PriorityClass       string
}

// TransitionRequest moves a granted lease to the next pipeline stage on the same card.
type TransitionRequest struct {
	PodUID, ContainerID, BootID             string
	NextPodUID, NextContainerID, NextBootID string
	NewStageID                              string
	ReclaimMode                             string
	ReclaimProof                            map[string]any
	GPUEpoch                                int64
	DowngradeToMiB                          int64
}

// ReleaseRequest returns a lease after the worker settled.
type ReleaseRequest struct {
	PodUID, ContainerID, BootID string
	WorkerSettled               bool
	ReclaimMode                 string
	ReclaimProof                map[string]any
	GPUEpoch                    int64
}

// Client is the :5056 scheduler contract used by operator control planes.
type Client interface {
	Acquire(ctx context.Context, req AcquireRequest) (Lease, error)
	Get(ctx context.Context, leaseID string) (Lease, error)
	Heartbeat(ctx context.Context, l Lease) (Lease, error)
	StageHandoff(ctx context.Context, l Lease, req TransitionRequest) (Lease, error)
	Downgrade(ctx context.Context, l Lease, req TransitionRequest) (Lease, error)
	Release(ctx context.Context, l Lease, req ReleaseRequest) (Lease, error)
	HolderAppID() string
}

// Error is a structured :5056 error.
type Error struct {
	Status  int
	Code    string
	Message string
}

func (e *Error) Error() string { return fmt.Sprintf("%s (%d): %s", e.Code, e.Status, e.Message) }

// CodeOf extracts a scheduler error code.
func CodeOf(err error) string {
	var se *Error
	if errors.As(err, &se) {
		return se.Code
	}
	return ""
}

// HTTPClient talks to /internal/v1/gpu-scheduler on Station Runtime :5056.
type HTTPClient struct {
	BaseURL   string
	Holder    string
	TokenPath string
	TTL       int
	HTTP      *http.Client
}

func (c *HTTPClient) HolderAppID() string { return c.Holder }

func (c *HTTPClient) do(ctx context.Context, method, path string, body any) (Lease, error) {
	var rdr io.Reader
	if body != nil {
		raw, err := json.Marshal(body)
		if err != nil {
			return Lease{}, err
		}
		rdr = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, method, strings.TrimRight(c.BaseURL, "/")+path, rdr)
	if err != nil {
		return Lease{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-GPU-Holder-App-Id", c.Holder)
	if c.TokenPath != "" {
		tok, err := os.ReadFile(c.TokenPath)
		if err != nil {
			return Lease{}, &Error{Status: 401, Code: "UNAUTHENTICATED", Message: "projected token unavailable"}
		}
		req.Header.Set("Authorization", "Bearer "+strings.TrimSpace(string(tok)))
	}
	hc := c.HTTP
	if hc == nil {
		hc = &http.Client{Timeout: 15 * time.Second}
	}
	resp, err := hc.Do(req)
	if err != nil {
		return Lease{}, err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode >= 400 {
		var e struct {
			Code           string `json:"code"`
			ErrorCode      string `json:"errorCode"`
			ErrorCodeSnake string `json:"error_code"`
			Message        string `json:"message"`
		}
		_ = json.Unmarshal(raw, &e)
		return Lease{}, &Error{Status: resp.StatusCode, Code: firstNonEmpty(e.Code, e.ErrorCode, e.ErrorCodeSnake, "SCHEDULER_ERROR"), Message: e.Message}
	}
	var l Lease
	if err := json.Unmarshal(raw, &l); err != nil {
		return Lease{}, err
	}
	return l, nil
}

func (c *HTTPClient) ttl() int {
	if c.TTL <= 0 {
		return 180
	}
	return c.TTL
}

func (c *HTTPClient) Acquire(ctx context.Context, r AcquireRequest) (Lease, error) {
	body := map[string]any{
		"idempotency_key": fmt.Sprintf("acq:%s:%s:%s", r.TaskID, r.AttemptID, r.StageID),
		"holder_app_id":   c.Holder,
		"consumer_kind":   r.ConsumerKind,
		"task_id":         r.TaskID,
		"attempt_id":      r.AttemptID,
		"stage_id":        r.StageID,
		"ttl_seconds":     c.ttl(),
	}
	peak := r.PeakBudgetMiB
	startupMin := r.StartupFreeMinMiB
	cardCount := r.CardCount
	headroom := r.HeadroomOverrideMiB
	priority := r.PriorityClass
	if peak <= 0 && (r.ConsumerKind == "video.lipsync" || r.ConsumerKind == "lipsync") {
		hdr := int64(1024)
		cardCount = 1
		peak = 29696
		startupMin = 28672
		headroom = &hdr
		priority = "exclusive_batch"
	}
	if cardCount > 0 {
		body["card_count"] = cardCount
	}
	if peak > 0 {
		body["peak_budget_mib"] = peak
	}
	if startupMin > 0 {
		body["startup_free_min_mib"] = startupMin
	}
	if headroom != nil {
		body["headroom_override_mib"] = *headroom
	}
	if priority != "" {
		body["priority_class"] = priority
	}
	if len(r.CandidateGPUs) > 0 {
		// Canonicalize both key and payload without changing the caller's slice.
		candidates := append([]string(nil), r.CandidateGPUs...)
		sort.Strings(candidates)
		body["idempotency_key"] = fmt.Sprintf("acq:%s:%s:%s:%s", r.TaskID, r.AttemptID, r.StageID, strings.Join(candidates, ","))
		body["candidate_gpu_uuids"] = candidates
	}
	return c.do(ctx, http.MethodPost, "/internal/v1/gpu-scheduler/leases/acquire", body)
}

func (c *HTTPClient) Get(ctx context.Context, id string) (Lease, error) {
	return c.do(ctx, http.MethodGet, "/internal/v1/gpu-scheduler/leases/"+id, nil)
}

func (c *HTTPClient) BindTarget(ctx context.Context, l Lease, podUID, containerID, bootID string, actualGPUs ...string) (Lease, error) {
	if l.LeaseID == "" || podUID == "" {
		return l, nil
	}
	body := map[string]any{
		"idempotency_key":  fmt.Sprintf("bind:%s:%d:%s", l.LeaseID, l.FencingToken, podUID),
		"fencing_token":    l.FencingToken,
		"expected_version": l.Version,
		"pod_uid":          podUID,
		"container_id":     containerID,
		"boot_id":          bootID,
		"ttl_seconds":      c.ttl(),
	}
	var gpus []string
	seen := map[string]bool{}
	for _, source := range [][]string{actualGPUs, l.GPUUUIDs, {l.GPUUUID}} {
		for _, gpu := range source {
			if gpu != "" && !strings.HasPrefix(gpu, "unknown") && !seen[gpu] {
				seen[gpu] = true
				gpus = append(gpus, gpu)
			}
		}
		if len(gpus) > 0 {
			break
		}
	}
	sort.Strings(gpus)
	if len(gpus) > 0 {
		body["actual_gpu_uuids"] = gpus
	}
	out, err := c.mutate(ctx, l, "/internal/v1/gpu-scheduler/leases/"+l.LeaseID+"/bind-target", body)
	if err == nil {
		l.PodUID = firstNonEmpty(podUID, l.PodUID)
		l.ContainerID = firstNonEmpty(containerID, l.ContainerID)
		l.BootID = firstNonEmpty(bootID, l.BootID)
		preserveIdentity(&out, l)
	}
	return out, err
}

func (c *HTTPClient) Heartbeat(ctx context.Context, l Lease) (Lease, error) {
	out, err := c.mutate(ctx, l, "/internal/v1/gpu-scheduler/leases/"+l.LeaseID+"/heartbeat", map[string]any{
		"idempotency_key":  fmt.Sprintf("hb:%s:%d:%d:%d", l.LeaseID, l.FencingToken, time.Now().UnixNano(), hbSeq.Add(1)),
		"fencing_token":    l.FencingToken,
		"expected_version": l.Version,
		"ttl_seconds":      c.ttl(),
	})
	if err == nil {
		preserveIdentity(&out, l)
	}
	return out, err
}

func preserveIdentity(out *Lease, l Lease) {
	out.StageID = firstNonEmpty(out.StageID, l.StageID)
	out.AttemptID = firstNonEmpty(out.AttemptID, l.AttemptID)
	out.HolderTaskID = firstNonEmpty(out.HolderTaskID, l.HolderTaskID)
	out.PodUID = firstNonEmpty(out.PodUID, l.PodUID)
	out.ContainerID = firstNonEmpty(out.ContainerID, l.ContainerID)
	out.BootID = firstNonEmpty(out.BootID, l.BootID)
}

func (c *HTTPClient) transitionBody(prefix string, l Lease, r TransitionRequest) map[string]any {
	body := map[string]any{
		"idempotency_key":  fmt.Sprintf("%s:%s:%s:%d", prefix, l.LeaseID, r.NewStageID, l.FencingToken),
		"fencing_token":    l.FencingToken,
		"expected_version": l.Version,
		"ttl_seconds":      c.ttl(),
		"new_stage_id":     r.NewStageID,
		"worker_settled":   true,
		"reclaim_mode":     r.ReclaimMode,
		"reclaim_proof":    r.ReclaimProof,
	}
	if r.GPUEpoch > 0 {
		body["gpu_epoch"] = r.GPUEpoch
	}
	addIdentity(body, "", r.PodUID, r.ContainerID, r.BootID)
	addIdentity(body, "next_", r.NextPodUID, r.NextContainerID, r.NextBootID)
	addSupervisorIdentity(body, r.ReclaimProof)
	return body
}

func addSupervisorIdentity(body, proof map[string]any) {
	for _, key := range []string{"supervisor_pid", "supervisor_starttime_ticks"} {
		var n uint64
		switch v := proof[key].(type) {
		case int:
			if v > 0 {
				n = uint64(v)
			}
		case int64:
			if v > 0 {
				n = uint64(v)
			}
		case uint64:
			n = v
		case float64:
			if v > 0 && v < math.Exp2(64) && math.Trunc(v) == v {
				n = uint64(v)
			}
		case json.Number:
			if parsed, err := strconv.ParseUint(string(v), 10, 64); err == nil {
				n = parsed
			}
		}
		if n > 0 {
			body[key] = n
		}
	}
}

func addIdentity(body map[string]any, prefix, pod, container, boot string) {
	for key, value := range map[string]string{"pod_uid": pod, "container_id": container, "boot_id": boot} {
		if value != "" && !strings.HasPrefix(value, "unknown-") {
			body[prefix+key] = value
		}
	}
}

func (c *HTTPClient) StageHandoff(ctx context.Context, l Lease, r TransitionRequest) (Lease, error) {
	return c.mutate(ctx, l, "/internal/v1/gpu-scheduler/leases/"+l.LeaseID+"/heartbeat", c.transitionBody("handoff", l, r))
}

func (c *HTTPClient) Downgrade(ctx context.Context, l Lease, r TransitionRequest) (Lease, error) {
	body := c.transitionBody("downgrade", l, r)
	body["downgrade_to_mib"] = r.DowngradeToMiB
	out, err := c.mutate(ctx, l, "/internal/v1/gpu-scheduler/leases/"+l.LeaseID+"/downgrade", body)
	if err != nil && CodeOf(err) == "LOCK_DOWNGRADE_DISABLED_BEFORE_CUTOVER" {
		out, err = c.StageHandoff(ctx, l, r)
		out.DowngradeSkipped = err == nil
	}
	return out, err
}

func (c *HTTPClient) Release(ctx context.Context, l Lease, r ReleaseRequest) (Lease, error) {
	body := map[string]any{
		"idempotency_key":  fmt.Sprintf("rel:%s:%d:%s", l.LeaseID, l.FencingToken, firstNonEmpty(r.ReclaimMode, "plain")),
		"fencing_token":    l.FencingToken,
		"expected_version": l.Version,
		"worker_settled":   r.WorkerSettled,
	}
	if r.ReclaimMode != "" {
		body["reclaim_mode"] = r.ReclaimMode
	}
	if r.ReclaimProof != nil {
		body["reclaim_proof"] = r.ReclaimProof
		addSupervisorIdentity(body, r.ReclaimProof)
	}
	if r.GPUEpoch > 0 {
		body["gpu_epoch"] = r.GPUEpoch
	}
	addIdentity(body, "", r.PodUID, r.ContainerID, r.BootID)
	out, err := c.mutate(ctx, l, "/internal/v1/gpu-scheduler/leases/"+l.LeaseID+"/release", body)
	if err != nil {
		return out, err
	}
	return c.waitRelease(ctx, l.LeaseID, out)
}

// mutate retries once with the latest version, preserving the original fencing
// token and operation payload so a refresh cannot transfer lease ownership.
func (c *HTTPClient) mutate(ctx context.Context, l Lease, path string, body map[string]any) (Lease, error) {
	out, err := c.do(ctx, http.MethodPost, path, body)
	var conflict *Error
	if !errors.As(err, &conflict) || conflict.Status != http.StatusConflict ||
		conflict.Code == "APP_STOPPED" || conflict.Code == "LOCK_DOWNGRADE_DISABLED_BEFORE_CUTOVER" {
		return out, err
	}
	fresh, getErr := c.Get(ctx, l.LeaseID)
	if getErr != nil {
		return Lease{}, getErr
	}
	if fresh.LeaseID != l.LeaseID || fresh.FencingToken != l.FencingToken {
		return out, err
	}
	body["expected_version"] = fresh.Version
	body["idempotency_key"] = fmt.Sprintf("%v:retry:%d", body["idempotency_key"], fresh.Version)
	return c.do(ctx, http.MethodPost, path, body)
}

func (c *HTTPClient) waitRelease(ctx context.Context, id string, out Lease) (Lease, error) {
	waitCtx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()
	for {
		if out.LeaseID != id {
			return out, &Error{Status: 409, Code: "LEASE_NOT_RELEASED", Message: "release receipt lease mismatch"}
		}
		switch strings.ToLower(out.State) {
		case "released", "expired":
			return out, nil
		case "reclaiming", "reconciling", "draining":
			// Release is accepted; wait for the scheduler's DCGM samples.
		default:
			return out, &Error{Status: 409, Code: "LEASE_NOT_RELEASED", Message: "release receipt unconfirmed"}
		}
		select {
		case <-waitCtx.Done():
			if ctx.Err() != nil {
				return out, ctx.Err()
			}
			return out, nil
		case <-ticker.C:
			next, err := c.Get(waitCtx, id)
			if err != nil {
				if ctx.Err() != nil {
					return out, ctx.Err()
				}
				if waitCtx.Err() != nil {
					return out, nil
				}
				return out, err
			}
			out = next
		}
	}
}

func firstNonEmpty(v ...string) string {
	for _, s := range v {
		if s != "" {
			return s
		}
	}
	return ""
}
