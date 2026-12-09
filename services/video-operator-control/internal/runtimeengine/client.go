// Package runtimeengine is the client of Station Runtime
// /internal/v1/operator-engine/{app_id}/*. Operator control planes hold zero
// Kubernetes RBAC: every scale, status, event and log read goes through here.
package runtimeengine

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/lease"
)

// WorkloadStatus is the cached observation Runtime returns for one workload.
type WorkloadStatus struct {
	Name            string `json:"name"`
	Deployment      string `json:"deployment,omitempty"`
	Replicas        int    `json:"replicas"`
	DesiredReplicas int    `json:"desiredReplicas,omitempty"`
	ReadyReplicas   int    `json:"readyReplicas"`
	DesiredState    string `json:"desiredState,omitempty"`
	CPU             string `json:"cpu,omitempty"`
	Memory          string `json:"memory,omitempty"`
	GPU             string `json:"gpu,omitempty"`
	StartedAt       string `json:"startedAt,omitempty"`
	LeaseHolder     string `json:"leaseHolder,omitempty"`
	IdleCountdownS  int    `json:"idleCountdownSeconds,omitempty"`
	IdleScaleInSec  *int64 `json:"idleScaleInSec,omitempty"`
}

// Error carries Runtime error codes such as APP_STOPPED, OUT_OF_SCOPE, LEASE_REQUIRED.
type Error struct {
	Status int
	Code   string
	Body   []byte
}

func (e *Error) Error() string { return fmt.Sprintf("runtime %s (%d)", e.Code, e.Status) }

// CodeOf extracts a Runtime error code.
func CodeOf(err error) string {
	var re *Error
	if errors.As(err, &re) {
		return re.Code
	}
	return ""
}

// Client is the operator-engine contract.
type Client interface {
	Forward(ctx context.Context, method, subPath string, body []byte) (int, []byte, error)
	Status(ctx context.Context, workload string) (WorkloadStatus, error)
	Warm(ctx context.Context, workload string, l lease.Lease, holderAppID, taskID string) error
	Reclaim(ctx context.Context, workload string) (bool, error)
}

// HTTPClient calls Runtime with the projected ServiceAccount token (audience station-runtime).
type HTTPClient struct {
	BaseURL   string
	AppID     string
	TokenPath string
	HTTP      *http.Client
}

func (c *HTTPClient) Forward(ctx context.Context, method, subPath string, body []byte) (int, []byte, error) {
	return c.forward(ctx, method, subPath, body, nil)
}

func (c *HTTPClient) forward(ctx context.Context, method, subPath string, body []byte, headers map[string]string) (int, []byte, error) {
	tok, err := os.ReadFile(c.TokenPath)
	if err != nil {
		return 0, nil, errors.New("projected sa token unavailable")
	}
	u := strings.TrimRight(c.BaseURL, "/") + "/internal/v1/operator-engine/" + c.AppID + "/" + strings.TrimLeft(subPath, "/")
	req, err := http.NewRequestWithContext(ctx, method, u, bytes.NewReader(body))
	if err != nil {
		return 0, nil, err
	}
	req.Header.Set("Authorization", "Bearer "+strings.TrimSpace(string(tok)))
	if len(body) > 0 {
		req.Header.Set("Content-Type", "application/json")
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	hc := c.HTTP
	if hc == nil {
		hc = &http.Client{Timeout: 15 * time.Second}
	}
	resp, err := hc.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	out, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	return resp.StatusCode, out, err
}

func asError(status int, body []byte) error {
	if status < 400 {
		return nil
	}
	var e struct {
		ErrorCodeSnake string `json:"error_code"`
		ErrorCode      string `json:"errorCode"`
		Code           string `json:"code"`
	}
	_ = json.Unmarshal(body, &e)
	code := e.ErrorCodeSnake
	if code == "" {
		code = e.ErrorCode
	}
	if code == "" {
		code = e.Code
	}
	if code == "" {
		code = "RUNTIME_ERROR"
	}
	return &Error{Status: status, Code: code, Body: body}
}

func (c *HTTPClient) Status(ctx context.Context, workload string) (WorkloadStatus, error) {
	st, body, err := c.Forward(ctx, http.MethodGet, "status?workload="+url.QueryEscape(workload), nil)
	if err != nil {
		return WorkloadStatus{}, err
	}
	if err := asError(st, body); err != nil {
		return WorkloadStatus{}, err
	}
	var ws WorkloadStatus
	if err := json.Unmarshal(body, &ws); err != nil {
		return WorkloadStatus{}, err
	}
	if ws.Name == "" {
		if ws.Deployment != "" {
			ws.Name = ws.Deployment
		} else {
			ws.Name = workload
		}
	}
	if ws.Replicas == 0 && ws.DesiredReplicas > 0 {
		ws.Replicas = ws.DesiredReplicas
	}
	if ws.IdleCountdownS == 0 && ws.IdleScaleInSec != nil && *ws.IdleScaleInSec > 0 {
		ws.IdleCountdownS = int(*ws.IdleScaleInSec)
	}
	return ws, nil
}

func (c *HTTPClient) Warm(ctx context.Context, workload string, l lease.Lease, holder, taskID string) error {
	body, _ := json.Marshal(map[string]any{"leaseId": l.LeaseID})
	subPath := "warm"
	if strings.TrimSpace(workload) != "" {
		subPath = "warm?workload=" + url.QueryEscape(workload)
	}
	st, resp, err := c.forward(ctx, http.MethodPost, subPath, body, l.GrantHeaders(holder, taskID))
	if err != nil {
		return err
	}
	return asError(st, resp)
}

func (c *HTTPClient) Reclaim(ctx context.Context, workload string) (bool, error) {
	subPath := "reclaim"
	if strings.TrimSpace(workload) != "" {
		subPath = "reclaim?workload=" + url.QueryEscape(workload)
	}
	st, resp, err := c.Forward(ctx, http.MethodPost, subPath, []byte(`{}`))
	if err != nil {
		return false, err
	}
	if err := asError(st, resp); err != nil {
		return false, err
	}
	var out struct {
		WorkerSettled      bool `json:"workerSettled"`
		WorkerSettledSnake bool `json:"worker_settled"`
		ScaledToZero       bool `json:"scaledToZero"`
	}
	_ = json.Unmarshal(resp, &out)
	return out.WorkerSettled || out.WorkerSettledSnake || out.ScaledToZero, nil
}
