package operator

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"time"
)

// A quote must never fall back to VerifyProject: that opens the manifest.
type budgetVerifier interface {
	VerifyBudgetAccess(context.Context, string, string, string, bool) error
}

func (v *AppProjectVerifier) VerifyBudgetAccess(ctx context.Context, userID, orgID, projectID string, write bool) error {
	unavailable := errors.New("PROJECT_UNAVAILABLE: project preflight failed")
	if v == nil || v.BaseURL == "" || v.ServiceToken == "" {
		return unavailable
	}
	// The Project wire omits false optional fields.
	input := map[string]any{"project_id": projectID}
	if write {
		input["require_write"] = true
	}
	body, _ := json.Marshal(input)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, v.BaseURL+"/internal/v1/project/budget_access", bytes.NewReader(body))
	if err != nil {
		return unavailable
	}
	rid := newRequestUUIDv7()
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept-Encoding", "identity")
	req.Header.Set("Authorization", "Bearer "+v.ServiceToken)
	req.Header.Set("X-User-Id", userID)
	req.Header.Set("X-Organization-Id", orgID)
	req.Header.Set("X-Project-Id", projectID)
	req.Header.Set("X-Request-Id", rid)
	hc := http.Client{Timeout: 15 * time.Second}
	if v.Client != nil {
		hc = *v.Client
	}
	hc.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	resp, err := hc.Do(req)
	if err != nil {
		return unavailable
	}
	defer resp.Body.Close()
	if resp.StatusCode == 401 || resp.StatusCode == 403 {
		return errors.New("PERMISSION_DENIED: project access denied")
	}
	if resp.Header.Get("Content-Type") != "application/json" || resp.Header.Get("X-Request-Id") != rid {
		return unavailable
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, 4097))
	if err != nil || len(data) > 4096 {
		return unavailable
	}
	if resp.StatusCode != 200 {
		var failure struct {
			Code      string
			RequestID string `json:"request_id"`
		}
		if json.Unmarshal(data, &failure) != nil || failure.RequestID != rid {
			return unavailable
		}
		if resp.StatusCode == 404 && failure.Code == "NOT_FOUND" {
			return errors.New("NOT_FOUND: project revision unavailable")
		}
		if resp.StatusCode == 409 && failure.Code == "CONTENT_NOT_READY" {
			return errors.New("CONTENT_NOT_READY: project not ready")
		}
		return unavailable
	}
	var q struct {
		Tool, Status string
		At           time.Time `json:"estimated_at"`
		Basis        struct {
			Operation string
			Count     int
			Write     *bool `json:"require_write"`
		}
		Items          []json.RawMessage
		Points, Reason json.RawMessage
	}
	if json.Unmarshal(data, &q) != nil || q.Tool != "project.open" || q.Status != "free" || q.At.IsZero() ||
		q.Basis.Operation != "open" || q.Basis.Count != 1 || q.Basis.Write == nil || *q.Basis.Write != write ||
		q.Items == nil || len(q.Items) != 0 || string(q.Points) != "null" || string(q.Reason) != "null" {
		return unavailable
	}
	return nil
}

func (p Profile) BudgetTool() ToolSpec {
	prefix, _, _ := strings.Cut(p.StatusTool, ".")
	return ToolSpec{Name: prefix + ".budget", Description: "Estimate native costs without starting a video task.",
		InputSchema: map[string]any{"type": "object", "additionalProperties": false, "required": []string{"tool", "arguments"},
			"properties": map[string]any{"tool": map[string]any{"type": "string"}, "arguments": map[string]any{"type": "object"}}}}
}

func removedBudgetField[T any](args map[string]T) string {
	for _, key := range []string{"budget_limit", "budget_unit", "budget_per_call", "price_ceiling", "total_budget", "points", "platform_points", "budget", "quote_id", "approval", "approved", "approval_id", "budget_approved"} {
		if _, ok := args[key]; ok {
			return key
		}
	}
	return ""
}

func rejectBudgetControls(w http.ResponseWriter, id any, args map[string]any) bool {
	if key := removedBudgetField(args); key != "" {
		writeMCPToolResult(w, 400, id, map[string]any{"code": "unsupported_parameter", "field": key, "message": "Remove this field and query the operator budget tool."}, true)
		return true
	}
	return false
}

func (s *Server) quote(w http.ResponseWriter, r *http.Request, id any, p principal, env map[string]any) {
	name, _ := env["tool"].(string)
	spec, known := s.Profile.tool(name)
	task := name == s.Profile.StatusTool || spec.TaskRead || spec.TaskCancel
	if !known && !task {
		writeMCPToolError(w, 404, id, "tool_not_found", "unknown target")
		return
	}
	invalid := func(field string) {
		writeMCPToolResult(w, 400, id, map[string]any{"code": "invalid_argument", "field": field}, true)
	}
	args, ok := env["arguments"].(map[string]any)
	if !ok || len(env) != 2 {
		invalid("arguments")
		return
	}
	if rejectBudgetControls(w, id, args) {
		return
	}
	schema := spec.InputSchema
	if name == s.Profile.StatusTool {
		schema = StatusToolSchema()
	}
	props, _ := schema["properties"].(map[string]any)
	for key := range args {
		if _, ok := props[key]; !ok && key != "project_id" && key != "idempotency_key" {
			invalid("arguments." + key)
			return
		}
	}
	required, _ := schema["required"].([]string)
	for _, key := range required {
		if v, present := args[key]; !present || v == nil {
			invalid("arguments." + key)
			return
		}
	}
	project, _ := args["project_id"].(string)
	project = strings.TrimSpace(project)
	if task {
		taskID, _ := args["task_id"].(string)
		if taskID == "" {
			invalid("arguments.task_id")
			return
		}
		record, err := s.Ledger.Get(p.OrgID, taskID)
		if err != nil || record.Hidden || project != "" && project != record.ProjectID {
			writeMCPToolError(w, 404, id, "NOT_FOUND", "task unavailable")
			return
		}
		project = record.ProjectID
	}
	if project == "" {
		invalid("arguments.project_id")
		return
	}
	if p.ProjectID != "" && project != p.ProjectID {
		writeMCPToolError(w, 403, id, "PERMISSION_DENIED", "project mismatch")
		return
	}
	verifier, ok := s.ProjectACL.(budgetVerifier)
	if !ok {
		writeMCPToolError(w, 503, id, "PROJECT_UNAVAILABLE", "verifier unavailable")
		return
	}
	if err := verifier.VerifyBudgetAccess(r.Context(), p.UserID, p.OrgID, project, !task && !spec.Preflight); err != nil {
		status := 503
		switch errCode(err) {
		case "PERMISSION_DENIED":
			status = 403
		case "NOT_FOUND":
			status = 404
		case "CONTENT_NOT_READY":
			status = 409
		}
		writeMCPToolError(w, status, id, errCode(err), "project unavailable")
		return
	}
	basis := map[string]any{"count": 1}
	result := map[string]any{"tool": name, "estimated_at": time.Now().UTC().Format(time.RFC3339Nano), "basis": basis,
		"status": "free", "items": []any{}, "points": nil, "reason": nil}
	if !task {
		// Only normalize the declared inputs. Submission validation can stage media and probe workers.
		delete(args, "idempotency_key")
		params, _, err := spec.Normalize(args)
		if err != nil {
			invalid("arguments")
			return
		}
		for _, key := range []string{"duration_seconds", "seconds", "width", "height", "frames", "window_frames", "target_fps_num", "target_fps_den", "inference_steps", "resolution_preset", "quality_preset", "output_format", "grid_mode", "mode", "route"} {
			if v, ok := params[key]; ok {
				basis[key] = v
			}
		}
		if params["route"] == "h3-fasth3" || params["route"] == "h3-singularity" {
			basis["inference_steps"] = 8
			if params["route"] == "h3-singularity" {
				basis["inference_steps"] = 4
			}
			if seconds, ok := params["duration_seconds"].(int); ok {
				basis["base_frames"] = 5 + ((seconds*24-5+16)/17)*17
			}
		}
		if !spec.Preflight {
			result["status"] = "unknown"
			result["reason"] = "rate_unknown"
			result["items"] = []map[string]any{{"source": s.Profile.AppID, "unit": nil, "amount": nil}}
		}
	}
	writeMCPToolResult(w, 200, id, result, false)
}
