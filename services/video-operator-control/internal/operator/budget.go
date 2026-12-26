package operator

import (
	"net/http"
	"strings"
	"time"
)

func (p Profile) BudgetTool() ToolSpec {
	prefix, _, _ := strings.Cut(p.StatusTool, ".")
	return ToolSpec{Name: prefix + ".budget", Description: "Estimate native costs without starting a video task.",
		InputSchema: map[string]any{"type": "object", "additionalProperties": false, "required": []string{"tool", "arguments"},
			"properties": map[string]any{"tool": map[string]any{"type": "string"}, "arguments": map[string]any{"type": "object"}}}}
}

func rejectBudgetControls(w http.ResponseWriter, id any, args map[string]any) bool {
	for _, key := range []string{"budget_limit", "budget_unit", "budget_per_call", "price_ceiling", "total_budget", "points", "platform_points"} {
		if _, ok := args[key]; ok {
			writeMCPToolResult(w, 400, id, map[string]any{"code": "unsupported_parameter", "field": key, "message": "Remove this field and query the operator budget tool."}, true)
			return true
		}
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
	if s.ProjectACL == nil {
		writeMCPToolError(w, 503, id, "PROJECT_UNAVAILABLE", "verifier unavailable")
		return
	}
	if err := s.ProjectACL.VerifyProject(r.Context(), p.UserID, p.OrgID, project); err != nil {
		status := 403
		if errCode(err) == "PROJECT_UNAVAILABLE" || errCode(err) == "PROJECT_OPEN_FAILED" {
			status = 503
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
