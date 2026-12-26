package operator

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"regexp"
	"strings"
	"time"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
)

var nativeH3Input = regexp.MustCompile(`^art_[0-9a-f]{32}$`)
var invalidH3Input = errors.New("INVALID_ARGUMENT: fixed H3 inputs required")

type h3Input struct {
	Kind    string `json:"kind"`
	Purpose string `json:"purpose"`
	ID      string `json:"artifact_id"`
	Native  string `json:"native_id,omitempty"`
}

// bindH3Inputs handles the public operator schema only. Video aliases have
// already authorized and bound their inputs, and UI tasks have a separate flow.
func (s *Server) bindH3Inputs(ctx context.Context, p principal, tool string, args map[string]any) (map[string]string, int, error) {
	if _, supplied := args["fixed_source_id"]; supplied {
		return nil, 400, invalidH3Input
	}
	var inputs []h3Input
	var slots []map[string]any
	fixed := map[string]string{}
	switch tool {
	case "videoh3.generate":
		refs, ok := args["references"].(map[string]any)
		if !ok && args["references"] != nil || args["source_artifact_id"] != nil {
			return nil, 400, invalidH3Input
		}
		for kind := range refs {
			if kind != "images" && kind != "videos" && kind != "audios" {
				return nil, 400, invalidH3Input
			}
		}
		for _, kind := range []string{"images", "videos", "audios"} {
			raw, exists := refs[kind]
			if !exists {
				continue
			}
			items, ok := raw.([]any)
			if !ok || len(items) > 9 || kind != "images" && len(items) > 3 || len(inputs)+len(items) > 12 {
				return nil, 400, invalidH3Input
			}
			for i, v := range items {
				item, _ := v.(map[string]any)
				id, _ := item["artifact_id"].(string)
				purpose, _ := item["purpose"].(string)
				if len(item) != 2 || !fixedMedia.MatchString(id) || strings.TrimSpace(purpose) == "" {
					return nil, 400, invalidH3Input
				}
				inputs = append(inputs, h3Input{Kind: kind, Purpose: purpose, ID: id})
				slots = append(slots, item)
				fixed[fmt.Sprintf("%s.%d", kind, i)] = id
			}
		}
		if args["image_guidance"] == "first_frame" && fixed["images.0"] == "" {
			return nil, 400, invalidH3Input
		}
		if len(inputs) == 0 {
			return nil, 0, nil
		}
	case "videoh3.depth", "videoh3.interpolate", "videoh3.regenerate2k":
		id, _ := args["source_artifact_id"].(string)
		if !fixedMedia.MatchString(id) || args["references"] != nil || args["output_format"] != nil && args["output_format"] != "mp4" {
			return nil, 400, invalidH3Input
		}
		inputs = []h3Input{{Kind: "source", Purpose: "source", ID: id}}
		fixed["source"] = id
	default:
		return nil, 404, errors.New("UNKNOWN_TOOL")
	}
	project, _ := args["project_id"].(string)
	if project == "" || project != strings.TrimSpace(project) {
		return nil, 400, invalidH3Input
	}
	if p.ProjectID != "" && p.ProjectID != project {
		return nil, 403, errors.New("PERMISSION_DENIED")
	}
	if s.stopped(ctx) {
		return nil, 409, errors.New("APP_STOPPED")
	}
	spec, ok := s.Profile.tool(tool)
	if !ok {
		return nil, 404, errors.New("UNKNOWN_TOOL")
	}
	params, _, err := spec.Normalize(args)
	if err != nil {
		return nil, 400, errors.New("INVALID_ARGUMENT: invalid H3 parameters")
	}
	bound, status, err := s.resolveH3Inputs(ctx, p, project, tool, inputs, params)
	if err != nil {
		return nil, status, err
	}
	if tool == "videoh3.generate" {
		// The first normalization verified the public checksum. submitLocal
		// independently checks this translated checksum on its normalized job.
		if _, present := params["shot_delivery_sha256"]; present {
			ids := make([]string, len(bound))
			for i, item := range bound {
				ids[i] = item.Native
			}
			digest, err := engine.ShotDeliveryDigest(params["prompt"].(string), params["duration_seconds"], params["seed"], params["aspect_ratio"], ids, params["image_guides"])
			if err != nil {
				return nil, 400, invalidH3Input
			}
			args["shot_delivery_sha256"] = digest
		}
		for i, item := range bound {
			slots[i]["artifact_id"] = item.Native
		}
	} else {
		args["fixed_source_id"] = bound[0].ID
		args["source_artifact_id"] = bound[0].Native
	}
	return fixed, 0, nil
}

func (s *Server) bindOperatorInputs(ctx context.Context, p principal, name string, args map[string]any) (int, error) {
	fields := []string{"source_artifact_id", "character_image_artifact_id"}
	binding := "fixed_swap_inputs"
	switch name {
	case "videolipsync.sync":
		fields = []string{"source_video_artifact_id", "audio_artifact_id"}
	case "h3motion.transfer", "h3motion.preflight":
		fields = append(fields, "outfit_image_artifact_id", "environment_image_artifact_id")
		binding = "fixed_motion_inputs"
	case "h3charswap.swap":
	default:
		return 0, nil
	}
	spec, ok := s.Profile.tool(name)
	if !ok {
		return 404, errors.New("UNKNOWN_TOOL")
	}
	invalid := errors.New("INVALID_ARGUMENT: fixed operator inputs required")
	project, _ := args["project_id"].(string)
	if project == "" || project != strings.TrimSpace(project) {
		return 400, invalid
	}
	if p.ProjectID != "" && p.ProjectID != project {
		return 403, errors.New("PERMISSION_DENIED")
	}
	for _, key := range []string{"fixed_swap_inputs", "fixed_motion_inputs", "fixed_source_id", "fixed_audio_id", "station_inputs", "input_sha256"} {
		if _, supplied := args[key]; supplied {
			return 400, invalid
		}
	}
	if _, _, err := spec.Normalize(args); err != nil {
		return 400, invalid
	}
	var inputs []h3Input
	for i, field := range fields {
		raw, supplied := args[field]
		if !supplied && i >= 2 {
			continue
		}
		id, _ := raw.(string)
		if !fixedMedia.MatchString(id) {
			return 400, invalid
		}
		inputs = append(inputs, h3Input{Kind: field, Purpose: field, ID: id})
	}
	if s.stopped(ctx) {
		return 409, errors.New("APP_STOPPED")
	}
	bound, status, err := s.resolveH3Inputs(ctx, p, project, name, inputs, nil)
	if err != nil {
		return status, err
	}
	fixed := map[string]any{}
	for _, b := range bound {
		args[b.Kind] = b.Native
		fixed[b.Kind] = b.ID
	}
	if name == "videolipsync.sync" {
		args["fixed_source_id"], args["fixed_audio_id"] = bound[0].ID, bound[1].ID
	} else {
		args[binding] = fixed
	}
	return 0, nil
}

func (s *Server) resolveH3Inputs(ctx context.Context, p principal, project, tool string, inputs []h3Input, params map[string]any) ([]h3Input, int, error) {
	unavailable := errors.New("VIDEO_BIND_UNAVAILABLE")
	endpoint, prefix := h3BridgeURL+"/internal/h3/bind", "VIDEO_H3"
	switch s.Profile.AppID {
	case "video-lipsync":
		endpoint, prefix = "http://video-mcp-server:8002/internal/lipsync/bind", "VIDEO_LIPSYNC"
	case "video-minimax-h3-motion-transfer":
		endpoint, prefix = "http://video-mcp-server:8003/internal/motion/bind", "VIDEO_MOTION"
	case "video-minimax-h3-character-swap":
		endpoint, prefix = "http://video-mcp-server:8004/internal/charswap/bind", "VIDEO_CHARSWAP"
	}
	token := os.Getenv(prefix + "_BIND_TOKEN")
	if len(token) < 32 || strings.ContainsAny(token, " \t\r\n") || token == os.Getenv(prefix+"_ARCHIVE_TOKEN") {
		return nil, 503, unavailable
	}
	payload := map[string]any{"tool": tool, "project_id": project, "inputs": inputs}
	if tool == "videoh3.interpolate" {
		payload["target_fps_num"] = params["target_fps_num"]
		payload["target_fps_den"] = params["target_fps_den"]
	}
	body, err := json.Marshal(payload)
	if err != nil || len(body) > 128<<10 {
		return nil, 400, invalidH3Input
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, 503, unavailable
	}
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-User-Id", p.UserID)
	req.Header.Set("X-Organization-Id", p.OrgID)
	client := http.Client{Transport: s.VideoTransport, Timeout: 3 * time.Minute, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	resp, err := client.Do(req)
	if err != nil {
		return nil, 503, unavailable
	}
	defer resp.Body.Close()
	switch resp.StatusCode {
	case http.StatusForbidden:
		return nil, 403, errors.New("PERMISSION_DENIED")
	case http.StatusBadRequest:
		return nil, 400, invalidH3Input
	case http.StatusOK:
	default:
		return nil, 503, unavailable
	}
	var reply struct {
		Project  string    `json:"project_id"`
		Tool     string    `json:"tool"`
		Bindings []h3Input `json:"bindings"`
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, (128<<10)+1))
	if err != nil || len(raw) > 128<<10 || json.Unmarshal(raw, &reply) != nil || reply.Project != project || reply.Tool != tool || len(reply.Bindings) != len(inputs) {
		return nil, 503, unavailable
	}
	for i, b := range reply.Bindings {
		if !nativeH3Input.MatchString(b.Native) {
			return nil, 503, unavailable
		}
		b.Native = ""
		if b != inputs[i] {
			return nil, 503, unavailable
		}
	}
	return reply.Bindings, 0, nil
}
