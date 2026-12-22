package profiles

import (
	"fmt"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
)

func imageGuideSchema() map[string]any {
	return map[string]any{
		"type": "array", "minItems": 1, "maxItems": 8,
		"description": "FastH3 only. Zero-based references.images and strictly increasing base frames, before any postprocessing.",
		"items": map[string]any{
			"type": "object", "additionalProperties": false, "required": []string{"image_index", "frame_index"},
			"properties": map[string]any{
				"image_index": map[string]any{"type": "integer", "minimum": 0, "maximum": 8},
				"frame_index": map[string]any{"type": "integer", "minimum": 0},
			},
		},
	}
}

// Retain the original image positions (including ordinary references). A malformed
// preceding image would otherwise be skipped when building engine conditions.
func normalizeImageGuides(params map[string]any, raw any, seconds int) ([]any, error) {
	if params["route"] != RouteFastH3 || params["image_guidance"] == "first_frame" || params["continuation_prompt"] != nil || seconds < 4 || seconds > 15 {
		return nil, fmt.Errorf("image_guides require FastH3 reference mode and a single 4-15 second shot")
	}
	refs, _ := params["references"].(map[string]any)
	images, _ := refs["images"].([]any)
	rows, ok := raw.([]any)
	if !ok || len(rows) < 1 || len(rows) > 8 || len(images) < 1 || len(images) > 9 {
		return nil, fmt.Errorf("image_guides require 1-8 anchors and 1-9 images")
	}
	for i, image := range images {
		item, _ := image.(map[string]any)
		if id, err := artifact(item, "artifact_id"); err != nil || id != item["artifact_id"] {
			return nil, fmt.Errorf("invalid references.images[%d] for image_guides", i)
		}
	}
	// Match h3_fasth3.contract.resolve_timing: the next 5+17k frame bucket.
	frames := 5 + ((seconds*24-5+16)/17)*17
	out := make([]any, 0, len(rows))
	last := -1
	for i, rawRow := range rows {
		row, ok := rawRow.(map[string]any)
		if !ok || len(row) != 2 || row["image_index"] == nil || row["frame_index"] == nil {
			return nil, fmt.Errorf("invalid image_guides[%d]", i)
		}
		image, err := intIn(row, "image_index", -1, 0, len(images)-1)
		if err != nil {
			return nil, fmt.Errorf("image_guides[%d]: %w", i, err)
		}
		frame, err := intIn(row, "frame_index", -1, last+1, frames-1)
		if err != nil {
			return nil, fmt.Errorf("image_guides[%d]: %w", i, err)
		}
		out = append(out, map[string]any{"image_index": image, "frame_index": frame})
		last = frame
	}
	return out, nil
}

// Admission must fail before a changed shot can claim an idempotency key or GPU.
func checkShotDelivery(p map[string]any, digest any) error {
	refs, _ := p["references"].(map[string]any)
	images, _ := refs["images"].([]any)
	if p["route"] != RouteFastH3 || p["quality_profile"] != "fasth3-nvfp4" || p["image_guidance"] != nil || p["continuation_prompt"] != nil ||
		len(refs) != 1 || len(images) < 2 || len(images) > 9 {
		return fmt.Errorf("invalid FastH3 shot references or route")
	}
	ids := make([]string, len(images))
	for i, image := range images {
		item, _ := image.(map[string]any)
		id, err := artifact(item, "artifact_id")
		if err != nil || id != item["artifact_id"] {
			return fmt.Errorf("invalid shot reference at %d", i)
		}
		ids[i] = id
	}
	return engine.VerifyShotDelivery(digest, p["prompt"].(string), p["duration_seconds"], p["seed"], p["aspect_ratio"], ids, p["image_guides"])
}
