package profiles

import (
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
	"testing"
)

func TestContinuationPlanner(t *testing.T) {
	tool := EngineClusterProfile().Tools[0]
	args := map[string]any{"prompt": "rain", "continuation_prompt": "walk", "duration_seconds": 10,
		"references": map[string]any{"images": []any{map[string]any{"artifact_id": "portrait"}}}}
	p, _, err := tool.Normalize(args)
	if err != nil {
		t.Fatal(err)
	}
	stages, err := EngineClusterPlanner(EngineClusterWorkloads())(operator.Task{Tool: "videoh3.generate", ProjectID: "project", Params: p})
	if err != nil || len(stages) != 1 || stages[0].Payload["continuation_prompt"] != "walk" {
		t.Fatal("lost continuation")
	}
	args["image_guides"] = []any{}
	if _, _, err := tool.Normalize(args); err == nil {
		t.Fatal("conflicting guides")
	}
}

func TestH3FirstFrameNormalization(t *testing.T) {
	profile := EngineClusterProfile()
	tool := profile.Tools[0]
	for _, guidance := range []any{nil, "reference", "first_frame", "wrong", 3} {
		args := map[string]any{"prompt": "test", "image_guidance": guidance,
			"references": map[string]any{"images": []any{
				map[string]any{"artifact_id": "opening", "purpose": "opening"},
				map[string]any{"artifact_id": "identity", "purpose": "identity"}}}}
		normalized, _, err := tool.Normalize(args)
		invalid := guidance == "wrong" || guidance == 3
		if invalid {
			if err == nil {
				t.Fatalf("invalid guidance accepted: %v", guidance)
			}
			continue
		}
		if err != nil {
			t.Fatal(err)
		}
		if guidance == nil {
			if _, exists := normalized["image_guidance"]; exists {
				t.Fatal("missing guidance should remain absent")
			}
		} else if normalized["image_guidance"] != guidance {
			t.Fatalf("guidance dropped: %v", normalized)
		}
		refs := normalized["references"].(map[string]any)["images"].([]any)
		if len(refs) != 2 || refs[0].(map[string]any)["artifact_id"] != "opening" {
			t.Fatal("reference order changed")
		}
	}
}

func TestH3NormalizedFirstFrameReachesPlanner(t *testing.T) {
	p, _, err := EngineClusterProfile().Tools[0].Normalize(map[string]any{"prompt": "test", "image_guidance": "first_frame"})
	if err != nil {
		t.Fatal(err)
	}
	stages, err := EngineClusterPlanner(EngineClusterWorkloads())(operator.Task{Tool: "videoh3.generate", ProjectID: "project", Params: p})
	if err != nil || len(stages) != 1 {
		t.Fatalf("stages=%v err=%v", stages, err)
	}
	if stages[0].Payload["image_guidance"] != "first_frame" {
		t.Fatal("planner dropped first-frame guidance")
	}
}
