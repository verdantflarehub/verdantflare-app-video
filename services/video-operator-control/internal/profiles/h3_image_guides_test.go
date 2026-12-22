package profiles

import (
	"encoding/json"
	"reflect"
	"testing"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
)

func anchor(index, frame any) map[string]any {
	return map[string]any{"image_index": index, "frame_index": frame}
}

func timedInput(guides any) map[string]any {
	return map[string]any{"prompt": "turn", "duration_seconds": 5, "image_guides": guides,
		"references": map[string]any{"images": []any{
			map[string]any{"artifact_id": "lead"}, map[string]any{"artifact_id": "back"}, map[string]any{"artifact_id": "front"}}}}
}

func TestH3TimedReferences(t *testing.T) {
	tool := EngineClusterProfile().Tools[0]
	// Five seconds resolve to 124 base frames, independently of later interpolation.
	guides := []any{anchor(2, 0), anchor(1, 56), anchor(2, 123)}
	args := timedInput(guides)
	encoded, _ := json.Marshal(args)
	var wire map[string]any
	if err := json.Unmarshal(encoded, &wire); err != nil {
		t.Fatal(err)
	}
	params, _, err := tool.Normalize(wire)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(params["image_guides"], guides) {
		t.Fatalf("guide normalization: %v", params["image_guides"])
	}
	stages, err := EngineClusterPlanner(EngineClusterWorkloads())(operator.Task{Tool: tool.Name, ProjectID: "test", Params: params})
	if err != nil || len(stages) != 1 || !reflect.DeepEqual(stages[0].Payload["image_guides"], guides) {
		t.Fatalf("lost guide at planner: %v", err)
	}
	props := tool.InputSchema["properties"].(map[string]any)
	if props["image_guides"] == nil {
		t.Fatal("guide schema not advertised")
	}
	without := timedInput(nil)
	p1, _, err := tool.Normalize(without)
	if err != nil {
		t.Fatal(err)
	}
	delete(without, "image_guides")
	p2, _, err := tool.Normalize(without)
	if err != nil || !reflect.DeepEqual(p1, p2) || reflect.DeepEqual(params, p2) {
		t.Fatal("missing guide must be equivalent to null only")
	}
	b, _, err := tool.Normalize(timedInput([]any{anchor(2, 0), anchor(1, 57), anchor(2, 123)}))
	if err != nil || reflect.DeepEqual(params, b) {
		t.Fatal("retiming must change normalized inputs")
	}
}

func TestH3InvalidTimedReferences(t *testing.T) {
	tool := EngineClusterProfile().Tools[0]
	guides := []any{anchor(1, 2)}
	for name, invalid := range map[string]any{
		"notList": true, "empty": []any{}, "wrongRow": []any{false}, "extra": []any{map[string]any{"image_index": 1, "frame_index": 2, "url": "x"}},
		"null": []any{anchor(0, nil)}, "fraction": []any{anchor(1, 1.5)}, "flag": []any{anchor(false, 0)}, "string": []any{anchor(0, "4")},
		"negative": []any{anchor(0, -1)}, "outside": []any{anchor(0, 124)}, "missingImage": []any{anchor(3, 0)},
		"sameFrame": []any{anchor(0, 2), anchor(1, 2)}, "reversed": []any{anchor(0, 3), anchor(1, 2)},
		"tooMany": []any{anchor(0, 0), anchor(0, 1), anchor(0, 2), anchor(0, 3), anchor(0, 4), anchor(0, 5), anchor(0, 6), anchor(0, 7), anchor(0, 8)},
	} {
		if _, _, err := tool.Normalize(timedInput(invalid)); err == nil {
			t.Errorf("accepted %s", name)
		}
	}
	for key, value := range map[string]any{"route": RouteSingularity, "image_guidance": "first_frame", "duration_seconds": 16,
		"references": map[string]any{"images": []any{nil, map[string]any{"artifact_id": "second"}}}} {
		args := timedInput(guides)
		args[key] = value
		if _, _, err := tool.Normalize(args); err == nil {
			t.Errorf("accepted %s", key)
		}
	}
}

func TestShotPreviewDeliveryAdmission(t *testing.T) {
	// Python Video delivery_digest vector. Deliberately independent of Go encoding.
	const expected = "9cdb5365687c51e79f0c011c34f80a40e347947a9c3794b7e8a9de66a7f1b890"
	tool := EngineClusterProfile().Tools[0]
	args := timedInput([]any{anchor(1, 12)})
	args["quality_profile"] = "fasth3-nvfp4"
	args["aspect_ratio"] = "16:9"
	args["shot_delivery_sha256"] = expected
	params, _, err := tool.Normalize(args)
	if err != nil || params["shot_delivery_sha256"] != expected {
		t.Fatalf("lost preview checksum: %v", err)
	}
	stages, err := EngineClusterPlanner(EngineClusterWorkloads())(operator.Task{Tool: tool.Name, ProjectID: "test", Params: params})
	if err != nil || len(stages) != 1 || stages[0].Payload["shot_delivery_sha256"] != expected {
		t.Fatalf("lost delivery check in planning: %v", err)
	}
	for k, v := range map[string]any{"prompt": "other", "seed": 8, "duration_seconds": 4, "aspect_ratio": "1:1", "image_guides": nil,
		"shot_delivery_sha256": false, "image_guidance": "reference", "references": map[string]any{"images": []any{map[string]any{"artifact_id": "back"}, map[string]any{"artifact_id": "lead"}}}} {
		old, exists := args[k]
		args[k] = v
		if _, _, err := tool.Normalize(args); err == nil {
			t.Errorf("accepted changed %s", k)
		}
		if exists {
			args[k] = old
		} else {
			delete(args, k)
		}
	}
}
