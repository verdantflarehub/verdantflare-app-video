package engine

import "testing"

func TestCheckOutboundShot(t *testing.T) {
	const digest = "9cdb5365687c51e79f0c011c34f80a40e347947a9c3794b7e8a9de66a7f1b890"
	const base = "http://offline.invalid"
	const worker = "video-minimax-h3-fasth3"
	refs := []map[string]any{}
	for _, id := range []string{"lead", "back", "front"} {
		refs = append(refs, map[string]any{"type": "image", "uri": base + "/runtime-artifacts/" + id + "/content"})
	}
	guide := map[string]any{"image_index": float64(1), "frame_index": float64(12)}
	body := map[string]any{"prompt": "turn", "seconds": 5, "seed": 7, "quality_profile": "fasth3-nvfp4", "num_inference_steps": 8,
		"conditions": refs, "target": map[string]any{"aspect_ratio": "16:9"}, "image_guides": []any{guide}}
	if err := checkEngineShot(digest, body, worker, base); err != nil {
		t.Fatal(err)
	}
	check := func() {
		t.Helper()
		if checkEngineShot(digest, body, worker, base) == nil {
			t.Fatal("accepted changed engine request")
		}
	}
	refs[0], refs[2] = refs[2], refs[0]
	check()
	refs[0], refs[2] = refs[2], refs[0]
	guide["frame_index"] = 13
	check()
	delete(body, "image_guides")
	check()
}
