package operator

import "testing"

func TestH3ImageReceiptReflectsAcceptedOrder(t *testing.T) {
	refs := map[string]any{"images": []any{
		map[string]any{"artifact_id": "opening", "purpose": "opening"},
		map[string]any{"artifact_id": "face", "purpose": "identity"}},
		"videos": []any{}, "audios": []any{}}
	task := Task{Tool: "videoh3.generate", ProjectID: "project", IdempotencyKey: "request",
		Route: "h3-singularity", Params: map[string]any{
		"references": refs, "image_guidance": "first_frame"}}
	if publicTask(task)["reference_mapping"] != nil {
		t.Fatal("native reference exposed")
	}
	out := taskResponse(task, true)
	if out["project_id"] != task.ProjectID || out["request_id"] != task.IdempotencyKey || out["route"] != task.Route {
		t.Fatal("missing H3 task identity")
	}
	if out["image_guidance"] != "first_frame" {
		t.Fatal("lost guidance receipt")
	}
	mapping := out["reference_mapping"].([]map[string]any)
	if len(mapping) != 2 || mapping[0]["artifact_id"] != "opening" || mapping[1]["tag"] != "<Picture 2>" {
		t.Fatal(mapping)
	}
	refs["audios"] = []any{map[string]any{"artifact_id": "audio"}}
	if _, exists := taskResponse(task, true)["reference_mapping"]; exists {
		t.Fatal("must not guess audio mapping")
	}
	refs["audios"] = []any{}
	refs["videos"] = []any{map[string]any{"artifact_id": "video"}}
	if _, exists := taskResponse(task, true)["reference_mapping"]; exists {
		t.Fatal("must not guess embedded audio mapping")
	}
}

func TestH3ReplayDoesNotClaimHistoricalOutput(t *testing.T) {
	ledger := NewLedger("vec")
	historical := Task{Tool: "videoh3.generate", AppID: "video-engine-cluster", OrganizationID: "org",
		ProjectID: "project", IdempotencyKey: "original", ParamsDigest: "same"}
	first, _, err := ledger.CreateOrReplay(historical)
	if err != nil {
		t.Fatal(err)
	}
	historical.ArchiveOnResult = true
	replay, reused, err := ledger.CreateOrReplay(historical)
	if err != nil || !reused || replay.TaskID != first.TaskID || replay.ArchiveOnResult {
		t.Fatal("replay changed historical eligibility")
	}
}
