package profiles

import "testing"

func TestMotionTransferReferenceRoles(t *testing.T) {
	p, ok := ByAppID(MotionTransferAppID)
	if !ok || p.TaskPrefix != "hmt" || p.Tools[0].Name != "h3motion.transfer" {
		t.Fatal("motion transfer profile unavailable")
	}
	args := map[string]any{"source_artifact_id": "dance-a", "character_image_artifact_id": "shuning"}
	check := func(wantOK bool) {
		t.Helper()
		params, source, err := p.Tools[0].Normalize(args)
		if (err == nil) != wantOK {
			t.Fatalf("Normalize(%v): %v", args, err)
		}
		if wantOK && (source != "dance-a" || params["character_image_artifact_id"] != "shuning") {
			t.Fatal(params)
		}
	}
	check(true)
	args["environment_mode"] = "reference_image"
	check(false)
	args["environment_image_artifact_id"] = "studio-background"
	check(true)
	args["environment_mode"] = "model_default"
	check(false)
}
