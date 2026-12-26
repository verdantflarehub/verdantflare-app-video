package operator_test

import (
	"context"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
	"strings"
	"testing"
)

func TestFixedMotionReplay(t *testing.T) {
	p := profiles.MotionTransferProfile()
	stopped := false
	s, _ := newServer(p, profiles.SingleStagePlanner(p.Workloads[0]), &stopped)
	s.ProjectACL = allowProject{}
	s.VerifyTelaCache = func(string, string, string) (string, error) { return strings.Repeat("a", 64), nil }
	s.ProbeMotion = func(context.Context, string, string) (map[string]any, error) {
		return map[string]any{"frames": 336}, nil
	}
	fixed := map[string]any{"source_artifact_id": "vfa1_019b1234-4321-7123-8123-123456789abc"}
	args := map[string]any{"project_id": "mine", "request_id": "fixed", "source_artifact_id": "dance", "character_image_artifact_id": "target", "fixed_motion_inputs": fixed}
	send := func() int { return do(s, "POST", "/mcp", mcpCall("h3motion.transfer", args), forwardedUser).Code }
	fixed["character_image_artifact_id"] = "vfa1_019b1234-4321-7123-8123-123456789abd"
	if send() != 409 {
		t.Fatal("recipe gate")
	}
	s.MotionValidationProject = "mine"
	delete(fixed, "character_image_artifact_id")
	if send() != 400 {
		t.Fatal("partial binding")
	}
	fixed["character_image_artifact_id"] = "vfa1_019b1234-4321-7123-8123-123456789abd"
	if send() != 200 || send() != 200 {
		t.Fatal("retry rejected")
	}
	rows := s.Ledger.List("org-1", "mine")
	if len(rows) != 1 || !rows[0].ArchivePending || !rows[0].ArchiveOnResult || len(rows[0].FixedInputs) != 2 {
		t.Fatal("missing roles")
	}
	fixed["character_image_artifact_id"] = "vfa1_019b1234-4321-7123-8123-123456789abe"
	if send() != 409 {
		t.Fatal("changed character accepted")
	}
}
