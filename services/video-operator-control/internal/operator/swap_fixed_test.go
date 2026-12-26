package operator_test

import (
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
	"strings"
	"testing"
)

func TestFixedSwapReplay(t *testing.T) {
	p := profiles.CharSwapProfile()
	stopped := false
	s, _ := newServer(p, profiles.SingleStagePlanner(p.Workloads[0]), &stopped)
	s.ProjectACL = allowProject{}
	s.VerifyTelaCache = func(string, string, string) (string, error) { return strings.Repeat("a", 64), nil }
	fixed := map[string]any{"source_artifact_id": "vfa1_019b1234-4321-7123-8123-123456789abc"}
	args := map[string]any{"project_id": "mine", "prompt": "replace actor", "request_id": "fixed", "source_artifact_id": "dance", "character_image_artifact_id": "target", "fixed_swap_inputs": fixed}
	send := func() int { return do(s, "POST", "/mcp", mcpCall("h3charswap.swap", args), forwardedUser).Code }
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
