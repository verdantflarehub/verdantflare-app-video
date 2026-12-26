package operator_test

import (
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
	"strings"
	"testing"
)

func TestFixedLipSyncReplay(t *testing.T) {
	stopped := false
	p := profiles.LipSyncProfile()
	s, _ := newServer(p, profiles.SingleStagePlanner(p.Workloads[0]), &stopped)
	s.ProjectACL = allowProject{}
	s.VerifyTelaCache = func(string, string, string) (string, error) { return strings.Repeat("a", 64), nil }
	const src = "vfa1_019b1234-4321-7123-8123-123456789abc"
	const audio = "vfa1_019b1234-4321-7123-8123-123456789abd"
	args := map[string]any{"source_video_artifact_id": "art_" + strings.Repeat("a", 32), "audio_artifact_id": "art_" + strings.Repeat("b", 32), "project_id": "mine", "request_id": "fixed", "fixed_source_id": src}
	submit := func() int { return do(s, "POST", "/mcp", mcpCall("videolipsync.sync", args), forwardedUser).Code }
	if submit() != 400 {
		t.Fatal("accepted partial binding")
	}
	args["fixed_audio_id"] = audio
	if submit() != 200 || submit() != 200 {
		t.Fatal("retry rejected")
	}
	rows := s.Ledger.List("org-1", "mine")
	if len(rows) != 1 || !rows[0].ArchivePending || !rows[0].ArchiveOnResult || rows[0].FixedInputs["audio"] != audio || rows[0].FixedInputs["source"] != src {
		t.Fatal("missing binding")
	}
	args["fixed_audio_id"] = audio[:len(audio)-1] + "e"
	if submit() != 409 {
		t.Fatal("audio changed")
	}
}
