package operator_test

import (
	"encoding/json"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/tela"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestTelaAdmission(t *testing.T) {
	path := filepath.Join(t.TempDir(), "env.json")
	profile := profiles.TelaProfile(path)
	stopped := false
	s, j := newServer(profile, profiles.SingleStagePlanner(profile.Workloads[0]), &stopped)
	s.ProjectACL = allowProject{}
	s.VerifyInput = func(project, id, kind string) (string, error) { t.Fatalf("unexpected input %s", id); return "", nil }
	hdr := map[string]string{"X-User-Id": "u1", "X-Organization-Id": "org-1", "X-Project-Id": "prj"}
	args := map[string]any{"version": "0.5.22", "mode": "T2VA", "width": 1280, "height": 704, "seed": 42, "prompt": "A boat", "seconds": 5}
	post := func(want int, field string) {
		body, e := json.Marshal(map[string]any{"tool": "tela.render", "idempotencyKey": "sample-key", "arguments": args})
		if e != nil {
			t.Fatal(e)
		}
		got := do(s, "POST", "/api/v1/tasks", string(body), hdr)
		if got.Code != want || !strings.Contains(got.Body.String(), field) {
			t.Fatalf("%d %s", got.Code, got.Body.String())
		}
	}
	post(400, "inventory")
	inv := tela.Inventory{Version: "0.5.22", GPU: "5090", Driver: "test", Models: map[string]tela.Model{}}
	save := func() {
		raw, e := json.Marshal(inv)
		if e != nil {
			t.Fatal(e)
		}
		if err := os.WriteFile(path, raw, 0600); err != nil {
			t.Fatal(err)
		}
	}
	save()
	post(400, "fl2va")
	for _, k := range []string{"fl2va_lora", "ref2va_lora", "fl2va", "video_vae", "audio_vae", "text_encoder"} {
		inv.Models[k] = tela.Model{Available: true, SHA256: strings.Repeat("f", 64)}
	}
	save()
	post(400, "revision")
	args["revision"] = inv.Revision()
	args["width"] = 1281
	post(400, "width")
	if log := j.Snapshot(); len(log) != 0 {
		t.Fatal(log)
	}
	args["width"] = 1280
	post(201, "tela.render")
	post(200, "tela.render")
	if len(j.Snapshot()) == 0 {
		t.Fatal("runner not invoked")
	}
}
