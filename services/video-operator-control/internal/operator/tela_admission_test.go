package operator_test

import (
	"encoding/json"
	"maps"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/tela"
)

// Only the private copy is ever modified. All requests stay inside the test server.
func TestTelaMissingWeights(t *testing.T) {
	inv := tela.Inventory{Version: "0.5.22", GPU: "fixture", Driver: "test", Models: map[string]tela.Model{}}
	if path := os.Getenv("TELA_TEST_INVENTORY"); path != "" {
		var err error
		inv, err = tela.Read(path)
		if err != nil {
			t.Fatal(err)
		}
		t.Log("mounted inventory", inv.Version, inv.Revision())
	} else {
		for k := range tela.ModelFiles {
			inv.Models[k] = tela.Model{Available: true, SHA256: strings.Repeat("a", 64)}
		}
	}
	path := filepath.Join(t.TempDir(), "inventory.json")
	save := func(x tela.Inventory) {
		raw, err := json.Marshal(x)
		if err != nil {
			t.Fatal(err)
		}
		if err = os.WriteFile(path, raw, 0600); err != nil {
			t.Fatal(err)
		}
	}
	save(inv)
	profile := profiles.TelaProfile(path)
	stopped := false
	s, j := newServer(profile, profiles.SingleStagePlanner(profile.Workloads[0]), &stopped)
	mockVideo(t, s)
	s.ProjectACL = allowProject{}
	s.VerifyTelaCache = func(_, _, _ string) (string, error) {
		t.Fatal("input accessed before model validation")
		return "", nil
	}
	hdr := map[string]string{"X-User-Id": "fixture", "X-Organization-Id": "fixture", "X-Project-Id": "fixture"}
	groups := map[string]string{"T2VA": "fl2va", "I2VA": "fl2va", "FL2VA": "fl2va", "Extend": "fl2va", "REF2VA": "ref2va", "Dub": "ref2va", "FaceFix": "ref2va", "Inpaint": "ref2va"}
	checked := 0
	for _, mode := range tela.Modes {
		family := groups[mode]
		a := map[string]any{"mode": mode, "version": inv.Version, "revision": inv.Revision(), "seed": 1489, "prompt": "A boat"}
		switch mode {
		case "FaceFix", "Inpaint":
			a["source"] = "clip"
			a["mask"] = "mask"
			a["denoise"] = 0.55
		case "Dub":
			a["source"] = "clip"
		default:
			a["width"] = 1280
			a["height"] = 704
			a["seconds"] = 5
			switch mode {
			case "FL2VA":
				a["last"] = "last"
				fallthrough
			case "I2VA":
				a["first"] = "first"
			case "Extend":
				a["source"] = "clip"
			case "REF2VA":
				a["reference"] = "image"
			}
		}
		for role := range tela.InputKinds() {
			if _, ok := a[role]; ok {
				a[role] = "vfa1_019abcd0-0000-7000-8000-000000000001"
			}
		}
		if _, _, err := profile.Tools[0].Normalize(a); err != nil {
			t.Fatalf("%s baseline: %v", mode, err)
		}
		for _, missing := range []string{family, family + "_lora", "audio_vae", "video_vae", "text_encoder"} {
			copy := inv
			copy.Models = maps.Clone(inv.Models)
			delete(copy.Models, missing)
			save(copy)
			a["revision"] = copy.Revision()
			want := "missing or unverified model: " + missing
			caps := profile.Capabilities().(map[string]any)
			if caps["blocked"].(map[string]string)[mode] != want {
				t.Fatal(mode, missing)
			}
			body, err := json.Marshal(map[string]any{"tool": "tela.render", "idempotencyKey": mode + "-" + missing, "arguments": a})
			if err != nil {
				t.Fatal(err)
			}
			res := do(s, "POST", "/api/v1/tasks", string(body), hdr)
			if res.Code != 400 || !strings.Contains(res.Body.String(), want) {
				t.Fatal(mode, missing, res.Code)
			}
			if len(j.Snapshot()) != 0 || len(s.Ledger.List("fixture", "fixture")) != 0 {
				t.Fatal("unexpected scheduling")
			}
			checked++
		}
		save(inv)
		t.Log(mode, "5 missing dependencies rejected")
	}
	if checked != 40 {
		t.Fatal(checked)
	}
	t.Log("40 rejected, 0 tasks, 0 runner calls")
}
