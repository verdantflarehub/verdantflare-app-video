package tela

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func fixture() Inventory {
	inv := Inventory{Version: "0.5.22", GPU: "RTX 5090", Driver: "test", Models: map[string]Model{}}
	for _, k := range []string{"fl2va_lora", "ref2va_lora", "fl2va", "ref2va", "video_vae", "audio_vae", "text_encoder"} {
		inv.Models[k] = Model{strings.Repeat("a", 64), true}
	}
	return inv
}
func TestModes(t *testing.T) {
	for _, mode := range Modes {
		t.Run(mode, func(t *testing.T) {
			a := map[string]any{"revision": fixture().Revision(), "version": "0.5.22", "mode": mode, "seed": 42, "prompt": "A boat"}
			switch mode {
			case "Dub":
				a["source"] = "clip"
			case "FaceFix", "Inpaint":
				a["source"] = "clip"
				a["mask"] = "mask"
				a["denoise"] = .55
			default:
				a["width"] = 1344
				a["height"] = 768
				a["seconds"] = 5
				switch mode {
				case "FL2VA":
					a["last"] = "end"
					fallthrough
				case "I2VA":
					a["first"] = "start"
				case "REF2VA":
					a["reference"] = "picture"
				case "Extend":
					a["source"] = "clip"
				}
			}
			out, _, err := Validate(fixture(), a)
			if err != nil {
				t.Fatal(err)
			}
			argv, err := RenderArgs(out, true, 73)
			if err != nil {
				t.Fatal(err)
			}
			cmd := strings.Join(argv, " ")
			if !strings.Contains(cmd, "--prompt @prompt.txt -o output.mp4") || strings.Contains(cmd, "A boat") {
				t.Fatal(cmd)
			}
			if mode == "Extend" && !strings.Contains(cmd, "--frames 209") {
				t.Fatal(cmd)
			}
			if mode == "FaceFix" && (!strings.Contains(cmd, "--mask mask.png") || strings.Count(cmd, "--denoise") != 1) {
				t.Fatal(cmd)
			}
			if a["seconds"] != nil && out["frames"] != 124 {
				t.Fatal(out)
			}
			for _, k := range required[mode] {
				bad := maps.Clone(a)
				delete(bad, k)
				if _, _, err := Validate(fixture(), bad); err == nil {
					t.Fatal("accepted missing", k)
				}
			}
		})
	}
}
func TestBoundary(t *testing.T) {
	inv := fixture()
	a := map[string]any{"revision": fixture().Revision(), "version": inv.Version, "mode": "T2VA", "prompt": "A boat", "width": 1280, "height": 704, "seconds": 3, "seed": 1}
	for sec, want := range map[int]int{3: 73, 5: 124, 10: 243, 15: 362} {
		a["seconds"] = sec
		got, _, err := Validate(inv, a)
		if err != nil || got["frames"] != want {
			t.Fatal(sec, got, err)
		}
	}
	for k, v := range map[string]any{"version": "0.5.18", "width": 1281, "height": 0, "seed": 1.2, "prompt": "@file", "unknown": 1, "seconds": -1, "source": "../path", "mode": "unsupported"} {
		b := maps.Clone(a)
		b[k] = v
		if _, _, e := Validate(inv, b); e == nil {
			t.Fatal(k)
		}
	}
	delete(inv.Models, "fl2va")
	if _, _, e := Validate(inv, a); e == nil || !strings.Contains(e.Error(), "fl2va") {
		t.Fatal(e)
	}
}
func TestInventory(t *testing.T) {
	p := filepath.Join(t.TempDir(), "catalog.json")
	if _, e := Read(p); e == nil {
		t.Fatal("missing manifest")
	}
	b, _ := json.Marshal(fixture())
	if err := os.WriteFile(p, b, 0600); err != nil {
		t.Fatal(err)
	}
	if inv, e := Read(p); e != nil || inv.Version != "0.5.22" {
		t.Fatal(e)
	}
}

func TestCrushInputs(t *testing.T) {
	params := map[string]any{"example": "crush"}
	inputs := map[string]any{"source": CrushVideo, "reference": CrushSheet}
	if err := VerifyExample(params, inputs); err != nil {
		t.Fatal(err)
	}
	for k := range inputs {
		bad := maps.Clone(inputs)
		bad[k] = strings.Repeat("a", 64)
		if err := VerifyExample(params, bad); err == nil || !strings.Contains(err.Error(), k) {
			t.Fatal(k)
		}
	}
	if fixture().ExampleProblem() == "" {
		t.Fatal("allowed case without permission or prompt")
	}
}

func TestExtendNeedsFLWeights(t *testing.T) {
	inv := fixture()
	delete(inv.Models, "ref2va")
	if _, err := inv.Weights("Extend"); err != nil {
		t.Fatal(err)
	}
	delete(inv.Models, "fl2va_lora")
	if _, err := inv.Weights("Extend"); err == nil {
		t.Fatal("missing extension LoRA")
	}
}

func TestModelReplacement(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, ModelFiles["ref2va"])
	if e := os.MkdirAll(filepath.Dir(path), 0700); e != nil {
		t.Fatal(e)
	}
	weights := map[string]string{"ref2va": fmt.Sprintf("%x", sha256.Sum256([]byte("a")))}
	for _, v := range []string{"a", "b"} {
		if e := os.WriteFile(path, []byte(v), 0600); e != nil {
			t.Fatal(e)
		}
		if e := VerifyModels(t.Context(), root, weights); (e == nil) != (v == "a") {
			t.Fatal(e)
		}
	}
}

func TestExtendLock(t *testing.T) {
	for _, n := range []int{0, 5, 22, 38, 39, 40, 73, 90, 124, 141, 192} {
		for _, audio := range []bool{true, false} {
			valid := n == 39 || n == 90 || n == 141 || n == 192 || (!audio && (n == 5 || n == 22 || n == 73 || n == 124))
			if (ValidateExtend(n, audio) == nil) != valid {
				t.Errorf("frames=%d audio=%t", n, audio)
			}
		}
	}
}

func TestControlledWindows(t *testing.T) {
	a := map[string]any{"mode": "I2VA", "first": "frame", "prompt": "A lake", "version": "0.5.22", "revision": fixture().Revision(), "width": 1280, "height": 704, "seconds": 20, "seed": 1489}
	for _, n := range []any{124, 209.0, 0, 125, "124", 124.5, nil} {
		a["window_frames"] = n
		out, _, err := Validate(fixture(), a)
		if n != 124 && n != 209.0 {
			if err == nil {
				t.Fatal(n)
			}
			continue
		}
		if err != nil {
			t.Fatal(err)
		}
		cmd, e := RenderArgs(out, false, 0)
		if e != nil || !strings.Contains(strings.Join(cmd, " "), fmt.Sprint("--window-frames ", n, " --window-overlap 22")) {
			t.Fatal(cmd, e)
		}
	}
	a["mode"] = "T2VA"
	delete(a, "first")
	a["window_frames"] = 124
	if _, _, err := Validate(fixture(), a); err == nil {
		t.Fatal("unsupported mode")
	}
}

func TestCrushCalibration(t *testing.T) {
	a := map[string]any{"mode": "REF2VA", "version": "0.5.22", "seed": 1489, "example": "crush", "source": "guide", "reference": "sheet", "frames": 73.0}
	args, err := RenderArgs(a, false, 73)
	if err != nil {
		t.Fatal(err)
	}
	cmd := strings.Join(args, " ")
	for _, s := range []string{"--size 0.92mp", "--frames 73", "--ref reference.png:0.92mp", "--ref source.mp4", "--audio forced", "--seed 1489", "--knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"} {
		if strings.Count(cmd, s) != 1 {
			t.Fatalf("missing or duplicate %s", s)
		}
	}
	if _, err = RenderArgs(a, false, 72); err == nil {
		t.Fatal("accepted wrong clip length")
	}
	delete(a, "example")
	delete(a, "frames")
	args, err = RenderArgs(a, false, 73)
	if err != nil || strings.Contains(strings.Join(args, " "), "--knots") {
		t.Fatal("changed ordinary REF2VA")
	}
}
func TestOrderedReferences(t *testing.T) {
	a := map[string]any{"revision": fixture().Revision(), "version": "0.5.22", "mode": "REF2VA", "seed": 42, "prompt": "@图像2 跟随 @视频1 使用 @音频1", "reference": "a", "reference_2": "b", "source": "c", "source_2": "d", "audio": "e"}
	p, _, err := Validate(fixture(), a)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := EnginePrompt(p)
	if err != nil || prompt != "<Picture 2> 跟随 <Video 1> 使用 <Audio 1>" {
		t.Fatal(prompt, err)
	}
	args, err := RenderArgs(p, false, 73)
	if err != nil || !strings.Contains(strings.Join(args, " "), "--ref reference.png:0.92mp --ref reference_2.png:0.92mp --ref source.mp4 --ref source_2.mp4 --ref audio.wav --audio generate") {
		t.Fatal(args, err)
	}
	delete(a, "reference")
	if _, _, err := Validate(fixture(), a); err == nil {
		t.Fatal("gap accepted")
	}
	delete(a, "reference_2")
	if _, _, err := Validate(fixture(), a); err == nil {
		t.Fatal("dangling mention")
	}
	a["mode"] = "Extend"
	if _, _, err := Validate(fixture(), a); err == nil {
		t.Fatal("wrong mode")
	}
}
