// Package tela validates requests against a locally mounted, read-only release inventory.
// Catalog checks never call the GPU runtime or read weights into the control process.
package tela

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"regexp"
	"strings"
)

type Inventory struct {
	Node        string `json:"node"`
	FreeMiB     int    `json:"freeMiB"`
	SampledAt   string `json:"sampledAt"`
	CrushPrompt string `json:"crushPrompt,omitempty"`
	RightsRef   string `json:"rightsRef,omitempty"`

	Version string           `json:"version"`
	GPU     string           `json:"gpu"`
	Driver  string           `json:"driver"`
	Models  map[string]Model `json:"models"`
}
type Model struct {
	SHA256    string `json:"sha256"`
	Available bool   `json:"available"`
}

var Modes = []string{"T2VA", "I2VA", "FL2VA", "REF2VA", "Extend", "Dub", "Inpaint", "FaceFix"}
var digest = regexp.MustCompile("^[0-9a-f]{64}$")
var version = regexp.MustCompile("^[0-9]+[.][0-9]+[.][0-9]+$")
var required = map[string][]string{
	"T2VA": {}, "I2VA": {"first"}, "FL2VA": {"first", "last"}, "REF2VA": {},
	"Extend": {"source"}, "Dub": {"source"}, "Inpaint": {"source", "mask"}, "FaceFix": {"source", "mask"},
}

func Read(path string) (Inventory, error) {
	var inv Inventory
	raw, err := os.ReadFile(path)
	if err != nil || json.Unmarshal(raw, &inv) != nil || !version.MatchString(inv.Version) || strings.TrimSpace(inv.GPU) == "" || strings.TrimSpace(inv.Driver) == "" {
		return Inventory{}, errors.New("environment inventory unavailable")
	}
	return inv, nil
}
func (inv Inventory) Weights(mode string) (map[string]string, error) {
	if inv.Version != "0.5.22" {
		return nil, errors.New("unsupported engine version: " + inv.Version)
	}
	if _, ok := required[mode]; !ok {
		return nil, errors.New("unsupported mode")
	}
	dit := "ref2va"
	if mode == "T2VA" || mode == "I2VA" || mode == "FL2VA" || mode == "Extend" {
		dit = "fl2va"
	}
	out := map[string]string{}
	for _, key := range []string{dit, dit + "_lora", "text_encoder", "video_vae", "audio_vae"} {
		m := inv.Models[key]
		if !m.Available || !digest.MatchString(m.SHA256) {
			return nil, fmt.Errorf("missing or unverified model: %s", key)
		}
		out[key] = m.SHA256
	}
	return out, nil
}

func Validate(inv Inventory, a map[string]any) (map[string]any, string, error) {
	reject := func(field string) (map[string]any, string, error) { return nil, "", fmt.Errorf("invalid %s", field) }
	mode, _ := a["mode"].(string)
	weights, e := inv.Weights(mode)
	if e != nil {
		return nil, "", e
	}
	if a["revision"] != inv.Revision() {
		return reject("model revision")
	}
	if a["version"] != inv.Version {
		return reject("version")
	}
	prompt, _ := a["prompt"].(string)
	trimmed := strings.TrimSpace(prompt)
	prefix := mention.FindStringIndex(trimmed)
	if trimmed == "" || (strings.HasPrefix(trimmed, "@") && (mode != "REF2VA" || prefix == nil || prefix[0] != 0)) || strings.ContainsRune(prompt, 0) {
		return reject("prompt")
	}
	out := map[string]any{"prompt": prompt, "mode": mode, "version": inv.Version, "weights": weights}
	if len([]rune(prompt)) > 8192 {
		return reject("prompt")
	}
	allow := map[string]bool{"revision": true, "example": true, "mode": true, "project_id": true, "version": true, "seed": true, "prompt": true}
	for _, field := range required[mode] {
		allow[field] = true
		if _, ok := a[field]; !ok {
			return reject(field)
		}
	}
	if mode == "REF2VA" || mode == "FaceFix" {
		allow["reference"] = true
	}
	if mode == "REF2VA" {
		allow["source"] = true
		if a["source"] == nil && a["reference"] == nil && a["audio"] == nil {
			return reject("source, reference or audio")
		}
	}
	first := ""
	fields := []string{"source", "first", "last", "mask", "reference"}
	for _, r := range References {
		for n := 1; n <= r.Limit; n++ {
			field := r.Key(n)
			if n > 1 || r.Role == "audio" {
				fields = append(fields, field)
			}
			if mode == "REF2VA" && a["example"] == nil {
				allow[field] = true
				if n > 1 && a[field] != nil && a[r.Key(n-1)] == nil {
					return reject(field)
				}
			}
		}
	}
	for _, field := range fields {
		if v, ok := a[field]; ok {
			id, _ := v.(string)
			if !allow[field] || !validID.MatchString(id) {
				return reject(field)
			}
			out[field] = id
			if first == "" {
				first = id
			}
		}
	}
	if mode == "FaceFix" || mode == "Inpaint" {
		allow["denoise"] = true
		d, ok := a["denoise"].(float64)
		if !ok || d <= 0 || d > 1 || math.IsNaN(d) {
			return reject("denoise")
		}
		out["denoise"] = d
	}
	if mode != "FaceFix" && mode != "Inpaint" && mode != "Dub" {
		follow := mode == "REF2VA" && a["source"] != nil
		for _, k := range []string{"width", "height"} {
			allow[k] = true
			if follow && a["width"] == nil && a["height"] == nil {
				continue
			}
			n, ok := number(a[k])
			if !ok || n < 32 || n > math.MaxInt32 || math.Mod(n, 32) != 0 {
				return reject(k)
			}
			out[k] = int(n)
		}
		allow["seconds"] = true
		if !follow || a["seconds"] != nil {
			seconds, ok := number(a["seconds"])
			if !ok || seconds <= 0 || seconds > (math.MaxInt32-17)/24 {
				return reject("seconds")
			}
			out["seconds"] = seconds
			out["frames"] = estimateFrames(seconds, 0)
		}
	}
	seed, ok := number(a["seed"])
	if !ok || seed < 0 || seed > math.MaxInt32 || math.Trunc(seed) != seed {
		return reject("seed")
	}
	out["seed"] = int(seed)
	if value, ok := a["window_frames"]; ok {
		n, valid := number(value)
		if !valid || (n != 124 && n != 209) || a["example"] != nil || (mode != "I2VA" && mode != "REF2VA" && mode != "FaceFix") {
			return reject("window_frames")
		}
		allow["window_frames"] = true
		out["window_frames"] = int(n)
	}
	if id, ok := a["example"]; ok {
		if id != "crush" || mode != "REF2VA" || inv.ExampleProblem() != "" || prompt != inv.CrushPrompt || seed != 1489 || out["width"] != nil || out["seconds"] != nil || out["source"] == nil || out["reference"] == nil {
			return reject("example")
		}
		out["example"] = "crush"
		out["dataset"] = Dataset
		out["rightsRef"] = inv.RightsRef
		out["frames"] = 73
		out["recipe"] = map[string]any{"outputMP": 0.92, "knots": crushKnots, "referenceMP": 0.92, "audio": "forced", "spark": true, "dit": "int8", "text": "int8", "video": "int8", "lora": 1.0, "fold": true}
	}
	for k := range a {
		if !allow[k] {
			return reject(k)
		}
	}
	if _, err := EnginePrompt(out); err != nil {
		return reject("prompt references")
	}
	return out, first, nil
}

var validID = regexp.MustCompile("^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

func number(v any) (float64, bool) {
	if n, ok := v.(int); ok {
		return float64(n), true
	}
	n, ok := v.(float64)
	return n, ok && !math.IsNaN(n) && !math.IsInf(n, 0)
}

const Dataset = "sfumato-ai/tela-showcase@af91fb6ce781227a58a894dff48334246fb5233a"
const CrushVideo = "946480626ecfe76702a7dae19795e0cd2b539dff168972d41fb4df5ac4ac021d"
const CrushSheet = "08226fd9af6b3d3ec283df9ebb3b55c3ab165502f863a4b8c2bf312fa7614a5d"
const crushKnots = "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"
const CrushPromptSHA = "bf5e58b0b8c669ab5b68b530c418154f58fa7d99a76dca3de5d975deb9607042"

func (inv Inventory) Revision() string {
	b, _ := json.Marshal(inv.Models)
	return fmt.Sprintf("%x", sha256.Sum256(b))
}
func (inv Inventory) ExampleProblem() string {
	if fmt.Sprintf("%x", sha256.Sum256([]byte(inv.CrushPrompt))) != CrushPromptSHA {
		return "官方提示词缺失或摘要不符"
	}
	if strings.TrimSpace(inv.RightsRef) == "" {
		return "尚未核对案例、音轨与模型许可"
	}
	if _, err := inv.Weights("REF2VA"); err != nil {
		return err.Error()
	}
	return ""
}
func VerifyExample(params, digests map[string]any) error {
	if params["example"] != "crush" {
		return nil
	}
	if digests["source"] != CrushVideo {
		return errors.New("invalid example source SHA-256")
	}
	if digests["reference"] != CrushSheet {
		return errors.New("invalid example reference SHA-256")
	}
	return nil
}

func estimateFrames(seconds float64, locked int) int {
	return 5 + 17*int(math.Ceil((math.Ceil(seconds*24)+float64(locked)-5)/17))
}
