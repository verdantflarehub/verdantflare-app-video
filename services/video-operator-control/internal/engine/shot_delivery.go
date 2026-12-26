package engine

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

var errShotChanged = errors.New("INVALID_ARGUMENT: shot delivery differs from Video preview")

// VerifyShotDelivery compares the model-bound parts only. Keep the tuple and
// JSON encoding in sync with app.shot_preflight.delivery_digest. All identifiers
// are ASCII; hash the UTF-8 prompt separately to avoid JSON escaping differences.
func VerifyShotDelivery(expected any, prompt string, seconds, seed, ratio any, images []string, guides any) error {
	actual, err := ShotDeliveryDigest(prompt, seconds, seed, ratio, images, guides)
	if err != nil || expected != actual {
		return errShotChanged
	}
	return nil
}

// ShotDeliveryDigest is also used after translating an already verified
// fixed-version preview into the ordered inputs actually sent to the model.
func ShotDeliveryDigest(prompt string, seconds, seed, ratio any, images []string, guides any) (string, error) {
	if guides == nil {
		guides = []any{}
	}
	data, err := json.Marshal([]any{"shot-v1", fmt.Sprintf("%x", sha256.Sum256([]byte(prompt))), seconds, seed, ratio, images, guides})
	if err != nil {
		return "", errShotChanged
	}
	return fmt.Sprintf("%x", sha256.Sum256(data)), nil
}

// Check the actual outbound body after planning and artifact resolution.
// The checksum stays inside the operator; no new field is sent to the model.
func checkEngineShot(expected any, body map[string]any, workload, refBase string) error {
	if workload != "video-minimax-h3-fasth3" || body["quality_profile"] != "fasth3-nvfp4" || body["continuation_prompt"] != nil ||
		body["image_guidance"] != nil || body["audio_guidance"] != nil || body["num_inference_steps"] != 8 {
		return errShotChanged
	}
	refs, _ := body["conditions"].([]map[string]any)
	ids := make([]string, 0, len(refs))
	for _, ref := range refs {
		uri, _ := ref["uri"].(string)
		id, prefix := strings.CutPrefix(uri, refBase+"/runtime-artifacts/")
		id, suffix := strings.CutSuffix(id, "/content")
		if ref["type"] != "image" || !prefix || !suffix || id == "" || strings.Contains(id, "/") {
			return errShotChanged
		}
		ids = append(ids, id)
	}
	target, _ := body["target"].(map[string]any)
	return VerifyShotDelivery(expected, asStr(body["prompt"]), body["seconds"], body["seed"], target["aspect_ratio"], ids, body["image_guides"])
}
