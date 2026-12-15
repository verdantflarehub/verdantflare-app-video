package profiles

import (
	"fmt"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
)

const MotionTransferAppID = "video-minimax-h3-motion-transfer"

func MotionTransferProfile() operator.Profile {
	text := map[string]any{"type": "string"}
	p := operator.Profile{
		AppID: MotionTransferAppID, AppVersion: "0.1.0", DisplayName: "H3 动作迁移", TaskPrefix: "hmt", MediaKind: "video",
		StatusTool: "h3motion.status", ProjectScopedReads: true,
		Workloads: []engine.Workload{{Name: MotionTransferAppID, DisplayName: "H3 动作迁移", StageID: "motion_transfer",
			ConsumerKind: "video.motion_transfer", ReclaimMode: "epoch_unload", Endpoint: "motion-transfer",
			URL: env("VIDEO_MOTION_TRANSFER_RUNTIME_URL", svc(MotionTransferAppID)), IdleScaleToZero: true, IdleSeconds: 600}},
		Tools: []operator.ToolSpec{{Name: "h3motion.transfer", Description: "Transfer motion from a project video to a target character.",
			InputKinds: map[string]string{"source_artifact_id": "video", "character_image_artifact_id": "image", "outfit_image_artifact_id": "image", "environment_image_artifact_id": "image"},
			InputSchema: schema(map[string]any{
				"source_artifact_id": text, "character_image_artifact_id": text, "outfit_image_artifact_id": text, "environment_image_artifact_id": text,
				"prompt": text, "environment_mode": map[string]any{"type": "string", "enum": []string{"model_default", "reference_image"}},
				"quality_preset": map[string]any{"type": "string", "enum": []string{"draft", "standard"}},
				"audio_mode":     map[string]any{"type": "string", "enum": []string{"preserve_source", "mute"}},
				"seed":           map[string]any{"type": "integer"},
			}, "source_artifact_id", "character_image_artifact_id"), Normalize: normalizeMotionTransfer}},
	}
	preflight := p.Tools[0]
	preflight.Name = "h3motion.preflight"
	preflight.Description = "Validate motion-transfer inputs without scheduling a task."
	preflight.Preflight = true
	p.Tools = append(p.Tools, preflight,
		operator.ToolSpec{Name: "h3motion.cancel", Description: "Request cancellation of the original motion task.", InputSchema: operator.StatusToolSchema(), TaskCancel: true},
		operator.ToolSpec{Name: "h3motion.result", Description: "Read the result and comparison artifacts for a motion task.", InputSchema: operator.StatusToolSchema(), TaskRead: true},
		operator.ToolSpec{Name: "h3motion.preview", Description: "Read the comparison artifact for a motion task.", InputSchema: operator.StatusToolSchema(), TaskRead: true})
	return p
}

func normalizeMotionTransfer(a map[string]any) (map[string]any, string, error) {
	src, err := artifact(a, "source_artifact_id")
	if err != nil {
		return nil, "", err
	}
	img, err := artifact(a, "character_image_artifact_id")
	if err != nil {
		return nil, "", err
	}
	mode, err := enum(a, "environment_mode", "model_default", "model_default", "reference_image")
	if err != nil {
		return nil, "", err
	}
	audio, err := enum(a, "audio_mode", "preserve_source", "preserve_source", "mute")
	if err != nil {
		return nil, "", err
	}
	quality, err := enum(a, "quality_preset", "standard", "draft", "standard")
	if err != nil {
		return nil, "", err
	}
	seed, err := intIn(a, "seed", 7, 0, 1<<31-1)
	if err != nil {
		return nil, "", err
	}
	prompt, err := str(a, "prompt", false)
	if err != nil {
		return nil, "", err
	}
	params := map[string]any{"source_artifact_id": src, "character_image_artifact_id": img, "environment_mode": mode,
		"audio_mode": audio, "quality_preset": quality, "seed": seed, "prompt": prompt}
	if _, ok := a["outfit_image_artifact_id"]; ok {
		outfit, err := artifact(a, "outfit_image_artifact_id")
		if err != nil {
			return nil, "", err
		}
		params["outfit_image_artifact_id"] = outfit
	}
	if mode == "reference_image" {
		background, err := artifact(a, "environment_image_artifact_id")
		if err != nil {
			return nil, "", err
		}
		params["environment_image_artifact_id"] = background
	} else if _, ok := a["environment_image_artifact_id"]; ok {
		return nil, "", fmt.Errorf("environment_image_artifact_id requires reference_image mode")
	}
	return params, src, nil
}
