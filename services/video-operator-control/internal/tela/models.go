package tela

import (
	"context"
	"crypto/sha256"
	"fmt"
	"io"
	"os"
	"path/filepath"
)

var ModelFiles = map[string]string{
	"fl2va":        "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
	"ref2va":       "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
	"ref2va_lora":  "loras/pika_h3_flex_ref2va_v1_bf16.safetensors",
	"fl2va_lora":   "loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
	"text_encoder": "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
	"video_vae":    "vae/minimax_h3_video_vae_int8_convrot.safetensors",
	"audio_vae":    "vae/minimax_h3_audio_vae_fp32.safetensors",
}

// Verify the files selected by the CLI against the admitted inventory, before CUDA use.
func VerifyModels(ctx context.Context, root string, weights map[string]string) error {
	if !filepath.IsAbs(root) || len(weights) == 0 {
		return fmt.Errorf("model root or weights unavailable")
	}
	buf := make([]byte, 1024*1024)
	for name, want := range weights {
		path, ok := ModelFiles[name]
		if !ok {
			return fmt.Errorf("unknown model")
		}
		f, e := os.Open(filepath.Join(root, path))
		if e != nil {
			return fmt.Errorf("missing model: %s", name)
		}
		h := sha256.New()
		for {
			if e = ctx.Err(); e != nil {
				break
			}
			var n int
			n, e = f.Read(buf)
			h.Write(buf[:n])
			if e != nil {
				break
			}
		}
		f.Close()
		if e != io.EOF || fmt.Sprintf("%x", h.Sum(nil)) != want {
			return fmt.Errorf("model digest mismatch: %s", name)
		}
	}
	return nil
}
