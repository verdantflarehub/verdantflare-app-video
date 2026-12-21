package tela

import (
	"errors"
	"fmt"
	"strconv"
)

// ValidateExtend checks the locked span at offset zero in Tela 0.5.22.
func ValidateExtend(frames int, audio bool) error {
	first, step, kind := 5, 17, "静音"
	if audio {
		first, step, kind = 39, 51, "带音轨"
	}
	if frames >= first && (frames-first)%step == 0 {
		return nil
	}
	n := first
	if frames > first {
		n += ((frames - first) / step) * step
	}
	return fmt.Errorf("续写源片共 %d 帧。%s视频请选用 %d 或 %d 帧的片段。", frames, kind, n, n+step)
}

// RenderArgs uses task-local filenames only. The worker stages verified
// artifacts and writes prompt.txt before invoking tela without a shell.
func RenderArgs(params map[string]any, maskPNG bool, sourceFrames int) ([]string, error) {
	mode, _ := params["mode"].(string)
	if _, ok := required[mode]; !ok {
		return nil, errors.New("unsupported mode")
	}
	if params["version"] != "0.5.22" {
		return nil, errors.New("no renderer for engine version")
	}
	fl := mode == "T2VA" || mode == "I2VA" || mode == "FL2VA" || mode == "Extend"
	checkpoint, lora := "minimax_h3_ref2va_pruned_int8_convrot.safetensors", "pika_h3_flex_ref2va_v1_bf16.safetensors"
	if fl {
		checkpoint = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
		lora = "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
	}
	args := []string{"render", "--checkpoint", checkpoint, "--lora", lora + ":1.0:fold", "--quant", "dit=int8", "--quant", "text=int8", "--spark", "on", "--seed", fmt.Sprint(params["seed"]), "--prompt", "@prompt.txt", "-o", "output.mp4"}
	if frames, ok := number(params["window_frames"]); ok {
		args = append(args, "--window-frames", strconv.Itoa(int(frames)), "--window-overlap", "22")
	}
	if mode != "Dub" {
		args = append(args, "--quant", "vae-video-dec=int8")
	}
	if fl {
		args = append(args, "--sampler", "euler", "--cfg", "1.0", "--shift", "6/3", "--knots", "1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0", "--audio", "generate")
	}
	if params["example"] == "crush" {
		n, ok := number(params["frames"])
		if mode != "REF2VA" || !ok || n != 73 || sourceFrames != 73 || params["width"] != nil || params["height"] != nil || params["window_frames"] != nil {
			return nil, errors.New("invalid crush render parameters")
		}
		args = append(args, "--size", "0.92mp", "--knots", crushKnots)
	} else if params["width"] != nil {
		args = append(args, "--size", fmt.Sprintf("%vx%v", params["width"], params["height"]))
	}
	if n, ok := number(params["frames"]); ok {
		frames := int(n)
		if mode == "Extend" {
			if sourceFrames <= 0 {
				return nil, errors.New("missing extension source frame count")
			}
			seconds, _ := number(params["seconds"])
			frames = estimateFrames(seconds, sourceFrames)
		}
		args = append(args, "--frames", strconv.Itoa(frames))
	}
	switch mode {
	case "FL2VA":
		args = append(args, "--last-frame", "last.png")
		fallthrough
	case "I2VA":
		args = append(args, "--first-frame", "first.png")
	case "Extend":
		args = append(args, "--extend", "source.mp4:"+strconv.Itoa(sourceFrames))
	case "Dub":
		args = append(args, "--dub", "source.mp4")
	case "FaceFix", "Inpaint":
		mask := "mask.mp4"
		if maskPNG {
			mask = "mask.png"
		}
		args = append(args, "--canvas", "source.mp4", "--mask", mask, "--denoise", fmt.Sprint(params["denoise"]), "--audio", "source.mp4")
		if mode == "FaceFix" {
			args = append(args, "--facefix")
			if params["reference"] != nil {
				args = append(args, "--ref", "reference.png:0.92mp")
			}
		}
	case "REF2VA":
		for _, r := range References {
			for n := 1; n <= r.Limit; n++ {
				key := r.Key(n)
				if params[key] != nil {
					args = append(args, "--ref", key+r.Suffix)
				}
			}
		}
		if params["source"] != nil && params["source_2"] == nil && params["audio"] == nil {
			args = append(args, "--audio", "forced")
		} else {
			args = append(args, "--audio", "generate")
		}
	}
	return args, nil
}
