// Package profiles declares the three Video operator apps: the video engine
// cluster (5 workloads) and the two standalone operators (LipSync, H3 character swap).
package profiles

import (
	"errors"
	"fmt"
	"os"
	"regexp"
	"strings"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/cluster"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
)

const (
	EngineClusterAppID = "video-engine-cluster"
	LipSyncAppID       = "video-lipsync"
	CharSwapAppID      = "video-minimax-h3-character-swap"

	// Market appVersions the embedded Studio declarations are exported for
	// (cmd/studio-export); must equal Chart.yaml appVersion of each chart.
	EngineClusterAppVersion = "0.1.23"
	LipSyncAppVersion       = "0.1.23"
	CharSwapAppVersion      = "0.1.23"

	WorkloadFastH3      = "video-minimax-h3-fasth3"
	WorkloadRegen2K     = "video-minimax-h3-regenerate-2k"
	WorkloadSingularity = "video-minimax-h3-singularity"
	WorkloadRIFE        = "video-frame-interpolation"
	WorkloadDepth       = "video-depth-anything"
	WorkloadLipSync     = "video-lipsync"
	WorkloadCharSwap    = "video-minimax-h3-character-swap"

	RouteFastH3      = "h3-fasth3"
	RouteSingularity = "h3-singularity"
	// P3DowngradeMiB is the RIFE budget after the same-card P2 -> P3 downgrade.
	P3DowngradeMiB = 4096
)

func env(key, def string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return def
}

func svc(name string) string { return "http://" + name + ":8000" }

// EngineClusterWorkloads are the 5 tightly coupled workloads of the cluster.
// All 5 GPU workloads start at 0 replicas and are warmed on demand under an
// active :5056 lease, then reclaimed to 0 before releasing the lease so no
// unbound GPU pod ever blocks :5056 with unbound_card_not_idle.
func EngineClusterWorkloads() []engine.Workload {
	return []engine.Workload{
		{Name: WorkloadFastH3, DisplayName: "FastH3", StageID: "generation", ConsumerKind: "h3", ReclaimMode: "epoch_unload",
			Endpoint: "videos", URL: env("VIDEO_FASTH3_RUNTIME_URL", svc(WorkloadFastH3)), TokenEnv: "H3_FASTH3_RUNTIME_TOKEN",
			IdleScaleToZero: true, IdleSeconds: 600, ExclusiveGroup: "h3-generation"},
		{Name: WorkloadRegen2K, DisplayName: "Regenerate 2K", StageID: "regenerate_2k", ConsumerKind: "video.regenerate_2k", ReclaimMode: "epoch_unload",
			Endpoint: "regenerate-2k", URL: env("VIDEO_REGENERATE_2K_RUNTIME_URL", svc(WorkloadRegen2K)), TokenEnv: "H3_FASTH3_RUNTIME_TOKEN",
			IdleScaleToZero: true, IdleSeconds: 600},
		{Name: WorkloadSingularity, DisplayName: "Singularity", StageID: "generation", ConsumerKind: "h3", ReclaimMode: "epoch_unload",
			Endpoint: "videos", URL: env("VIDEO_SINGULARITY_RUNTIME_URL", svc(WorkloadSingularity)), TokenEnv: "H3_SINGULARITY_RUNTIME_TOKEN", ColdStandby: true,
			IdleScaleToZero: true, IdleSeconds: 600, ExclusiveGroup: "h3-generation"},
		{Name: WorkloadRIFE, RequireLeasedGPU: true, DisplayName: "RIFE", StageID: "postprocess_rife", ConsumerKind: "rife", ReclaimMode: "warm_idle_settled",
			Endpoint: "interpolate", URL: env("VIDEO_INTERPOLATION_RUNTIME_URL", svc(WorkloadRIFE)),
			IdleScaleToZero: true, IdleSeconds: 600},
		{Name: WorkloadDepth, DisplayName: "Depth", StageID: "depth", ConsumerKind: "depth", ReclaimMode: "warm_idle_settled",
			Endpoint: "depth", URL: env("VIDEO_DEPTH_RUNTIME_URL", svc(WorkloadDepth)),
			IdleScaleToZero: true, IdleSeconds: 600},
	}
}

func byName(ws []engine.Workload) map[string]engine.Workload {
	m := map[string]engine.Workload{}
	for _, w := range ws {
		m[w.Name] = w
	}
	return m
}

var artifactRe = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`)

func str(args map[string]any, key string, required bool) (string, error) {
	v, ok := args[key]
	if !ok || v == nil {
		if required {
			return "", fmt.Errorf("%s is required", key)
		}
		return "", nil
	}
	s, ok := v.(string)
	if !ok {
		return "", fmt.Errorf("%s must be a string", key)
	}
	s = strings.TrimSpace(s)
	if required && s == "" {
		return "", fmt.Errorf("%s is required", key)
	}
	if len(s) > 4096 {
		return "", fmt.Errorf("%s too long", key)
	}
	return s, nil
}

func artifact(args map[string]any, key string) (string, error) {
	s, err := str(args, key, true)
	if err != nil {
		return "", err
	}
	if !artifactRe.MatchString(s) {
		return "", fmt.Errorf("invalid %s", key)
	}
	return s, nil
}

func intIn(args map[string]any, key string, def, lo, hi int) (int, error) {
	v, ok := args[key]
	if !ok || v == nil {
		return def, nil
	}
	f, ok := v.(float64)
	if !ok {
		if i, ok2 := v.(int); ok2 {
			f = float64(i)
		} else {
			return 0, fmt.Errorf("%s must be an integer", key)
		}
	}
	if f != float64(int(f)) || int(f) < lo || int(f) > hi {
		return 0, fmt.Errorf("%s out of range", key)
	}
	return int(f), nil
}

func numIn(args map[string]any, key string, def, lo, hi float64) (float64, error) {
	v, ok := args[key]
	if !ok || v == nil {
		return def, nil
	}
	f, ok := v.(float64)
	if !ok || f < lo || f > hi {
		return 0, fmt.Errorf("%s out of range", key)
	}
	return f, nil
}

func enum(args map[string]any, key, def string, allowed ...string) (string, error) {
	s, err := str(args, key, false)
	if err != nil {
		return "", err
	}
	if s == "" {
		return def, nil
	}
	for _, a := range allowed {
		if s == a {
			return s, nil
		}
	}
	return "", fmt.Errorf("unsupported %s", key)
}

func schema(props map[string]any, required ...string) map[string]any {
	props["project_id"] = map[string]any{"type": "string"}
	props["request_id"] = map[string]any{"type": "string"}
	return map[string]any{"type": "object", "properties": props, "required": append([]string{"project_id"}, required...)}
}

// postprocess parses {"regenerate_2k": {...}|true, "rife": true|{...}}.
func postprocess(args map[string]any) (map[string]any, error) {
	raw, ok := args["postprocess"]
	if !ok || raw == nil {
		return map[string]any{}, nil
	}
	m, ok := raw.(map[string]any)
	if !ok {
		return nil, errors.New("postprocess must be an object")
	}
	out := map[string]any{}
	for k, v := range m {
		switch k {
		case "regenerate_2k":
			grid := "budget_1440p"
			if obj, ok := v.(map[string]any); ok {
				if g, ok := obj["grid_mode"].(string); ok && g != "" {
					if g != "budget_1440p" && g != "exact_2x" {
						return nil, errors.New("unsupported grid_mode")
					}
					grid = g
				}
			} else if b, ok := v.(bool); !ok || !b {
				continue
			}
			out["regenerate_2k"] = map[string]any{"grid_mode": grid}
		case "rife", "interpolate", "rife_2x":
			if b, ok := v.(bool); ok && !b {
				continue
			}
			out["rife"] = map[string]any{"target_fps_num": 48, "target_fps_den": 1}
		default:
			return nil, fmt.Errorf("unsupported postprocess %s", k)
		}
	}
	return out, nil
}

// EngineClusterProfile returns the manifest of the video-engine-cluster operator.
func EngineClusterProfile() operator.Profile {
	return operator.Profile{
		AppID: EngineClusterAppID, AppVersion: EngineClusterAppVersion, DisplayName: "视频引擎簇", TaskPrefix: "vec", MediaKind: "video",
		StatusTool: "videoh3.status", Workloads: EngineClusterWorkloads(),
		Tools: []operator.ToolSpec{
			{
				Name:        "videoh3.generate",
				Description: "Generate an H3 video on FastH3 (default) or the explicitly selected Singularity route, optionally chaining Regenerate 2K and RIFE 2x.",
				InputSchema: schema(map[string]any{
					"image_guides":         imageGuideSchema(),
					"shot_delivery_sha256": map[string]any{"type": "string", "pattern": "^[0-9a-f]{64}$", "description": "Optional FastH3 delivery check from Video shot preview."},
					"continuation_prompt":  map[string]any{"type": "string", "description": "Experimental FastH3 second prompt for a 10 second job with image references only."},
					"prompt":               map[string]any{"type": "string"},
					"route":                map[string]any{"type": "string", "enum": []string{RouteFastH3, RouteSingularity}},
					"duration_seconds":     map[string]any{"type": "integer"},
					"aspect_ratio":         map[string]any{"type": "string"},
					"quality_profile":      map[string]any{"type": "string"},
					"image_guidance":       map[string]any{"type": "string", "enum": []string{"reference", "first_frame"}},
					"references":           map[string]any{"type": "object"},
					"seed":                 map[string]any{"type": "integer"},
					"postprocess":          map[string]any{"type": "object"},
				}, "prompt"),
				Normalize: func(a map[string]any) (map[string]any, string, error) {
					prompt, err := str(a, "prompt", true)
					if err != nil {
						return nil, "", err
					}
					route, err := enum(a, "route", RouteFastH3, RouteFastH3, RouteSingularity)
					if err != nil {
						return nil, "", err
					}
					dur, err := intIn(a, "duration_seconds", 5, 1, 20)
					if err != nil {
						return nil, "", err
					}
					seed, err := intIn(a, "seed", 7, 0, 1<<31-1)
					if err != nil {
						return nil, "", err
					}
					pp, err := postprocess(a)
					if err != nil {
						return nil, "", err
					}
					p := map[string]any{"prompt": prompt, "route": route, "duration_seconds": dur, "seed": seed, "postprocess": pp}
					if _, ok := a["continuation_prompt"]; ok {
						next, err := str(a, "continuation_prompt", true)
						refs, _ := a["references"].(map[string]any)
						images, _ := refs["images"].([]any)
						if err != nil || route != RouteFastH3 || dur != 10 || len(images) == 0 ||
							a["image_guides"] != nil || a["image_guidance"] == "first_frame" || a["audio_guidance"] != nil {
							return nil, "", fmt.Errorf("invalid continuation request")
						}
						for _, key := range []string{"videos", "audios"} {
							if v, exists := refs[key]; exists {
								if list, ok := v.([]any); !ok || len(list) != 0 {
									return nil, "", fmt.Errorf("continuation requires image references only")
								}
							}
						}
						p["continuation_prompt"] = next
					}
					for _, k := range []string{"aspect_ratio", "quality_profile"} {
						if s, err := str(a, k, false); err != nil {
							return nil, "", err
						} else if s != "" {
							p[k] = s
						}
					}
					if raw, ok := a["image_guidance"]; ok && raw != nil {
						guidance, err := enum(a, "image_guidance", "reference", "reference", "first_frame")
						if err != nil {
							return nil, "", err
						}
						p["image_guidance"] = guidance
					}
					if refs, ok := a["references"].(map[string]any); ok {
						p["references"] = refs
					}
					if raw := a["image_guides"]; raw != nil {
						normalized, err := normalizeImageGuides(p, raw, dur)
						if err != nil {
							return nil, "", err
						}
						p["image_guides"] = normalized
					}
					if digest, exists := a["shot_delivery_sha256"]; exists {
						if err := checkShotDelivery(p, digest); err != nil {
							return nil, "", err
						}
						p["shot_delivery_sha256"] = digest
					}
					return p, "", nil
				},
			},
			{
				Name:        "videoh3.regenerate2k",
				Description: "Regenerate a 24 FPS H3 video into aspect-preserving 2K (Open-H3 2K IC), optionally followed by RIFE 2x on the same card.",
				InputSchema: schema(map[string]any{
					"source_artifact_id": map[string]any{"type": "string"},
					"grid_mode":          map[string]any{"type": "string"},
					"prompt":             map[string]any{"type": "string"},
					"seed":               map[string]any{"type": "integer"},
					"postprocess":        map[string]any{"type": "object"},
				}, "source_artifact_id"),
				Normalize: func(a map[string]any) (map[string]any, string, error) {
					src, err := artifact(a, "source_artifact_id")
					if err != nil {
						return nil, "", err
					}
					grid, err := enum(a, "grid_mode", "budget_1440p", "budget_1440p", "exact_2x")
					if err != nil {
						return nil, "", err
					}
					prompt, err := str(a, "prompt", false)
					if err != nil {
						return nil, "", err
					}
					seed, err := intIn(a, "seed", 7, 0, 1<<31-1)
					if err != nil {
						return nil, "", err
					}
					pp, err := postprocess(a)
					if err != nil {
						return nil, "", err
					}
					delete(pp, "regenerate_2k")
					return map[string]any{"source_artifact_id": src, "profile": "open_h3_2k_ic", "grid_mode": grid, "prompt": prompt, "seed": seed, "postprocess": pp}, src, nil
				},
			},
			{
				Name:        "videoh3.interpolate",
				Description: "Interpolate a project video with the resident RIFE engine.",
				InputSchema: schema(map[string]any{
					"source_artifact_id": map[string]any{"type": "string"},
					"target_fps_num":     map[string]any{"type": "integer"},
					"target_fps_den":     map[string]any{"type": "integer"},
				}, "source_artifact_id"),
				Normalize: func(a map[string]any) (map[string]any, string, error) {
					src, err := artifact(a, "source_artifact_id")
					if err != nil {
						return nil, "", err
					}
					num, err := intIn(a, "target_fps_num", 48, 1, 120000)
					if err != nil {
						return nil, "", err
					}
					den, err := intIn(a, "target_fps_den", 1, 1, 1001)
					if err != nil {
						return nil, "", err
					}
					if num > 120*den {
						return nil, "", errors.New("target frame rate exceeds 120")
					}
					x, y := num, den
					for y != 0 {
						x, y = y, x%y
					}
					return map[string]any{"source_artifact_id": src, "backend": "rife", "target_fps_num": num / x, "target_fps_den": den / x}, src, nil
				},
			},
			{
				Name:        "videoh3.depth",
				Description: "Extract a depth video with Video Depth Anything.",
				InputSchema: schema(map[string]any{
					"source_artifact_id": map[string]any{"type": "string"},
					"output_format":      map[string]any{"type": "string", "enum": []string{"mp4"}},
				}, "source_artifact_id"),
				Normalize: func(a map[string]any) (map[string]any, string, error) {
					src, err := artifact(a, "source_artifact_id")
					if err != nil {
						return nil, "", err
					}
					f, err := enum(a, "output_format", "mp4", "mp4")
					if err != nil {
						return nil, "", err
					}
					return map[string]any{"source_artifact_id": src, "model": "video-depth-anything", "output_format": f}, src, nil
				},
			},
			{
				Name:        "videoh3.cancel",
				Description: "Cancel a queued or warming video-engine-cluster task.",
				InputSchema: operator.StatusToolSchema(),
				TaskCancel:  true,
			},
		},
	}
}

func project(t operator.Task, p map[string]any) map[string]any {
	out := map[string]any{"project_id": t.ProjectID}
	for k, v := range p {
		if k == "postprocess" || k == "route" {
			continue
		}
		out[k] = v
	}
	return out
}

// EngineClusterPlanner maps cluster tools onto P1 / P2 / P3 stages.
func EngineClusterPlanner(ws []engine.Workload) cluster.Planner {
	m := byName(ws)
	return func(t operator.Task) ([]cluster.Stage, error) {
		pp, _ := t.Params["postprocess"].(map[string]any)
		var stages []cluster.Stage
		switch t.Tool {
		case "videoh3.generate":
			gen := m[WorkloadFastH3]
			if t.Params["route"] == RouteSingularity {
				gen = m[WorkloadSingularity]
			}
			stages = append(stages, cluster.Stage{Workload: gen, Payload: project(t, t.Params)})
			if g, ok := pp["regenerate_2k"].(map[string]any); ok {
				stages = append(stages, cluster.Stage{Workload: m[WorkloadRegen2K], ChainSource: true, Payload: map[string]any{
					"project_id": t.ProjectID, "profile": "open_h3_2k_ic", "grid_mode": g["grid_mode"], "prompt": t.Params["prompt"], "seed": t.Params["seed"]}})
			}
		case "videoh3.regenerate2k":
			stages = append(stages, cluster.Stage{Workload: m[WorkloadRegen2K], Payload: project(t, t.Params)})
		case "videoh3.interpolate":
			return []cluster.Stage{{Workload: m[WorkloadRIFE], Payload: project(t, t.Params)}}, nil
		case "videoh3.depth":
			return []cluster.Stage{{Workload: m[WorkloadDepth], Payload: project(t, t.Params)}}, nil
		default:
			return nil, fmt.Errorf("unknown tool %s", t.Tool)
		}
		if _, ok := pp["rife"]; ok {
			stages = append(stages, cluster.Stage{Workload: m[WorkloadRIFE], ChainSource: true, DowngradeToMiB: P3DowngradeMiB,
				Payload: map[string]any{"project_id": t.ProjectID, "backend": "rife", "target_fps_num": 48, "target_fps_den": 1}})
		}
		return stages, nil
	}
}

// LipSyncWorkloads is the single heavy workload of the LipSync operator.
func LipSyncWorkloads() []engine.Workload {
	return []engine.Workload{{Name: WorkloadLipSync, DisplayName: "LatentSync 1.6", StageID: "lipsync", ConsumerKind: "video.lipsync",
		ReclaimMode: "epoch_unload", Endpoint: "lipsync", URL: env("VIDEO_LIPSYNC_RUNTIME_URL", svc(WorkloadLipSync)), TokenEnv: "LIPSYNC_RUNTIME_TOKEN",
		IdleScaleToZero: true, IdleSeconds: 600}}
}

// LipSyncProfile is the manifest of the video-lipsync operator.
func LipSyncProfile() operator.Profile {
	return operator.Profile{
		AppID: LipSyncAppID, AppVersion: LipSyncAppVersion, DisplayName: "LatentSync 口型同步", TaskPrefix: "vls", MediaKind: "video",
		StatusTool: "videolipsync.status", Workloads: LipSyncWorkloads(),
		Tools: []operator.ToolSpec{{
			Name:        "videolipsync.sync",
			Description: "Synchronize lip movement on a project video with a dry vocal PCM WAV via LatentSync 1.6.",
			InputSchema: schema(map[string]any{
				"source_video_artifact_id": map[string]any{"type": "string"},
				"audio_artifact_id":        map[string]any{"type": "string"},
				"inference_steps":          map[string]any{"type": "integer", "minimum": 10, "maximum": 50},
				"guidance_scale":           map[string]any{"type": "number", "minimum": 1, "maximum": 3},
				"seed":                     map[string]any{"type": "integer"},
				"audio_mix_mode":           map[string]any{"type": "string", "enum": []string{"driver_wav", "source_audio", "mute"}},
			}, "source_video_artifact_id", "audio_artifact_id"),
			Normalize: func(a map[string]any) (map[string]any, string, error) {
				src, err := artifact(a, "source_video_artifact_id")
				if err != nil {
					return nil, "", err
				}
				audio, err := artifact(a, "audio_artifact_id")
				if err != nil {
					return nil, "", err
				}
				steps, err := intIn(a, "inference_steps", 20, 10, 50)
				if err != nil {
					return nil, "", err
				}
				g, err := numIn(a, "guidance_scale", 1.5, 1, 3)
				if err != nil {
					return nil, "", err
				}
				seed, err := intIn(a, "seed", 1247, 0, 1<<31-1)
				if err != nil {
					return nil, "", err
				}
				mix, err := enum(a, "audio_mix_mode", "driver_wav", "driver_wav", "source_audio", "mute")
				if err != nil {
					return nil, "", err
				}
				return map[string]any{"source_video_artifact_id": src, "audio_artifact_id": audio, "inference_steps": steps,
					"guidance_scale": g, "seed": seed, "audio_mix_mode": mix, "model": "latentsync-1.6"}, src, nil
			},
		}, {
			Name:        "videolipsync.cancel",
			Description: "Cancel a queued or warming LipSync task.",
			InputSchema: operator.StatusToolSchema(),
			TaskCancel:  true,
		}},
	}
}

// CharSwapWorkloads is the single heavy workload of the character swap operator.
// It keeps its own idle scale-to-zero and never joins the H3 P2 -> P3 chain.
func CharSwapWorkloads() []engine.Workload {
	return []engine.Workload{{Name: WorkloadCharSwap, DisplayName: "H3 换人", StageID: "character_swap", ConsumerKind: "video.character_swap",
		ReclaimMode: "epoch_unload", Endpoint: "character-swap", URL: env("VIDEO_CHARACTER_SWAP_RUNTIME_URL", svc(WorkloadCharSwap)),
		IdleScaleToZero: true, IdleSeconds: 600}}
}

// CharSwapProfile is the manifest of the H3 character swap operator.
func CharSwapProfile() operator.Profile {
	return operator.Profile{
		AppID: CharSwapAppID, AppVersion: CharSwapAppVersion, DisplayName: "H3 换人", TaskPrefix: "hcs", MediaKind: "video",
		StatusTool: "h3charswap.status", Workloads: CharSwapWorkloads(),
		Tools: []operator.ToolSpec{{
			Name:        "h3charswap.swap",
			Description: "Replace one person in a project video using the target character image (H3 character swap LoRA).",
			InputSchema: schema(map[string]any{
				"source_artifact_id":          map[string]any{"type": "string"},
				"character_image_artifact_id": map[string]any{"type": "string"},
				"prompt":                      map[string]any{"type": "string"},
				"seed":                        map[string]any{"type": "integer"},
				"character_lora_version":      map[string]any{"type": "string", "enum": []string{"v1.5", "v1"}},
				"lora_strength":               map[string]any{"type": "number"},
				"turbo_variant":               map[string]any{"type": "string", "enum": []string{"fl2v_turbo_8step", "pika_h3_flex_turbo_8step_hd_ref2va"}},
				"resolution_preset":           map[string]any{"type": "string", "enum": []string{"768p", "480p"}},
				"seed_mode":                   map[string]any{"type": "string", "enum": []string{"fixed", "random"}},
			}, "source_artifact_id", "character_image_artifact_id", "prompt"),
			Normalize: func(a map[string]any) (map[string]any, string, error) {
				src, err := artifact(a, "source_artifact_id")
				if err != nil {
					return nil, "", err
				}
				img, err := artifact(a, "character_image_artifact_id")
				if err != nil {
					return nil, "", err
				}
				prompt, err := str(a, "prompt", true)
				if err != nil {
					return nil, "", err
				}
				seed, err := intIn(a, "seed", 7, 0, 1<<31-1)
				if err != nil {
					return nil, "", err
				}
				lv, err := enum(a, "character_lora_version", "v1.5", "v1.5", "v1")
				if err != nil {
					return nil, "", err
				}
				ls, err := numIn(a, "lora_strength", 1.0, 0, 2)
				if err != nil {
					return nil, "", err
				}
				tv, err := enum(a, "turbo_variant", "fl2v_turbo_8step", "fl2v_turbo_8step", "pika_h3_flex_turbo_8step_hd_ref2va")
				if err != nil {
					return nil, "", err
				}
				rp, err := enum(a, "resolution_preset", "768p", "768p", "480p")
				if err != nil {
					return nil, "", err
				}
				sm, err := enum(a, "seed_mode", "fixed", "fixed", "random")
				if err != nil {
					return nil, "", err
				}
				return map[string]any{"source_artifact_id": src, "character_image_artifact_id": img, "prompt": prompt, "seed": seed,
					"character_lora_version": lv, "lora_strength": ls, "turbo_variant": tv, "resolution_preset": rp, "seed_mode": sm}, src, nil
			},
		}, {
			Name:        "h3charswap.cancel",
			Description: "Cancel a queued or warming character-swap task.",
			InputSchema: operator.StatusToolSchema(),
			TaskCancel:  true,
		}},
	}
}

// SingleStagePlanner runs one tool on one workload (LipSync, character swap).
func SingleStagePlanner(w engine.Workload) cluster.Planner {
	return func(t operator.Task) ([]cluster.Stage, error) {
		return []cluster.Stage{{Workload: w, Payload: project(t, t.Params)}}, nil
	}
}

// All returns every operator profile served by this source tree.
func All() []operator.Profile {
	return []operator.Profile{EngineClusterProfile(), LipSyncProfile(), CharSwapProfile(), MotionTransferProfile()}
}

// ByAppID returns one profile.
func ByAppID(appID string) (operator.Profile, bool) {
	if appID == "tela" {
		return TelaProfile(os.Getenv("TELA_INVENTORY")), true
	}
	for _, p := range All() {
		if p.AppID == appID {
			return p, true
		}
	}
	return operator.Profile{}, false
}
