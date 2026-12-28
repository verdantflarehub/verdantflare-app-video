package profiles

import (
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/tela"
)

// TelaProfile reads a deployment-owned inventory on every request so a stale
// client cannot silently run against a replacement engine version.
func TelaProfile(path string) operator.Profile {
	kinds := tela.InputKinds()
	fields := map[string]any{"mode": map[string]any{"type": "string", "enum": tela.Modes}}
	for _, k := range []string{"idempotency_key", "parent_task_id", "example", "revision", "version", "prompt", "project_id", "source", "first", "last", "reference", "mask"} {
		fields[k] = map[string]any{"type": "string"}
	}
	for k := range kinds {
		fields[k] = map[string]any{"type": "string", "pattern": `^vfa1_[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$`}
	}
	for _, k := range []string{"width", "height", "seed"} {
		fields[k] = map[string]any{"type": "integer"}
	}
	for _, k := range []string{"seconds", "denoise"} {
		fields[k] = map[string]any{"type": "number"}
	}
	fields["window_frames"] = map[string]any{"type": "integer", "enum": []int{124, 209}, "description": "Optional I2VA, REF2VA or FaceFix context window. Omit for auto."}
	schema := map[string]any{"type": "object", "properties": fields, "additionalProperties": false, "required": []string{"project_id", "revision", "version", "mode", "prompt", "seed"}}
	return operator.Profile{AppID: "tela", DisplayName: "Tela", AppVersion: "0.1.35", TaskPrefix: "tela", MediaKind: "video", ProjectScopedReads: true, StatusTool: "tela.status",
		Workloads: []engine.Workload{{Name: "tela-worker", DisplayName: "Tela", StageID: "render", ConsumerKind: "h3", ReclaimMode: "epoch_unload", Endpoint: "tela", TokenEnv: "TELA_WORKER_TOKEN", URL: env("TELA_WORKER_URL", "http://tela-worker:8080"), IdleScaleToZero: true, IdleSeconds: 300}},
		Tools: []operator.ToolSpec{{Name: "tela.render", Description: "Create a single Tela video in a project.", InputKinds: kinds, InputSchema: schema,
			Normalize: func(a map[string]any) (map[string]any, string, error) {
				inv, err := tela.Read(path)
				if err != nil {
					return nil, "", err
				}
				return tela.Validate(inv, a)
			}}},
		Capabilities: func() any {
			inv, err := tela.Read(path)
			if err != nil {
				return map[string]any{"available": false, "reason": err.Error()}
			}
			reasons := map[string]string{}
			for _, m := range tela.Modes {
				if _, e := inv.Weights(m); e != nil {
					reasons[m] = e.Error()
				}
			}
			return map[string]any{"available": true, "referenceLimits": map[string]int{"reference": 8, "source": 16, "audio": 16}, "inventory": inv, "revision": inv.Revision(), "exampleProblem": inv.ExampleProblem(), "crushInputs": map[string]string{"source": tela.CrushVideo, "reference": tela.CrushSheet}, "dataset": tela.Dataset, "blocked": reasons}
		},
	}
}
