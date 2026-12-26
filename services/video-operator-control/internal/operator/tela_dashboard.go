package operator

import (
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/tela"
	"maps"
	"sort"
)

// Keep the execution ledger private. A pre-migration native handle is not
// a fixed version and cannot become a new task input by copying a card.
func dashboardTask(t Task) Task {
	if t.AppID != "tela" {
		return t
	}
	t.InputArtifact = ""
	t.OutputArtifact = ""
	t.ErrorMessage = ""
	t.Trace = nil
	t.LeaseID = ""
	t.Params = maps.Clone(t.Params)
	if t.Params == nil {
		t.Params = map[string]any{}
	}
	for k := range tela.InputKinds() {
		delete(t.Params, k)
		if id := t.FixedInputs[k]; fixedMedia.MatchString(id) {
			t.Params[k] = id
		}
	}
	t.Status = publicTask(t)["status"].(string)
	if t.Status == "succeeded" {
		t.OutputArtifact = t.FixedMediaID
	}
	digest, _ := t.StageOutputs["output_sha256"].(string)
	t.StageOutputs = map[string]any{}
	if t.OutputArtifact != "" {
		t.StageOutputs["artifact_id"] = t.OutputArtifact
		if outputDigest.MatchString(digest) {
			t.StageOutputs["output_sha256"] = digest
		}
	}
	return t
}

func telaMaterials(tasks []Task) []map[string]string {
	rows := []map[string]string{}
	seen := map[string]bool{}
	kinds := tela.InputKinds()
	for _, t := range tasks {
		if t.Hidden || t.Tool != "tela.render" || t.AppID != "tela" {
			continue
		}
		add := func(id, role, kind string, hash any) {
			digest, _ := hash.(string)
			if seen[id] || kind == "" || !fixedMedia.MatchString(id) || !outputDigest.MatchString(digest) {
				return
			}
			seen[id] = true
			rows = append(rows, map[string]string{"id": id, "taskId": t.TaskID, "role": role, "name": t.TaskID + " " + role, "kind": kind, "sha256": digest})
		}
		if t.Status == "succeeded" {
			add(t.FixedMediaID, "output", "tela-video", t.StageOutputs["output_sha256"])
		}
		digests, _ := t.Params["input_sha256"].(map[string]any)
		var roles []string
		for k := range t.FixedInputs {
			roles = append(roles, k)
		}
		sort.Strings(roles)
		for _, k := range roles {
			add(t.FixedInputs[k], k, kinds[k], digests[k])
		}
	}
	return rows
}
