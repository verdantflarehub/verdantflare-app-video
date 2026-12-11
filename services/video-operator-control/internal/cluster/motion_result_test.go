package cluster

import (
	"errors"
	"testing"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
)

func TestMotionResultAndCancellationOrdering(t *testing.T) {
	for _, cancelFirst := range []bool{true, false} {
		ledger := operator.NewLedger("hmt")
		task, _, err := ledger.CreateOrReplay(operator.Task{Tool: "h3motion.transfer"})
		if err != nil {
			t.Fatal(err)
		}
		cancel := func() {
			_, err := ledger.Update(task.TaskID, func(t *operator.Task) { t.RequestCancellation() })
			if err != nil {
				t.Fatal(err)
			}
		}
		_, err = ledger.Update(task.TaskID, func(t *operator.Task) { t.Status = "running" })
		if err != nil {
			t.Fatal(err)
		}
		if cancelFirst {
			cancel()
		}
		r := Runner{Ledger: ledger}
		result := engine.StageResult{ArtifactID: "main", Output: map[string]any{
			"comparison_artifact_id": "pair", "output_sha256": "digest1", "comparison_sha256": "digest2",
		}}
		err = r.commitMotionResult(task.TaskID, result)
		if cancelFirst && !errors.Is(err, errMotionCancelled) || !cancelFirst && err != nil {
			t.Fatal(cancelFirst, err)
		}
		cancel()
		task, err = ledger.Get("", task.TaskID)
		if err != nil {
			t.Fatal(err)
		}
		if cancelFirst {
			if task.OutputArtifact != "" || len(task.StageOutputs) != 0 || task.Status != "running" {
				t.Fatal(task)
			}
		} else if task.Status != "succeeded" || task.OutputArtifact != "main" || task.StageOutputs["comparison_artifact_id"] != "pair" || task.CancelRequested {
			t.Fatal(task)
		}
	}
}
