package operator

import "testing"

func TestMotionRecipeUpgradeReplaysOriginalTask(t *testing.T) {
	ledger := NewLedger("hmt")
	task := Task{Tool: "h3motion.transfer", IdempotencyKey: "retry"}
	submit := func(recipe string, seed int) (Task, bool, error) {
		task.Params = map[string]any{"resolved_recipe": recipe, "seed": seed}
		task.ParamsDigest = Digest(task.Tool, task.Params)
		return ledger.CreateOrReplay(task)
	}
	first, _, err := submit("hmt-14s-v1", 7)
	if err != nil {
		t.Fatal(err)
	}
	retry, replayed, err := submit("hmt-14s-v2", 7)
	if err != nil || !replayed || retry.TaskID != first.TaskID || retry.Params["resolved_recipe"] != "hmt-14s-v1" {
		t.Fatalf("retry lost original task or recipe: %+v, %v", retry, err)
	}
	if _, _, err := submit("hmt-14s-v2", 8); err != ErrIdempotencyConflict {
		t.Fatalf("changed seed should conflict, got %v", err)
	}
}
