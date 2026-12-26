package operator

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestOperatorArchivePairReceipt(t *testing.T) {
	const main = "vfa1_019abcd0-0000-7000-8000-000000000001"
	const comparison = "vfa1_019abcd0-0000-7000-8000-000000000002"
	for _, tool := range []string{"h3motion.transfer", "h3charswap.swap"} {
		job := Task{Tool: tool, Source: "mcp", ArchiveOnResult: true, Status: "succeeded", Stage: "completed",
			OutputArtifact: "art_private", FixedMediaID: main, FixedComparisonID: comparison,
			StageOutputs: map[string]any{"output_sha256": strings.Repeat("a", 64), "comparison_sha256": strings.Repeat("b", 64)}}
		out := publicTask(job)
		if out["artifact_id"] != main || out["comparison_artifact_id"] != comparison || out["comparison_sha256"] != job.StageOutputs["comparison_sha256"] {
			t.Fatal(tool, "missing paired receipt")
		}
		for _, mutate := range []func(*Task){
			func(t *Task) { t.FixedComparisonID = main }, func(t *Task) { t.Hidden = true }, func(t *Task) { t.ArchivePending = true },
			func(t *Task) { t.FixedMediaID = "art_private" }, func(t *Task) { t.Stage = "generation" }, func(t *Task) { t.ArchiveOnResult = false },
		} {
			bad := job
			mutate(&bad)
			out = publicTask(bad)
			if out["artifact_id"] != nil || out["comparison_artifact_id"] != nil {
				t.Fatal("partial receipt")
			}
		}
	}
}

func TestH3ArchiveOnlyConfirmsMatchingPendingTask(t *testing.T) {
	ctx := context.Background()
	ledger := NewLedger("vec")
	server := Server{Ledger: ledger}
	job, _, err := ledger.CreateOrReplay(Task{AppID: "video-engine-cluster", Tool: "videoh3.generate", Source: "mcp", OrganizationID: "org", UserID: "owner", ProjectID: "p", ArchivePending: true, ArchiveOnResult: true})
	if err != nil {
		t.Fatal(err)
	}
	if rows, _ := ledger.PendingH3Archives(ctx); len(rows) != 0 {
		t.Fatal("queued")
	}
	digest := strings.Repeat("a", 64)
	job, err = ledger.Update(job.TaskID, func(cur *Task) {
		cur.Status = "succeeded"
		cur.Stage = "completed"
		cur.OutputArtifact = "art_private"
		cur.StageOutputs = map[string]any{"output_sha256": digest}
	})
	if err != nil {
		t.Fatal(err)
	}
	if rows, _ := ledger.PendingArchives(ctx); len(rows) != 0 {
		t.Fatal("mixed Tela ledger")
	}
	token := strings.Repeat("s", 48)
	const fixed = "vfa1_019abcd0-0000-7000-8000-000000000001"
	reply := map[string]string{"project_id": "p", "task_id": job.TaskID, "sha256": digest, "artifact_id": fixed}
	calls := 0
	server.VideoTransport = archiveTransport(func(r *http.Request) (*http.Response, error) {
		calls++
		var body map[string]string
		if r.URL.Host != "video-mcp-server:8001" || r.URL.Path != "/internal/h3/archive" || r.Header.Get("Authorization") != "Bearer "+token ||
			r.Header.Get("X-User-Id") != "owner" || r.Header.Get("X-Organization-Id") != "org" ||
			json.NewDecoder(r.Body).Decode(&body) != nil || len(body) != 3 || body["task_id"] != job.TaskID ||
			body["project_id"] != "p" || body["sha256"] != digest {
			t.Fatal("invalid bridge request")
		}
		w := httptest.NewRecorder()
		_ = json.NewEncoder(w).Encode(reply)
		return w.Result(), nil
	})
	stale := job
	stale.ArchivePending = false
	if server.archiveH3(ctx, stale, token) || server.archiveH3(ctx, job, "") || calls != 0 {
		t.Fatal("unexpected request")
	}
	for k, v := range reply {
		reply[k] = "wrong"
		if server.archiveH3(ctx, job, token) {
			t.Fatal(k)
		}
		reply[k] = v
	}
	rows, err := ledger.PendingH3Archives(ctx)
	if err != nil || len(rows) != 1 || !server.archiveH3(ctx, rows[0], token) {
		t.Fatal("recovery failed")
	}
	saved, _ := ledger.Get("org", job.TaskID)
	if saved.FixedMediaID != fixed || saved.ArchivePending || publicTask(saved)["artifact_id"] != fixed || publicTask(job)["status"] != "archiving" {
		t.Fatal("receipt missing")
	}
	if rows, _ := ledger.PendingH3Archives(ctx); len(rows) != 0 {
		t.Fatal("archived task retried")
	}
}
