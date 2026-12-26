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

func TestArchiveCallbacksStayOnTheirOperatorPort(t *testing.T) {
	const main = "vfa1_019abcd0-0000-7000-8000-000000000001"
	const other = "vfa1_019abcd0-0000-7000-8000-000000000002"
	for _, tc := range []struct {
		app, tool, addr string
		paired          bool
	}{
		{"video-lipsync", "videolipsync.sync", "8002/internal/lipsync/archive", false},
		{"video-minimax-h3-motion-transfer", "h3motion.transfer", "8003/internal/motion/archive", true},
		{"video-minimax-h3-character-swap", "h3charswap.swap", "8004/internal/charswap/archive", true},
	} {
		t.Run(tc.tool, func(t *testing.T) {
			ledger := NewLedger("op")
			server := Server{Ledger: ledger}
			job, _, err := ledger.CreateOrReplay(Task{AppID: tc.app, Tool: tc.tool, Source: "mcp", OrganizationID: "org", UserID: "owner", ProjectID: "p", ArchiveOnResult: true, ArchivePending: true, FixedInputs: map[string]string{"source": main, "audio": other}})
			if err != nil {
				t.Fatal(err)
			}
			digest, comparison := strings.Repeat("a", 64), strings.Repeat("b", 64)
			job, err = ledger.Update(job.TaskID, func(row *Task) {
				row.Status = "succeeded"
				row.Stage = "completed"
				row.OutputArtifact = "art_private"
				row.StageOutputs = map[string]any{"output_sha256": digest, "comparison_sha256": comparison, "comparison_artifact_id": "art_pair"}
			})
			if err != nil {
				t.Fatal(err)
			}
			token := strings.Repeat("s", 48)
			reply := map[string]string{"task_id": job.TaskID, "project_id": "p", "artifact_id": main, "sha256": digest}
			server.VideoTransport = archiveTransport(func(r *http.Request) (*http.Response, error) {
				var body map[string]string
				if r.Method != "POST" || r.URL.String() != "http://video-mcp-server:"+tc.addr || r.Header.Get("Authorization") != "Bearer "+token ||
					json.NewDecoder(r.Body).Decode(&body) != nil || body["task_id"] != job.TaskID || body["sha256"] != digest ||
					(body["comparison_sha256"] == comparison) != tc.paired {
					t.Fatal("wrong archive route or digest")
				}
				w := httptest.NewRecorder()
				json.NewEncoder(w).Encode(reply)
				return w.Result(), nil
			})
			if tc.paired {
				if server.archiveH3(t.Context(), job, token) {
					t.Fatal("partial archive accepted")
				}
				pending, _ := ledger.Get("org", job.TaskID)
				if !pending.ArchivePending || pending.FixedMediaID != "" {
					t.Fatal("lost pending task")
				}
				reply["comparison_sha256"] = comparison
				reply["comparison_artifact_id"] = other
			}
			if !server.archiveH3(t.Context(), job, token) {
				t.Fatal("valid archive rejected")
			}
			saved, _ := ledger.Get("org", job.TaskID)
			if saved.ArchivePending || saved.FixedMediaID != main || tc.paired && saved.FixedComparisonID != other {
				t.Fatal("incomplete ledger")
			}
		})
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
