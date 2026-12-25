package operator

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"log"
	"net/http"
	"os"
	"regexp"
	"time"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/dashboard"
)

var fixedMedia = regexp.MustCompile(`^vfa1_[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$`)
var outputDigest = regexp.MustCompile(`^[0-9a-f]{64}$`)

func (t Task) readyToArchive() bool {
	digest, _ := t.StageOutputs["output_sha256"].(string)
	return t.ArchivePending && !t.Hidden && t.FixedMediaID == "" && t.Status == "succeeded" && t.Tool == "tela.render" && t.AppID == "tela" && t.ProjectID != "" && t.UserID != "" && t.OrganizationID != "" && t.OutputArtifact != "" && outputDigest.MatchString(digest)
}

// Resolve the file from the ledger, never from a client-supplied media pointer.
func (s *Server) videoOutput(w http.ResponseWriter, r *http.Request) {
	token := os.Getenv("TELA_CALLBACK_TOKEN")
	if present, ok := dashboard.BearerMatches(r, token); token == "" || !present || !ok {
		w.WriteHeader(401)
		return
	}
	p := principal{UserID: r.Header.Get("X-User-Id"), OrgID: r.Header.Get("X-Organization-Id"), ProjectID: r.Header.Get("X-Project-Id")}
	var req struct {
		ID  string `json:"task_id"`
		Key string `json:"idempotency_key"`
	}
	if json.NewDecoder(io.LimitReader(r.Body, 4096)).Decode(&req) != nil {
		w.WriteHeader(400)
		return
	}
	t, err := s.Ledger.Get(p.OrgID, req.ID)
	if err != nil || !t.readyToArchive() || t.ProjectID != p.ProjectID || t.UserID != p.UserID || t.OrganizationID != p.OrgID || t.IdempotencyKey != req.Key {
		w.WriteHeader(404)
		return
	}
	if code, err := s.taskProjectAccess(r.Context(), p, t.ProjectID, ""); err != nil {
		w.WriteHeader(code)
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	writeJSON(w, 200, map[string]any{"project_id": t.ProjectID, "task_id": t.TaskID, "artifact_id": t.OutputArtifact, "output_artifact_id": t.OutputArtifact, "output_sha256": t.StageOutputs["output_sha256"]})
}

func (s *Server) RunTelaArchive(ctx context.Context) {
	ledger, ok := s.Ledger.(interface {
		PendingArchives(context.Context) ([]Task, error)
	})
	if !ok {
		log.Print("Tela archive ledger unavailable")
		return
	}
	ticker := time.NewTicker(10 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			tasks, err := ledger.PendingArchives(ctx)
			if err != nil {
				log.Print("Tela archive query deferred")
				continue
			}
			for _, t := range tasks {
				if ctx.Err() != nil {
					return
				}
				if !s.archiveTela(ctx, t) {
					log.Printf("Tela archive deferred for %s", t.TaskID)
				}
			}
		}
	}
}

func (s *Server) archiveTela(ctx context.Context, t Task) bool {
	token := os.Getenv("TELA_SUBMIT_TOKEN")
	if token == "" || !t.readyToArchive() {
		return false
	}
	args := map[string]string{"task_id": t.TaskID, "project_id": t.ProjectID, "idempotency_key": t.IdempotencyKey}
	rec := s.videoReceiptFor(ctx, t, token, "video.tela.archive", args)

	if rec["task_id"] != t.TaskID || rec["project_id"] != t.ProjectID || rec["sha256"] != t.StageOutputs["output_sha256"] || !fixedMedia.MatchString(rec["artifact_id"]) {
		return false
	}
	saved, err := s.Ledger.Update(t.TaskID, func(cur *Task) {
		if cur.readyToArchive() && cur.OrganizationID == t.OrganizationID && cur.UserID == t.UserID && cur.ProjectID == t.ProjectID && cur.IdempotencyKey == t.IdempotencyKey && cur.OutputArtifact == t.OutputArtifact && cur.StageOutputs["output_sha256"] == rec["sha256"] {
			cur.FixedMediaID = rec["artifact_id"]
			cur.ArchivePending = false
		}
	})
	return err == nil && !saved.Hidden && saved.FixedMediaID == rec["artifact_id"]
}

func (s *Server) videoReceiptFor(ctx context.Context, t Task, token, name string, args any) map[string]string {
	body, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": map[string]any{"name": name, "arguments": args}})
	req, err := http.NewRequestWithContext(ctx, "POST", "http://video-mcp-server:8000/mcp", bytes.NewReader(body))
	if err != nil {
		return nil
	}
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("X-User-Id", t.UserID)
	req.Header.Set("X-Organization-Id", t.OrganizationID)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json, text/event-stream")
	client := http.Client{Transport: s.VideoTransport, Timeout: 3 * time.Minute, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	resp, err := client.Do(req)
	if err != nil {
		return nil
	}
	defer resp.Body.Close()
	var rpc struct {
		Result struct {
			Failed  bool              `json:"isError"`
			Receipt map[string]string `json:"structuredContent"`
		}
	}
	if resp.StatusCode != 200 || json.NewDecoder(io.LimitReader(resp.Body, 65536)).Decode(&rpc) != nil || rpc.Result.Failed {
		return nil
	}
	return rpc.Result.Receipt
}
