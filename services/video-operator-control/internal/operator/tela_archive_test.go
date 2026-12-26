package operator

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

type archiveACL bool

func (a archiveACL) VerifyProject(context.Context, string, string, string) error {
	if !a {
		return errors.New("revoked")
	}
	return nil
}

type archiveTransport func(*http.Request) (*http.Response, error)

func (f archiveTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestTelaArchiveBinding(t *testing.T) {
	const fixed = "vfa1_019abcd0-0000-7000-8000-000000000001"
	t.Setenv("TELA_SUBMIT_TOKEN", "submit")
	token := strings.Repeat("a", 48)
	t.Setenv("TELA_CALLBACK_TOKEN", token)
	ledger := NewLedger("tela")
	s := Server{Ledger: ledger, Profile: Profile{AppID: "tela", ProjectScopedReads: true}, ProjectACL: archiveACL(true)}
	job, _, err := ledger.CreateOrReplay(Task{AppID: "tela", Tool: "tela.render", UserID: "u", OrganizationID: "o", ProjectID: "p", IdempotencyKey: "key", ArchivePending: true})
	if err != nil {
		t.Fatal(err)
	}
	digest := strings.Repeat("b", 64)
	job, err = ledger.Update(job.TaskID, func(cur *Task) {
		cur.Status = "succeeded"
		cur.OutputArtifact = "native"
		cur.StageOutputs = map[string]any{"output_sha256": digest, "execution": "private"}
	})
	if err != nil {
		t.Fatal(err)
	}
	out := publicTask(job)
	if out["status"] != "archiving" || out["artifact_id"] != nil || out["stage_outputs"] != nil || out["download_path"] != nil {
		t.Fatal(out)
	}
	callback := func(user, key, secret string) int {
		b, _ := json.Marshal(map[string]string{"task_id": job.TaskID, "idempotency_key": key})
		r := httptest.NewRequest("POST", "/internal/video/output", strings.NewReader(string(b)))
		r.Header.Set("Authorization", "Bearer "+secret)
		r.Header.Set("X-User-Id", user)
		r.Header.Set("X-Organization-Id", "o")
		r.Header.Set("X-Project-Id", "p")
		w := httptest.NewRecorder()
		s.ServeHTTP(w, r)
		return w.Code
	}
	if callback("u", "key", "wrong") != 401 || callback("x", "key", token) != 404 || callback("u", "wrong", token) != 404 || callback("u", "key", token) != 200 {
		t.Fatal("invalid callback scope")
	}
	s.ProjectACL = archiveACL(false)
	if callback("u", "key", token) != 403 {
		t.Fatal("revoked")
	}
	s.ProjectACL = archiveACL(true)
	receipt := map[string]string{"task_id": job.TaskID, "project_id": "p", "sha256": "wrong", "artifact_id": fixed}
	s.VideoTransport = archiveTransport(func(r *http.Request) (*http.Response, error) {
		if r.Header.Get("Authorization") != "Bearer submit" || r.Header.Get("X-User-Id") != "u" {
			t.Fatal("invalid archive request")
		}
		w := httptest.NewRecorder()
		json.NewEncoder(w).Encode(map[string]any{"result": map[string]any{"structuredContent": receipt}})
		return w.Result(), nil
	})
	ctx := context.Background()
	if s.archiveTela(ctx, job) {
		t.Fatal("wrong digest")
	}
	pending, _ := ledger.PendingArchives(ctx)
	if len(pending) != 1 {
		t.Fatal("lost retry")
	}
	receipt["sha256"] = digest
	if !s.archiveTela(ctx, pending[0]) {
		t.Fatal("archive failed")
	}
	receipt["artifact_id"] = fixed[:len(fixed)-1] + "2"
	if s.archiveTela(ctx, job) || callback("u", "key", token) != 404 {
		t.Fatal("overwrote receipt")
	}
	saved, _ := ledger.Get("o", job.TaskID)
	pending, _ = ledger.PendingArchives(ctx)
	if len(pending) != 0 || publicTask(saved)["artifact_id"] != fixed {
		t.Fatal("missing receipt")
	}
	headers := map[string]string{"X-User-Id": "u", "X-Organization-Id": "o", "X-Project-Id": "p", "Authorization": "Bearer " + token}
	for _, path := range []string{"/internal/video/history", "/api/v1/tasks", "/api/v1/tasks/" + job.TaskID} {
		req := httptest.NewRequest("GET", path, nil)
		for k, v := range headers {
			req.Header.Set(k, v)
		}
		if path != "/internal/video/history" {
			req.Header.Del("Authorization")
		}
		got := httptest.NewRecorder()
		s.ServeHTTP(got, req)
		body := got.Body.String()
		if got.Code != 200 || !strings.Contains(body, fixed) || !strings.Contains(body, digest) || strings.Contains(body, "native") || strings.Contains(body, "private") {
			t.Fatal(path, got.Code, body)
		}
	}
}
