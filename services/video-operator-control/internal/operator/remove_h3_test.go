package operator_test

import (
	"encoding/json"
	"net/http"
	"testing"
	"time"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
)

func TestEngineClusterRemoveTasksCrossProject(t *testing.T) {
	p := profiles.EngineClusterProfile()
	stopped := false
	s, _ := newServer(p, profiles.EngineClusterPlanner(p.Workloads), &stopped)
	acl := &h3DashboardAccess{calls: map[string]int{}}
	s.ProjectACL = acl

	now := time.Now().UTC()
	oldTs := now.Add(-2 * time.Hour).Format(time.RFC3339Nano)
	freshTs := now.Add(-5 * time.Minute).Format(time.RFC3339Nano)

	seed := func(key, project, usr, status, updatedAt string) string {
		t.Helper()
		task, _, err := s.Ledger.CreateOrReplay(operator.Task{
			AppID:          p.AppID,
			Tool:           "videoh3.generate",
			OrganizationID: "org-1",
			UserID:         usr,
			ProjectID:      project,
			IdempotencyKey: key,
		})
		if err != nil {
			t.Fatalf("seed %s: %v", key, err)
		}
		if _, err := s.Ledger.Update(task.TaskID, func(row *operator.Task) {
			row.Status = status
			row.Stage = status
			row.CreatedAt = updatedAt
			if status == "running" && updatedAt == oldTs {
				row.CancelRequested = true
			}
		}); err != nil {
			t.Fatalf("update %s: %v", key, err)
		}
		return task.TaskID
	}

	idFailed := seed("k-failed", "mine", "u1", "failed", oldTs)
	idStuck := seed("k-stuck", "mine", "u1", "running", oldTs)
	idFresh := seed("k-fresh", "mine", "u1", "running", freshTs)
	idOtherUser := seed("k-other-user", "mine", "u2", "failed", oldTs)
	idOtherProject := seed("k-other-proj", "other", "u1", "failed", oldTs)

	reqPayload, _ := json.Marshal(map[string]any{
		"items": []map[string]string{
			{"id": idFailed, "status": "failed"},
			{"id": idStuck, "status": "running"},
			{"id": idFresh, "status": "running"},
			{"id": idOtherUser, "status": "failed"},
			{"id": idOtherProject, "status": "failed"},
		},
	})
	res := do(s, http.MethodPost, "/api/v1/tasks/remove", string(reqPayload), user)
	if res.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", res.Code, res.Body.String())
	}
	var payload struct {
		Removed    int      `json:"removed"`
		Skipped    int      `json:"skipped"`
		RemovedIDs []string `json:"removed_ids"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if payload.Removed != 2 || payload.Skipped != 3 {
		t.Fatalf("expected removed=2 skipped=3, got %+v", payload)
	}
	if len(payload.RemovedIDs) != 2 || payload.RemovedIDs[0] != idFailed || payload.RemovedIDs[1] != idStuck {
		t.Fatalf("unexpected removed_ids: %+v", payload.RemovedIDs)
	}

	for _, id := range []string{idFailed, idStuck} {
		row, err := s.Ledger.Get("org-1", id)
		if err != nil || !row.Hidden {
			t.Fatalf("expected %s to be hidden, got row=%+v err=%v", id, row, err)
		}
	}
	for _, id := range []string{idFresh, idOtherUser, idOtherProject} {
		row, err := s.Ledger.Get("org-1", id)
		if err != nil || row.Hidden {
			t.Fatalf("expected %s to remain visible, got row=%+v err=%v", id, row, err)
		}
	}
}
