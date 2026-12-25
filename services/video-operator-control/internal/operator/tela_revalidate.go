package operator

import (
	"context"
	"os"
	"time"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/tela"
)

func validTelaBindings(source string, params map[string]any, fixed map[string]string) bool {
	if source == "ui" {
		return len(fixed) == 0
	}
	if source != "mcp" {
		return false
	}
	count := 0
	for role := range tela.InputKinds() {
		if value, ok := params[role]; ok {
			native, _ := value.(string)
			if native == "" || !fixedMedia.MatchString(fixed[role]) {
				return false
			}
			count++
		}
	}
	return count == len(fixed)
}

// Recheck all roles as the original actor. Restore before leasing only, so
// downloading a missing cache entry cannot consume a GPU lease.
func (s *Server) RevalidateTela(ctx context.Context, t Task, restore bool) bool {
	if t.AppID != "tela" || t.Tool != "tela.render" || t.Hidden || t.UserID == "" || t.OrganizationID == "" || t.ProjectID == "" || !validTelaBindings(t.Source, t.Params, t.FixedInputs) {
		return false
	}
	if s.ProjectACL == nil || s.ProjectACL.VerifyProject(ctx, t.UserID, t.OrganizationID, t.ProjectID) != nil {
		return false
	}
	if len(t.FixedInputs) == 0 {
		return true
	}
	token := os.Getenv("TELA_SUBMIT_TOKEN")
	if token == "" {
		return false
	}
	admitted := map[string]any{}
	for role := range t.FixedInputs {
		admitted[role] = t.Params[role]
	}
	args := map[string]any{"task_id": t.TaskID, "project_id": t.ProjectID, "fixed_inputs": t.FixedInputs, "admitted": admitted, "restore": restore}
	if !restore {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, 15*time.Second)
		defer cancel()
	}
	rec := s.videoReceiptFor(ctx, t, token, "video.tela.revalidate", args)
	if rec["task_id"] != t.TaskID || rec["project_id"] != t.ProjectID || len(rec) != len(t.FixedInputs)+2 {
		return false
	}
	for role, id := range t.FixedInputs {
		if rec[role] != id {
			return false
		}
	}
	return true
}
