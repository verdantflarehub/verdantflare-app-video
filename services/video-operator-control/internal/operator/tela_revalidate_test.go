package operator_test

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
)

type recheckTransport func(*http.Request) (*http.Response, error)

func (f recheckTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestTelaRecheckWhileQueuedAndAfterWarmup(t *testing.T) {
	const fixed = "vfa1_019abcd0-0000-7000-8000-000000000001"
	t.Setenv("TELA_SUBMIT_TOKEN", "submit")
	for _, mode := range []string{"revoked", "missing", "replaced", "warmup_denied", "allowed"} {
		t.Run(mode, func(t *testing.T) {
			profile := profiles.TelaProfile("")
			stopped := false
			s, j := newServer(profile, profiles.SingleStagePlanner(profile.Workloads[0]), &stopped)
			s.ProjectACL = allowProject{}
			inputs := map[string]string{"first": fixed}
			if mode == "missing" {
				inputs = nil
			}
			job, _, err := s.Ledger.CreateOrReplay(operator.Task{AppID: "tela", Tool: "tela.render", Source: "mcp", UserID: "u", OrganizationID: "o", ProjectID: "p", Params: map[string]any{"first": "art_cache"}, FixedInputs: inputs})
			if err != nil {
				t.Fatal(err)
			}
			if mode == "revoked" {
				s.ProjectACL = denyTelaProject{}
			}
			count := 0
			s.VideoTransport = recheckTransport(func(req *http.Request) (*http.Response, error) {
				count++
				var rpc struct {
					Params struct {
						Name      string
						Arguments struct {
							Task     string            `json:"task_id"`
							Project  string            `json:"project_id"`
							Fixed    map[string]string `json:"fixed_inputs"`
							Admitted map[string]string
							Restore  bool
						}
					}
				}
				if json.NewDecoder(req.Body).Decode(&rpc) != nil || rpc.Params.Name != "video.tela.revalidate" || req.Header.Get("X-User-Id") != "u" || req.Header.Get("X-Organization-Id") != "o" || req.Header.Get("Authorization") != "Bearer submit" {
					t.Fatal("wrong caller")
				}
				a := rpc.Params.Arguments
				if a.Task != job.TaskID || a.Project != "p" || a.Fixed["first"] != fixed || a.Admitted["first"] != "art_cache" || a.Restore != (count == 1) {
					t.Fatal("wrong binding")
				}
				w := httptest.NewRecorder()
				rec := map[string]string{"task_id": job.TaskID, "project_id": "p", "first": fixed}
				if mode == "replaced" {
					rec["first"] = fixed[:len(fixed)-1] + "2"
				}
				if mode == "warmup_denied" && count == 2 {
					w.WriteHeader(403)
				} else {
					json.NewEncoder(w).Encode(map[string]any{"result": map[string]any{"structuredContent": rec}})
				}
				return w.Result(), nil
			})
			s.Exec.Execute(context.Background(), job.TaskID)
			saved, _ := s.Ledger.Get("o", job.TaskID)
			events := strings.Join(j.Snapshot(), " ")
			if mode == "allowed" {
				if count != 2 || saved.Status != "succeeded" || strings.Count(events, "engine.submit:") != 1 {
					t.Fatal(saved.Status, saved.ErrorCode, count, events)
				}
				return
			}
			if saved.ErrorCode != "TELA_INPUT_UNAVAILABLE" || strings.Contains(events, "engine.submit:") {
				t.Fatal(saved.ErrorCode, events)
			}
			if mode == "warmup_denied" {
				if count != 2 || !strings.Contains(events, "lease.release:") {
					t.Fatal(events)
				}
			} else if strings.Contains(events, "lease.acquire:") || mode != "replaced" && count != 0 {
				t.Fatal("rejected too late", events)
			}
		})
	}
}
