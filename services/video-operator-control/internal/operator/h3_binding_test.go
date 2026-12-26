package operator_test

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
)

var forwardedUser = map[string]string{"X-User-Id": "u1", "X-Organization-Id": "org-1", "X-Forwarded-Tool-Alias": "true"}

func TestOperatorDirectBinding(t *testing.T) {
	for _, tc := range []struct {
		p                          operator.Profile
		name, tool, port, src, ref string
	}{
		{profiles.LipSyncProfile(), "lipsync", "videolipsync.sync", "8002", "source_video_artifact_id", "audio_artifact_id"},
		{profiles.MotionTransferProfile(), "motion", "h3motion.transfer", "8003", "source_artifact_id", "character_image_artifact_id"},
		{profiles.CharSwapProfile(), "charswap", "h3charswap.swap", "8004", "source_artifact_id", "character_image_artifact_id"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			stopped := false
			s, _ := newServer(tc.p, profiles.SingleStagePlanner(tc.p.Workloads[0]), &stopped)
			s.ProjectACL = allowProject{}
			s.VerifyTelaCache = func(string, string, string) (string, error) { return strings.Repeat("a", 64), nil }
			s.ProbeMotion = func(context.Context, string, string) (map[string]any, error) {
				return map[string]any{"frames": 336}, nil
			}
			s.MotionValidationProject = "mine"
			ids := []string{"vfa1_019b1234-4321-7123-8123-123456789abc", "vfa1_019b1234-4321-7123-8123-123456789abd"}
			args := map[string]any{"project_id": "mine", "request_id": "direct", tc.src: ids[0], tc.ref: ids[1]}
			if tc.name == "charswap" {
				args["prompt"] = "replace actor"
			}
			call := func(tool string, want int) {
				t.Helper()
				w := do(s, "POST", "/mcp", mcpCall(tool, args), user)
				if w.Code != want {
					t.Fatalf("%d %s", w.Code, w.Body)
				}
				if strings.Contains(w.Body.String(), "art_") || strings.Contains(w.Body.String(), "art-lipsync") {
					t.Fatal("public response contains a native ID")
				}
			}
			token := strings.Repeat("b", 48)
			prefix := "VIDEO_" + strings.ToUpper(tc.name)
			t.Setenv(prefix+"_BIND_TOKEN", token)
			t.Setenv(prefix+"_ARCHIVE_TOKEN", token)
			call(tc.tool, 503)
			t.Setenv(prefix+"_ARCHIVE_TOKEN", strings.Repeat("c", 48))
			args["fixed_source_id"] = ids[0]
			call(tc.tool, 400)
			delete(args, "fixed_source_id")
			calls := 0
			s.VideoTransport = bindTransport(func(r *http.Request) (*http.Response, error) {
				calls++
				if r.URL.Host != "video-mcp-server:"+tc.port || r.URL.Path != "/internal/"+tc.name+"/bind" || r.Header.Get("Authorization") != "Bearer "+token {
					t.Fatal("wrong bridge")
				}
				var body map[string]any
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Fatal(err)
				}
				rows := body["inputs"].([]any)
				for i, row := range rows {
					item := row.(map[string]any)
					if item["artifact_id"] != ids[i] {
						t.Fatal("wrong input")
					}
					item["native_id"] = "art_" + strings.Repeat([]string{"a", "b"}[i], 32)
				}
				if calls == 1 {
					rows[0], rows[1] = rows[1], rows[0]
				}
				body["bindings"] = rows
				delete(body, "inputs")
				w := httptest.NewRecorder()
				json.NewEncoder(w).Encode(body)
				return w.Result(), nil
			})
			call(tc.tool, 503)
			if tc.name == "motion" {
				call("h3motion.preflight", 200)
			}
			if len(s.Ledger.List("org-1", "mine")) != 0 {
				t.Fatal("unexpected task")
			}
			call(tc.tool, 200)
			call(tc.tool, 200)
			rows := s.Ledger.List("org-1", "mine")
			if len(rows) != 1 || len(rows[0].FixedInputs) != 2 || !rows[0].ArchiveOnResult {
				t.Fatal("missing fixed task")
			}
		})
	}
}

type bindTransport func(*http.Request) (*http.Response, error)

func (f bindTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestDirectShotBindingPreservesOrder(t *testing.T) {
	t.Setenv("VIDEO_H3_BIND_TOKEN", strings.Repeat("b", 48))
	profile := profiles.EngineClusterProfile()
	stopped := false
	s, _ := newServer(profile, profiles.EngineClusterPlanner(profile.Workloads), &stopped)
	s.ProjectACL = allowProject{}
	ids := []string{"vfa1_019ac000-1111-7000-8000-000000000006", "vfa1_019ac000-1111-7000-8000-000000000007"}
	local := []string{"art_" + strings.Repeat("a", 32), "art_" + strings.Repeat("b", 32)}
	digest, err := engine.ShotDeliveryDigest("test", 5, 7, "16:9", ids, nil)
	if err != nil {
		t.Fatal(err)
	}
	args := map[string]any{"prompt": "test", "request_id": "shot", "project_id": "019ac000-1111-7000-8000-000000000001",
		"quality_profile": "fasth3-nvfp4", "aspect_ratio": "16:9", "shot_delivery_sha256": digest,
		"references": map[string]any{"images": []any{map[string]string{"artifact_id": ids[0], "purpose": "subject"}, map[string]string{"artifact_id": ids[1], "purpose": "style"}}}}
	submit := func(want int) {
		t.Helper()
		if w := do(s, "POST", "/mcp", mcpCall("videoh3.generate", args), user); w.Code != want {
			t.Fatalf("%d %s", w.Code, w.Body)
		}
	}
	calls := 0
	s.VideoTransport = bindTransport(func(req *http.Request) (*http.Response, error) {
		calls++
		var body map[string]any
		if err := json.NewDecoder(req.Body).Decode(&body); err != nil {
			t.Fatal(err)
		}
		rows := body["inputs"].([]any)
		for i, row := range rows {
			row.(map[string]any)["native_id"] = local[i]
		}
		if calls == 1 {
			rows[0], rows[1] = rows[1], rows[0]
		}
		body["bindings"] = rows
		delete(body, "inputs")
		w := httptest.NewRecorder()
		json.NewEncoder(w).Encode(body)
		return w.Result(), nil
	})
	args["prompt"] = "changed"
	submit(400)
	if calls != 0 {
		t.Fatal("changed preview fetched inputs")
	}
	args["prompt"] = "test"
	submit(503)
	if len(s.Ledger.List("org-1", "")) != 0 {
		t.Fatal("reordered binding accepted")
	}
	submit(200)
	rows := s.Ledger.List("org-1", "")
	if len(rows) != 1 || engine.VerifyShotDelivery(rows[0].Params["shot_delivery_sha256"], "test", 5, 7, "16:9", local, nil) != nil {
		t.Fatal("lost native delivery check")
	}
}

func TestDirectH3FixedInputs(t *testing.T) {
	const fixed = "vfa1_019ac000-1111-7000-8000-000000000006"
	const project = "019ac000-1111-7000-8000-000000000001"
	token := strings.Repeat("b", 48)
	native := "art_" + strings.Repeat("a", 32)
	profile := profiles.EngineClusterProfile()
	for _, tool := range []string{"videoh3.generate", "videoh3.regenerate2k", "videoh3.interpolate", "videoh3.depth"} {
		t.Run(tool, func(t *testing.T) {
			stopped := false
			s, j := newServer(profile, profiles.EngineClusterPlanner(profile.Workloads), &stopped)
			s.ProjectACL = allowProject{}
			args := map[string]any{"project_id": project, "request_id": "same"}
			if tool == "videoh3.interpolate" {
				args["target_fps_num"], args["target_fps_den"] = 48000, 1001
			}
			slot, key := args, "source_artifact_id"
			if tool == "videoh3.generate" {
				slot, key = map[string]any{"purpose": "first_frame"}, "artifact_id"
				args["prompt"] = "private"
				args["references"] = map[string]any{"images": []any{slot}}
				args["image_guidance"] = "first_frame"
			}
			calls := 0
			mode := ""
			s.VideoTransport = bindTransport(func(req *http.Request) (*http.Response, error) {
				calls++
				if req.URL.Host != "video-mcp-server:8001" || req.URL.Path != "/internal/h3/bind" || req.Header.Get("Authorization") != "Bearer "+token || req.Header.Get("X-User-Id") != "u1" || req.Header.Get("X-Organization-Id") != "org-1" {
					t.Fatal("binding scope")
				}
				var body map[string]any
				if json.NewDecoder(req.Body).Decode(&body) != nil || body["project_id"] != project || body["tool"] != tool {
					t.Fatal("invalid input body")
				}
				if tool == "videoh3.interpolate" {
					if len(body) != 5 || body["target_fps_num"] != float64(48000) || body["target_fps_den"] != float64(1001) {
						t.Fatal("lost fractional rate")
					}
				} else if len(body) != 3 {
					t.Fatal("unexpected input fields")
				}
				rows := body["inputs"].([]any)
				first := rows[0].(map[string]any)
				if first["artifact_id"] != slot[key] || len(first) != 3 {
					t.Fatal("wrong version")
				}
				first["native_id"] = native
				body["bindings"] = rows
				delete(body, "inputs")
				w := httptest.NewRecorder()
				switch mode {
				case "wrong":
					first["purpose"] = "other"
				case "project":
					body["project_id"] = "another"
				case "deny":
					w.WriteHeader(403)
				case "redirect":
					w.Header().Set("Location", "https://invalid.invalid")
					w.WriteHeader(302)
				}
				json.NewEncoder(w).Encode(body)
				return w.Result(), nil
			})
			submit := func(want int) {
				t.Helper()
				w := do(s, "POST", "/mcp", mcpCall(tool, args), user)
				if w.Code != want || strings.Contains(w.Body.String(), native) {
					t.Fatalf("status %d want %d: %s", w.Code, want, w.Body)
				}
			}
			t.Setenv("VIDEO_H3_BIND_TOKEN", "")
			slot[key] = native
			submit(400)
			slot[key] = fixed
			submit(503)
			if calls != 0 {
				t.Fatal("unexpected bind")
			}
			t.Setenv("VIDEO_H3_BIND_TOKEN", token)
			if tool == "videoh3.interpolate" {
				args["target_fps_num"], args["target_fps_den"] = 121, 1
				submit(400)
				args["target_fps_num"], args["target_fps_den"] = 48000, 1001
			}
			if tool == "videoh3.depth" {
				args["output_format"] = "npz"
				submit(400)
				delete(args, "output_format")
			}
			if calls != 0 {
				t.Fatal("invalid parameters fetched source")
			}
			for _, mode = range []string{"wrong", "project", "redirect"} {
				submit(503)
			}
			mode = "deny"
			submit(403)
			if len(s.Ledger.List("org-1", project)) != 0 || len(j.Snapshot()) != 0 {
				t.Fatal("rejected binding ran")
			}
			mode = ""
			submit(200)
			count := len(j.Snapshot())
			submit(200)
			mode = "deny"
			submit(403)
			mode = ""
			slot[key] = fixed[:len(fixed)-1] + "7"
			submit(409)
			rows := s.Ledger.List("org-1", project)
			if len(rows) != 1 || count == 0 || len(j.Snapshot()) != count || !rows[0].ArchiveOnResult {
				t.Fatal("replayed execution")
			}
			row := rows[0]
			if tool == "videoh3.generate" {
				ref := row.Params["references"].(map[string]any)["images"].([]any)[0].(map[string]any)
				if ref["artifact_id"] != native || ref["purpose"] != "first_frame" || row.Params["image_guidance"] != "first_frame" || row.FixedInputs["images.0"] != fixed {
					t.Fatal("first frame changed")
				}
			} else if row.InputArtifact != native || row.FixedInputs["source"] != fixed {
				t.Fatal("wrong source")
			}
		})
	}
}
