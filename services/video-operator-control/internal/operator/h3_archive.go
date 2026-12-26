package operator

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"log"
	"net/http"
	"os"
	"strings"
	"time"
)

const h3BridgeURL = "http://video-mcp-server:8001"

func (t Task) addArchiveReceipt(out map[string]any) {
	out["status"] = "unavailable"
	if t.Hidden || t.Source != "mcp" || !t.ArchiveOnResult || t.Status != "succeeded" || t.Stage != "completed" || t.OutputArtifact == "" {
		return
	}
	if t.ArchivePending {
		out["status"] = "archiving"
		return
	}
	digest, _ := t.StageOutputs["output_sha256"].(string)
	if !fixedMedia.MatchString(t.FixedMediaID) || !outputDigest.MatchString(digest) {
		return
	}
	if t.Tool == "h3motion.transfer" || t.Tool == "h3charswap.swap" {
		comparison, _ := t.StageOutputs["comparison_sha256"].(string)
		if !fixedMedia.MatchString(t.FixedComparisonID) || t.FixedComparisonID == t.FixedMediaID || !outputDigest.MatchString(comparison) {
			return
		}
		out["comparison_artifact_id"] = t.FixedComparisonID
		out["comparison_sha256"] = comparison
	}
	out["status"] = "succeeded"
	out["artifact_id"] = t.FixedMediaID
	out["output_artifact_id"] = t.FixedMediaID
	out["output_sha256"] = digest
	if media, ok := t.StageOutputs["media"].(map[string]any); ok {
		summary := map[string]any{}
		for _, k := range []string{"width", "height", "size", "frames", "fps", "duration_ms", "duration_seconds"} {
			switch v := media[k].(type) {
			case float64, int, int64, json.Number:
				summary[k] = v
			}
		}
		summary["sha256"] = digest
		out["media"] = summary
	}
}

func (t Task) pendingH3() bool {
	digest, _ := t.StageOutputs["output_sha256"].(string)
	eligible := t.AppID == "video-engine-cluster" && (t.Tool == "videoh3.generate" || t.ProcessesVideo())
	if t.AppID == "video-lipsync" {
		eligible = t.Tool == "videolipsync.sync" && len(t.FixedInputs) == 2 && fixedMedia.MatchString(t.FixedInputs["source"]) && fixedMedia.MatchString(t.FixedInputs["audio"])
	}
	if t.AppID == "video-minimax-h3-motion-transfer" {
		comparison, _ := t.StageOutputs["comparison_sha256"].(string)
		eligible = t.Tool == "h3motion.transfer" && t.FixedComparisonID == "" && len(t.FixedInputs) >= 2 && outputDigest.MatchString(comparison)
	}
	if t.AppID == "video-minimax-h3-character-swap" {
		preview, _ := t.StageOutputs["comparison_sha256"].(string)
		eligible = t.Tool == "h3charswap.swap" && t.FixedComparisonID == "" && len(t.FixedInputs) == 2 && outputDigest.MatchString(preview)
	}
	return eligible &&
		t.Source == "mcp" && t.ArchiveOnResult && t.ArchivePending && t.FixedMediaID == "" &&
		!t.Hidden && t.Status == "succeeded" && t.Stage == "completed" && t.OutputArtifact != "" &&
		t.UserID != "" && t.OrganizationID != "" && t.ProjectID != "" && outputDigest.MatchString(digest)
}

// The ledger owns enrollment. Video resolves the same task independently before writing.
func (s *Server) RunH3Archive(ctx context.Context) {
	ledger, ok := s.Ledger.(interface {
		PendingH3Archives(context.Context) ([]Task, error)
	})
	if !ok {
		return
	}
	query := ledger.PendingH3Archives
	token := os.Getenv("VIDEO_H3_ARCHIVE_TOKEN")
	if s.Profile.AppID == "video-lipsync" {
		lip, supported := s.Ledger.(interface {
			PendingLipSyncArchives(context.Context) ([]Task, error)
		})
		if !supported {
			return
		}
		query = lip.PendingLipSyncArchives
		token = os.Getenv("VIDEO_LIPSYNC_ARCHIVE_TOKEN")
	}
	if s.Profile.AppID == "video-minimax-h3-motion-transfer" {
		motion, supported := s.Ledger.(interface {
			PendingMotionArchives(context.Context) ([]Task, error)
		})
		if !supported {
			return
		}
		query = motion.PendingMotionArchives
		token = os.Getenv("VIDEO_MOTION_ARCHIVE_TOKEN")
	}
	if s.Profile.AppID == "video-minimax-h3-character-swap" {
		swap, supported := s.Ledger.(interface {
			PendingSwapArchives(context.Context) ([]Task, error)
		})
		if !supported {
			return
		}
		query = swap.PendingSwapArchives
		token = os.Getenv("VIDEO_CHARSWAP_ARCHIVE_TOKEN")
	}
	if len(token) < 32 || strings.ContainsAny(token, " \t\n\r") {
		log.Print("Video automatic archive not configured")
		return
	}
	ticker := time.NewTicker(10 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			pending, err := query(ctx)
			if err != nil {
				log.Print("Video archive query deferred")
				continue
			}
			for _, t := range pending {
				if ctx.Err() != nil {
					return
				}
				if t.AppID == s.Profile.AppID && t.pendingH3() && !s.archiveH3(ctx, t, token) {
					log.Printf("Video archive deferred for %s", t.TaskID)
				}
			}
		}
	}
}

func (s *Server) archiveH3(ctx context.Context, t Task, token string) bool {
	if !t.pendingH3() || len(token) < 32 {
		return false
	}
	digest := t.StageOutputs["output_sha256"].(string)
	payload := map[string]string{"task_id": t.TaskID, "project_id": t.ProjectID, "sha256": digest}
	var endpoint string
	switch t.AppID {
	case "video-engine-cluster":
		endpoint = h3BridgeURL + "/internal/h3/archive"
	case "video-lipsync":
		endpoint = "http://video-mcp-server:8002/internal/lipsync/archive"
	case "video-minimax-h3-motion-transfer":
		endpoint = "http://video-mcp-server:8003/internal/motion/archive"
	case "video-minimax-h3-character-swap":
		endpoint = "http://video-mcp-server:8004/internal/charswap/archive"
	default:
		return false
	}
	fields := 4
	paired := t.Tool == "h3motion.transfer" || t.Tool == "h3charswap.swap"
	if paired {
		fields = 6
		payload["comparison_sha256"], _ = t.StageOutputs["comparison_sha256"].(string)
	}
	body, _ := json.Marshal(payload)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return false
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("X-User-Id", t.UserID)
	req.Header.Set("X-Organization-Id", t.OrganizationID)
	client := http.Client{Transport: s.VideoTransport, Timeout: 3 * time.Minute, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	resp, err := client.Do(req)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 4097))
	var rec map[string]string
	if err != nil || resp.StatusCode != 200 || len(raw) > 4096 || json.Unmarshal(raw, &rec) != nil || len(rec) != fields ||
		paired && (rec["comparison_sha256"] != payload["comparison_sha256"] || !fixedMedia.MatchString(rec["comparison_artifact_id"]) || rec["comparison_artifact_id"] == rec["artifact_id"]) ||
		rec["task_id"] != t.TaskID || rec["project_id"] != t.ProjectID || rec["sha256"] != digest || !fixedMedia.MatchString(rec["artifact_id"]) {
		return false
	}
	saved, err := s.Ledger.Update(t.TaskID, func(cur *Task) {
		if cur.pendingH3() && cur.OrganizationID == t.OrganizationID && cur.UserID == t.UserID &&
			cur.ProjectID == t.ProjectID && cur.ParamsDigest == t.ParamsDigest && cur.Tool == t.Tool &&
			cur.OutputArtifact == t.OutputArtifact && cur.StageOutputs["output_sha256"] == digest {
			if paired {
				if cur.StageOutputs["comparison_sha256"] != payload["comparison_sha256"] || cur.StageOutputs["comparison_artifact_id"] != t.StageOutputs["comparison_artifact_id"] {
					return
				}
				cur.FixedComparisonID = rec["comparison_artifact_id"]
			}
			cur.FixedMediaID = rec["artifact_id"]
			cur.ArchivePending = false
		}
	})
	return err == nil && !saved.Hidden && saved.FixedMediaID == rec["artifact_id"] && (!paired || saved.FixedComparisonID == rec["comparison_artifact_id"])
}
