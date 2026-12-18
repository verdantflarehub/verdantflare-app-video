package engine

import (
	"context"
	"encoding/json"
	"errors"
	"os/exec"
	"path/filepath"
	"strconv"
	"time"
)

// ProbeTela reads only a previously authorized project artifact.
func (c *HTTPClient) ProbeTela(ctx context.Context, project, id string) (int, bool, error) {
	if !projectArtifactID.MatchString(id) {
		return 0, false, errors.New("INVALID_ARGUMENT: invalid source ID")
	}
	meta, err := c.readArtifactMeta(id)
	if err != nil || meta.ProjectID != project || !filepath.IsLocal(meta.Filename) || filepath.Base(meta.Filename) != meta.Filename {
		return 0, false, errors.New("NOT_FOUND: source unavailable in project")
	}
	ctx, cancel := context.WithTimeout(ctx, 25*time.Second)
	defer cancel()
	path := filepath.Join(c.artifactRoot(), "artifacts", id, meta.Filename)
	data, err := exec.CommandContext(ctx, "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", "mov", "-threads", "2", "-count_frames", "-show_entries", "stream=codec_type,nb_read_frames", "-of", "json", path).Output()
	if err != nil {
		return 0, false, errors.New("PROBE_UNAVAILABLE: 无法读取续写源片，请检查 MP4 文件后重试。")
	}
	return parseTelaProbe(data)
}
func parseTelaProbe(data []byte) (int, bool, error) {
	var probe struct {
		Streams []struct {
			Kind  string `json:"codec_type"`
			Count string `json:"nb_read_frames"`
		}
	}
	if json.Unmarshal(data, &probe) != nil {
		return 0, false, errors.New("PROBE_UNAVAILABLE: invalid probe response")
	}
	video, audio := false, false
	frames := 0
	for _, s := range probe.Streams {
		if s.Kind == "audio" {
			audio = true
		}
		if s.Kind == "video" && !video {
			video = true
			frames, _ = strconv.Atoi(s.Count)
		}
	}
	if frames <= 0 {
		return 0, false, errors.New("INVALID_ARGUMENT: 续写源片缺少可读取的视频帧。")
	}
	return frames, audio, nil
}
