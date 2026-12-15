package engine

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"path/filepath"
	"time"
)

// ProbeMotion is called after VerifyInput and before the task or GPU lease exists.
func (c *HTTPClient) ProbeMotion(ctx context.Context, project, id string) (map[string]any, error) {
	if !projectArtifactID.MatchString(id) {
		return nil, errors.New("INVALID_ARGUMENT: invalid source ID")
	}
	meta, err := c.readArtifactMeta(id)
	if err != nil || meta.ProjectID != project || !filepath.IsLocal(meta.Filename) || filepath.Base(meta.Filename) != meta.Filename {
		return nil, errors.New("NOT_FOUND: source unavailable in project")
	}
	ctx, cancel := context.WithTimeout(ctx, 25*time.Second)
	defer cancel()
	path := filepath.Join(c.artifactRoot(), "artifacts", id, meta.Filename)
	data, err := exec.CommandContext(ctx, "python3", "-m", "h3_motion_transfer.probe", path).Output()
	if err != nil {
		return nil, errors.New("PROBE_UNAVAILABLE: media probe did not finish")
	}
	var output map[string]any
	if json.Unmarshal(data, &output) != nil {
		return nil, errors.New("PROBE_UNAVAILABLE: invalid probe response")
	}
	if reason, ok := output["error"].(string); ok {
		return nil, fmt.Errorf("INVALID_ARGUMENT: %s", reason)
	}
	if output["frames"] != float64(336) || output["fps"] != float64(24) {
		return nil, errors.New("PROBE_UNAVAILABLE: incomplete probe response")
	}
	return output, nil
}
