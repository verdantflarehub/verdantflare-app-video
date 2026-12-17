package engine

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"
)

var errMotionDigest = errors.New("motion artifact digest mismatch")

// collectMotionFile publishes a complete directory atomically, using the same
// identity after retries and process restarts.
func (c *HTTPClient) collectMotionFile(ctx context.Context, w Workload, project, task, remote, role, endpoint, digest string) (artifactMetadata, error) {
	expected, err := hex.DecodeString(digest)
	if err != nil || len(expected) != sha256.Size {
		return artifactMetadata{}, errMotionDigest
	}
	operation := "h3motion." + role
	identity := role
	if w.Endpoint == "tela" {
		operation = "tela." + role
		identity = operation
	}
	key, _ := json.Marshal([]string{project, task, identity})
	sum := sha256.Sum256(key)
	id := "art_" + hex.EncodeToString(sum[:16])
	lookup := func() (artifactMetadata, error) {
		meta, err := c.readArtifactMeta(id)
		if err != nil {
			return artifactMetadata{}, err
		}
		if meta.SHA256 != digest || meta.Operation != operation {
			return artifactMetadata{}, errMotionDigest
		}
		return meta, c.VerifyInput(project, id, "video")
	}
	if meta, err := lookup(); err == nil || !errors.Is(err, os.ErrNotExist) {
		return meta, err
	}
	root := filepath.Join(c.artifactRoot(), "artifacts")
	if err := os.MkdirAll(root, 0750); err != nil {
		return artifactMetadata{}, err
	}
	pending, err := os.MkdirTemp(root, ".pending-motion-")
	if err != nil {
		return artifactMetadata{}, err
	}
	defer os.RemoveAll(pending)
	u := strings.TrimRight(w.URL, "/") + "/v1/" + w.Endpoint + "/" + url.PathEscape(remote) + "/" + endpoint
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return artifactMetadata{}, err
	}
	for k, v := range auth(w, nil) {
		req.Header.Set(k, v)
	}
	resp, err := c.hc().Do(req)
	if err != nil {
		return artifactMetadata{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return artifactMetadata{}, fmt.Errorf("read motion %s: HTTP %d", role, resp.StatusCode)
	}
	filename := role + ".mp4"
	out, err := os.Create(filepath.Join(pending, filename))
	if err != nil {
		return artifactMetadata{}, err
	}
	h := sha256.New()
	const limit = 1 << 30
	n, copyErr := io.Copy(io.MultiWriter(out, h), io.LimitReader(resp.Body, limit+1))
	closeErr := out.Close()
	if copyErr != nil {
		return artifactMetadata{}, copyErr
	}
	if closeErr != nil {
		return artifactMetadata{}, closeErr
	}
	if n == 0 || n > limit || hex.EncodeToString(h.Sum(nil)) != digest {
		return artifactMetadata{}, errMotionDigest
	}
	meta := artifactMetadata{SchemaVersion: 1, ArtifactID: id, ProjectID: project, Operation: operation, Filename: filename, MediaType: "video/mp4", Size: int(n), SHA256: digest, CreatedAt: time.Now().UTC().Format(time.RFC3339Nano)}
	data, err := json.Marshal(meta)
	if err != nil {
		return artifactMetadata{}, err
	}
	if err = os.WriteFile(filepath.Join(pending, "metadata.json"), data, 0640); err != nil {
		return artifactMetadata{}, err
	}
	if err = os.Rename(pending, filepath.Join(root, id)); err != nil {
		if _, statErr := os.Stat(filepath.Join(root, id)); statErr == nil {
			return lookup()
		}
		return artifactMetadata{}, err
	}
	return meta, nil
}
