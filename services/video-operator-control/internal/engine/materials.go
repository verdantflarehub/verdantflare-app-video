package engine

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"sort"
)

// Material is a project-scoped listing hint. Admission re-hashes the file.
type Material struct {
	ID        string `json:"id"`
	Name      string `json:"name"`
	MediaType string `json:"mediaType"`
	CreatedAt string `json:"createdAt"`
	SHA256    string `json:"sha256"`
}

func (c *HTTPClient) Materials(ctx context.Context, project string) ([]Material, error) {
	out := []Material{}
	if project == "" {
		return out, nil
	}
	root := filepath.Join(c.artifactRoot(), "artifacts")
	entries, err := os.ReadDir(root)
	if err != nil {
		return nil, err
	}
	for _, entry := range entries {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		id := entry.Name()
		if !entry.IsDir() || !projectArtifactID.MatchString(id) {
			continue
		}
		dir := filepath.Join(root, id)
		meta, err := os.Lstat(filepath.Join(dir, "metadata.json"))
		if err != nil || !meta.Mode().IsRegular() || meta.Size() > 65536 {
			continue
		}
		m, err := c.readArtifactMeta(id)
		if err != nil || m.ArtifactID != id || m.Operation == stationCache || m.ProjectID != project || !filepath.IsLocal(m.Filename) || filepath.Base(m.Filename) != m.Filename || m.Filename == "metadata.json" {
			continue
		}
		switch m.MediaType {
		case "image/png", "image/jpeg", "image/webp", "video/mp4":
		default:
			continue
		}
		if sum, e := hex.DecodeString(m.SHA256); e != nil || len(sum) != sha256.Size {
			continue
		}
		file, e := os.Lstat(filepath.Join(dir, m.Filename))
		if e != nil || !file.Mode().IsRegular() || m.Size <= 0 || m.Size > 1<<30 || file.Size() != int64(m.Size) {
			continue
		}
		out = append(out, Material{id, m.Filename, m.MediaType, m.CreatedAt, m.SHA256})
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].CreatedAt > out[j].CreatedAt })
	return out, nil
}
