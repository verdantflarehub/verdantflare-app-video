package engine

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestMotionArtifactInputs(t *testing.T) {
	c := &HTTPClient{ArtifactRoot: t.TempDir()}
	id := "art_" + strings.Repeat("a", 32)
	dir := filepath.Join(c.ArtifactRoot, "artifacts", id)
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	data := []byte("payload")
	meta := artifactMetadata{ArtifactID: id, ProjectID: "p1", Filename: "input.mp4", MediaType: "video/mp4", Size: len(data), SHA256: fmt.Sprintf("%x", sha256.Sum256(data))}
	raw, err := json.Marshal(meta)
	if err != nil {
		t.Fatal(err)
	}
	write := func(name string, b []byte) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), b, 0600); err != nil {
			t.Fatal(err)
		}
	}
	write("metadata.json", raw)
	write(meta.Filename, data)
	if err := c.VerifyInput("p1", id, "video"); err != nil {
		t.Fatal(err)
	}
	if err := c.VerifyInput("p2", id, "video"); err == nil || !strings.HasPrefix(err.Error(), "NOT_FOUND") {
		t.Fatal(err)
	}
	if err := c.VerifyInput("p1", id, "image"); err == nil {
		t.Fatal("video accepted in image role")
	}
	write(meta.Filename, []byte("changed"))
	if err := c.VerifyInput("p1", id, "video"); err == nil {
		t.Fatal("same-length modified bytes accepted")
	}
}
