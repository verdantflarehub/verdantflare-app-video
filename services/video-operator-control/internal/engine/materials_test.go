package engine

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestMaterialsProjectAndType(t *testing.T) {
	c := HTTPClient{ArtifactRoot: t.TempDir()}
	for _, f := range []struct{ id, project, mime, name string }{{"a", "one", "image/png", "a.png"}, {"b", "two", "video/mp4", "other.mp4"}, {"c", "one", "text/plain", "notes"}, {"d", "one", "video/mp4", "../private.mp4"}} {
		id := "art_" + strings.Repeat(f.id, 32)
		dir := filepath.Join(c.ArtifactRoot, "artifacts", id)
		if err := os.MkdirAll(dir, 0700); err != nil {
			t.Fatal(err)
		}
		raw, _ := json.Marshal(artifactMetadata{ArtifactID: id, ProjectID: f.project, MediaType: f.mime, Filename: f.name, SHA256: strings.Repeat("a", 64), Size: 1})
		if e := os.WriteFile(filepath.Join(dir, "metadata.json"), raw, 0600); e != nil {
			t.Fatal(e)
		}
		if filepath.IsLocal(f.name) {
			if e := os.WriteFile(filepath.Join(dir, f.name), []byte("x"), 0600); e != nil {
				t.Fatal(e)
			}
		}
	}
	list, e := c.Materials(t.Context(), "one")
	if e != nil || len(list) != 1 || list[0].Name != "a.png" {
		t.Fatal(list, e)
	}
	if _, e = c.VerifyInputDigest("one", list[0].ID, "image"); e == nil {
		t.Fatal("trusted listed digest")
	}
}
