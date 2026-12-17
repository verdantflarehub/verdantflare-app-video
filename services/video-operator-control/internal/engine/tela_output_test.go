package engine

import (
	"strings"
	"testing"
)

func TestTelaOutputPart(t *testing.T) {
	c := &HTTPClient{ArtifactRoot: t.TempDir()}
	m, err := c.saveArtifactBytes("p", "tela.output", "output.mp4", "video/mp4", []byte(strings.Repeat("x", 384*1024)+"z"))
	if err != nil {
		t.Fatal(err)
	}
	part, err := c.TelaOutputPart("p", m.ArtifactID, 1)
	if err != nil || string(part["data"].([]byte)) != "z" || part["sha256"] != m.SHA256 {
		t.Fatal(err)
	}
	for _, bad := range []struct {
		project, id string
		index       int
	}{{"q", m.ArtifactID, 0}, {"p", "../x", 0}, {"p", m.ArtifactID, 2}, {"p", m.ArtifactID, -1}} {
		if _, err := c.TelaOutputPart(bad.project, bad.id, bad.index); err == nil {
			t.Fatal("invalid content request accepted")
		}
	}
}
