package engine

import (
	"crypto/sha256"
	"fmt"
	"testing"
)

func TestTelaInputChunks(t *testing.T) {
	t.Setenv("VIDEO_ARTIFACT_ROOT", t.TempDir())
	var uploads TelaUploads
	wav := []byte("RIFFxxxxWAVEfmt wavetest")
	c := TelaChunk{Data: wav[:16], Size: len(wav), SHA256: fmt.Sprintf("%x", sha256.Sum256(wav))}
	key, id, err := uploads.Append("user", "p", c)
	if err != nil || id != "" || key == "" {
		t.Fatal(err)
	}
	c.Session = key
	c.Offset = 16
	c.Data = wav[16:]
	if _, _, err = uploads.Append("other", "p", c); err == nil {
		t.Fatal("foreign session")
	}
	if _, _, err = uploads.Append("user", "q", c); err == nil {
		t.Fatal("foreign project")
	}
	_, id, err = uploads.Append("user", "p", c)
	if err != nil {
		t.Fatal(err)
	}
	client := &HTTPClient{}
	if hash, e := client.VerifyInputDigest("p", id, "tela-audio"); e != nil || hash != c.SHA256 {
		t.Fatal(e)
	}
	if _, e := client.TelaMediaPart("p", id, 0, c.SHA256); e != nil {
		t.Fatal(e)
	}
	if _, _, err = uploads.Append("user", "p", c); err == nil {
		t.Fatal("replay")
	}
	c.Session = ""
	c.Offset = 0
	c.Data = append(wav, 1)
	c.Size++
	if _, _, err = uploads.Append("user", "p", c); err == nil {
		t.Fatal("bad digest")
	}
}
