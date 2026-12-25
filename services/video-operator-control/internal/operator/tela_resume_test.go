package operator

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
)

func TestTelaResumeAfterExit(t *testing.T) {
	token := strings.Repeat("r", 48)
	t.Setenv("TELA_CALLBACK_TOKEN", token)
	s := Server{Profile: Profile{AppID: "tela", ProjectScopedReads: true}, ProjectACL: archiveACL(true)}
	wav := []byte("RIFFxxxxWAVEfmt wavetest")
	c := engine.TelaChunk{Size: len(wav), SHA256: fmt.Sprintf("%x", sha256.Sum256(wav))}
	send := func(user, auth string, want int) []byte {
		b, _ := json.Marshal(c)
		req := httptest.NewRequest("POST", "/internal/video/materials", bytes.NewReader(b))
		req.Header.Set("X-User-Id", user)
		req.Header.Set("X-Organization-Id", "org")
		req.Header.Set("X-Project-Id", "prj")
		req.Header.Set("Authorization", "Bearer "+auth)
		w := httptest.NewRecorder()
		s.ServeHTTP(w, req)
		if w.Code != want {
			t.Fatalf("got %d want %d", w.Code, want)
		}
		return w.Body.Bytes()
	}
	if dir := os.Getenv("TELA_TEST_CHILD_ROOT"); dir != "" {
		t.Setenv("VIDEO_ARTIFACT_ROOT", dir)
		c.Data = wav[:16]
		if err := os.WriteFile(filepath.Join(dir, "first.json"), send("u", token, 200), 0600); err != nil {
			t.Fatal(err)
		}
		return
	}
	dir := t.TempDir()
	t.Setenv("VIDEO_ARTIFACT_ROOT", dir)
	cmd := exec.Command(os.Args[0], "-test.run=^TestTelaResumeAfterExit$")
	cmd.Env = append(os.Environ(), "TELA_TEST_CHILD_ROOT="+dir)
	if raw, err := cmd.CombinedOutput(); err != nil {
		t.Fatal(err, string(raw))
	}
	raw, err := os.ReadFile(filepath.Join(dir, "first.json"))
	var result struct {
		Session, ID string
		Offset      int
	}
	if err != nil || json.Unmarshal(raw, &result) != nil || result.Session == "" {
		t.Fatal("missing session")
	}
	c.Session = result.Session
	send("u", "wrong", 401)
	send("other", token, 404)
	s.ProjectACL = archiveACL(false)
	send("u", token, 403)
	s.ProjectACL = archiveACL(true)
	result.Offset = 0
	if json.Unmarshal(send("u", token, 200), &result) != nil || result.Offset != 16 {
		t.Fatal("bad offset")
	}
	c.Data = wav[16:]
	c.Offset = result.Offset
	send("other", token, 400)
	if json.Unmarshal(send("u", token, 200), &result) != nil || result.ID == "" || result.Offset != len(wav) {
		t.Fatal("bad completion")
	}
	send("u", token, 400)
}
