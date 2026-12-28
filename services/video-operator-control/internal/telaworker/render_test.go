package telaworker

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
)

func TestStageAdmittedFrames(t *testing.T) {
	r := Renderer{Artifacts: t.TempDir()}
	client := engine.HTTPClient{ArtifactRoot: r.Artifacts}
	work := t.TempDir()
	for i, role := range []string{"first", "last", "reference"} {
		id := fmt.Sprintf("art_%032x", i+1)
		dir := filepath.Join(r.Artifacts, "artifacts", id)
		if err := os.MkdirAll(dir, 0700); err != nil {
			t.Fatal(err)
		}
		payload := []byte("frame-" + role)
		hash := fmt.Sprintf("%x", sha256.Sum256(payload))
		op := "tela.station_input"
		if role == "reference" {
			op = "image"
		}
		raw, err := json.Marshal(map[string]any{
			"project_id": "example", "artifact_id": id, "operation": op, "filename": "input.png",
			"media_type": "image/png", "size": len(payload), "sha256": hash,
		})
		if err != nil {
			t.Fatal(err)
		}
		for name, data := range map[string][]byte{"metadata.json": raw, "input.png": payload} {
			if err := os.WriteFile(filepath.Join(dir, name), data, 0600); err != nil {
				t.Fatal(err)
			}
		}
		_, nativeErr := client.VerifyInputDigest("example", id, "image")
		_, fixedErr := client.VerifyTelaCache("example", id, "image")
		if (nativeErr == nil) != (op == "image") || (fixedErr == nil) != (op == "tela.station_input") {
			t.Fatal("input admission scopes crossed")
		}
		reject := func(project, kind, digest string) {
			t.Helper()
			tmp := t.TempDir()
			if _, err := r.stage(tmp, project, id, role, kind, digest); err == nil {
				t.Fatal("invalid frame accepted")
			}
			if files, err := os.ReadDir(tmp); err != nil || len(files) != 0 {
				t.Fatal("invalid frame reached staging")
			}
		}
		reject("other", "image", hash)
		reject("example", "tela-video", hash)
		reject("example", "image", "")
		reject("example", "image", strings.Repeat("0", 64))
		if _, err := r.stage(work, "example", id, role, "image", hash); err != nil {
			t.Fatalf("stage %s: %v", role, err)
		}
		if data, err := os.ReadFile(filepath.Join(work, role+".png")); err != nil || string(data) != string(payload) {
			t.Fatal("wrong staged frame")
		}
		payload[0] ^= 1
		if err := os.WriteFile(filepath.Join(dir, "input.png"), payload, 0600); err != nil {
			t.Fatal(err)
		}
		reject("example", "image", hash)
	}
}
