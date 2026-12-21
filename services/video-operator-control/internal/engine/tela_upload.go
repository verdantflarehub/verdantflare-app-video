package engine

import (
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// Uploads are scoped to one authenticated user and project. Only complete,
// digest-verified directories are made visible to the artifact reader.
type TelaChunk struct {
	Session      string
	Offset, Size int
	SHA256       string
	Data         []byte
}
type pendingInput struct {
	owner, project, dir, name, mime, digest string
	size, offset                            int
	expires                                 *time.Timer
}
type TelaUploads struct {
	mu      sync.Mutex
	pending map[string]*pendingInput
}

func (u *TelaUploads) discard(key string) {
	if p := u.pending[key]; p != nil {
		p.expires.Stop()
		os.RemoveAll(p.dir)
		delete(u.pending, key)
	}
}
func inputFormat(b []byte) (string, string) {
	mime := http.DetectContentType(b)
	switch mime {
	case "image/jpeg":
		return "input.jpg", mime
	case "image/png":
		return "input.png", mime
	case "image/webp":
		return "input.webp", mime
	case "video/mp4":
		return "input.mp4", mime
	case "audio/wave", "audio/wav":
		return "input.wav", "audio/wav"
	}
	return "", ""
}
func (u *TelaUploads) Append(owner, project string, c TelaChunk) (string, string, error) {
	invalid := errors.New("无效的素材格式、分段或摘要")
	if project == "" || owner == "" || c.Size <= 0 || c.Size > 128<<20 || len(c.Data) == 0 || len(c.Data) > 384<<10 || len(c.SHA256) != 64 || c.Offset < 0 || c.Offset > c.Size-len(c.Data) {
		return "", "", invalid
	}
	u.mu.Lock()
	defer u.mu.Unlock()
	if u.pending == nil {
		u.pending = make(map[string]*pendingInput)
	}
	root := filepath.Join((&HTTPClient{}).artifactRoot(), "artifacts")
	if c.Session == "" {
		name, mime := inputFormat(c.Data)
		if c.Offset != 0 || name == "" || len(u.pending) >= 32 {
			return "", "", invalid
		}
		if err := os.MkdirAll(root, 0755); err != nil {
			return "", "", invalid
		}
		dir, err := os.MkdirTemp(root, ".pending-tela-")
		if err != nil {
			return "", "", invalid
		}
		key := rand.Text()
		p := &pendingInput{owner: owner, project: project, dir: dir, name: name, mime: mime, digest: c.SHA256, size: c.Size}
		p.expires = time.AfterFunc(15*time.Minute, func() { u.mu.Lock(); defer u.mu.Unlock(); u.discard(key) })
		u.pending[key] = p
		c.Session = key
	}
	p := u.pending[c.Session]
	if p == nil || p.owner != owner || p.project != project || p.offset != c.Offset || p.size != c.Size || p.digest != c.SHA256 {
		return "", "", invalid
	}
	path := filepath.Join(p.dir, p.name)
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0644)
	if err != nil {
		u.discard(c.Session)
		return "", "", invalid
	}
	_, err = io.Copy(f, bytes.NewReader(c.Data))
	if closeErr := f.Close(); err != nil || closeErr != nil {
		u.discard(c.Session)
		return "", "", invalid
	}
	p.offset += len(c.Data)
	if p.offset < p.size {
		return c.Session, "", nil
	}
	defer u.discard(c.Session)
	f, err = os.Open(path)
	if err != nil {
		return "", "", invalid
	}
	h := sha256.New()
	n, err := io.Copy(h, f)
	f.Close()
	if err != nil || n != int64(p.size) || hex.EncodeToString(h.Sum(nil)) != p.digest {
		return "", "", invalid
	}
	var rnd [16]byte
	rand.Read(rnd[:])
	id := fmt.Sprintf("art_%x", rnd)
	meta := artifactMetadata{SchemaVersion: 1, ArtifactID: id, ProjectID: p.project, Operation: "tela.input", Filename: p.name, MediaType: p.mime, Size: p.size, SHA256: p.digest, CreatedAt: time.Now().UTC().Format(time.RFC3339)}
	b, err := json.Marshal(meta)
	if err != nil || os.WriteFile(filepath.Join(p.dir, "metadata.json"), b, 0644) != nil || os.Rename(p.dir, filepath.Join(root, id)) != nil {
		return "", "", invalid
	}
	return "", id, nil
}
