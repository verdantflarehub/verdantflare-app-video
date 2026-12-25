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

// Metadata stays inside the private staging directory until publication.
// The actual file length is the committed offset, including after a restart.
type uploadState struct {
	Binding, Digest string
	Size            int
	Expires         time.Time
}

func binding(owner, project string) string {
	raw, _ := json.Marshal([]string{owner, project})
	return fmt.Sprintf("%x", sha256.Sum256(raw))
}

func sessionDir(root, key string) string {
	return filepath.Join(root, fmt.Sprintf(".pending-tela-%x", sha256.Sum256([]byte(key))))
}

func (u *TelaUploads) track(key string, p *pendingInput, deadline time.Time) {
	if u.pending == nil {
		u.pending = make(map[string]*pendingInput)
	}
	u.pending[key] = p
	p.expires = time.AfterFunc(time.Until(deadline), func() {
		u.mu.Lock()
		defer u.mu.Unlock()
		if u.pending[key] == p {
			u.discard(key)
		}
	})
}

func (u *TelaUploads) resume(owner, project string, c TelaChunk) *pendingInput {
	if owner == "" || project == "" || c.Session == "" || len(c.Session) > 128 {
		return nil
	}
	if p := u.pending[c.Session]; p != nil {
		if p.owner != owner || p.project != project || p.size != c.Size || p.digest != c.SHA256 {
			return nil
		}
		return p
	}
	if len(u.pending) >= 32 {
		return nil
	}
	dir := sessionDir(filepath.Join((&HTTPClient{}).artifactRoot(), "artifacts"), c.Session)
	d, err := os.Lstat(dir)
	if err != nil || !d.IsDir() {
		return nil
	}
	raw, err := os.ReadFile(filepath.Join(dir, "session.json"))
	var state uploadState
	if err != nil || json.Unmarshal(raw, &state) != nil || state.Binding != binding(owner, project) || state.Digest != c.SHA256 || state.Size != c.Size || !time.Now().Before(state.Expires) {
		return nil
	}
	path := filepath.Join(dir, "payload")
	info, err := os.Lstat(path)
	if err != nil || !info.Mode().IsRegular() || info.Size() <= 0 || info.Size() >= int64(state.Size) {
		return nil
	}
	p := &pendingInput{owner: owner, project: project, dir: dir, digest: c.SHA256, size: c.Size, offset: int(info.Size())}
	u.track(c.Session, p, state.Expires)
	return p
}

// Offset is for the authorized execution bridge only.
func (u *TelaUploads) Offset(owner, project string, c TelaChunk) (int, error) {
	u.mu.Lock()
	defer u.mu.Unlock()
	p := u.resume(owner, project, c)
	if p == nil {
		return 0, errors.New("invalid upload session")
	}
	return p.offset, nil
}

type pendingInput struct {
	owner, project, dir, digest string
	size, offset                int
	expires                     *time.Timer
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
	root := filepath.Join((&HTTPClient{}).artifactRoot(), "artifacts")
	if c.Session == "" {
		name, _ := inputFormat(c.Data)
		if c.Offset != 0 || name == "" || len(u.pending) >= 32 {
			return "", "", invalid
		}
		if err := os.MkdirAll(root, 0755); err != nil {
			return "", "", invalid
		}
		key := rand.Text()
		dir := sessionDir(root, key)
		if os.Mkdir(dir, 0700) != nil {
			return "", "", invalid
		}
		deadline := time.Now().Add(15 * time.Minute)
		p := &pendingInput{owner: owner, project: project, dir: dir, digest: c.SHA256, size: c.Size}
		u.track(key, p, deadline)
		raw, err := json.Marshal(uploadState{binding(owner, project), c.SHA256, c.Size, deadline})
		if err != nil || os.WriteFile(filepath.Join(dir, "session.json"), raw, 0600) != nil {
			u.discard(key)
			return "", "", invalid
		}
		c.Session = key
	}
	p := u.resume(owner, project, c)
	if p == nil || p.offset != c.Offset {
		return "", "", invalid
	}
	path := filepath.Join(p.dir, "payload")
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0644)
	if err != nil {
		u.discard(c.Session)
		return "", "", invalid
	}
	_, err = io.Copy(f, bytes.NewReader(c.Data))
	if err == nil {
		err = f.Sync()
	}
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
	var head [512]byte
	nhead, err := f.Read(head[:])
	name, mime := inputFormat(head[:nhead])
	if err != nil || name == "" {
		f.Close()
		return "", "", invalid
	}
	h := sha256.New()
	n, err := io.Copy(h, io.MultiReader(bytes.NewReader(head[:nhead]), f))
	f.Close()
	if err != nil || n != int64(p.size) || hex.EncodeToString(h.Sum(nil)) != p.digest {
		return "", "", invalid
	}
	var rnd [16]byte
	rand.Read(rnd[:])
	id := fmt.Sprintf("art_%x", rnd)
	meta := artifactMetadata{SchemaVersion: 1, ArtifactID: id, ProjectID: p.project, Operation: "tela.input", Filename: name, MediaType: mime, Size: p.size, SHA256: p.digest, CreatedAt: time.Now().UTC().Format(time.RFC3339)}
	b, err := json.Marshal(meta)
	if err != nil || os.WriteFile(filepath.Join(p.dir, "metadata.json"), b, 0644) != nil ||
		os.Rename(path, filepath.Join(p.dir, name)) != nil ||
		os.Remove(filepath.Join(p.dir, "session.json")) != nil ||
		os.Rename(p.dir, filepath.Join(root, id)) != nil {
		return "", "", invalid
	}
	return "", id, nil
}
