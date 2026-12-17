// Package telaworker runs a single leased job in a disposable worker pod.
package telaworker

import (
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/json"
	"fmt"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/tela"
	"net/http"
	"sync"
	"time"
)

type Result struct {
	Path      string
	Digest    string
	Execution map[string]any
}
type Render func(context.Context, map[string]any) (Result, error)
type Server struct {
	Token   string
	Device  tela.DeviceIdentity
	Station tela.LeaseReader
	Run     Render
	mu      sync.Mutex
	current *job
}
type job struct {
	ID        string         `json:"id"`
	Project   string         `json:"project_id"`
	Status    string         `json:"status"`
	Settled   bool           `json:"worker_settled"`
	Digest    string         `json:"output_sha256,omitempty"`
	Execution map[string]any `json:"execution,omitempty"`
	Error     string         `json:"error,omitempty"`
	hash      [32]byte
	path      string
	cancel    context.CancelFunc
}

func reply(w http.ResponseWriter, status int, data any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(data)
}
func (s *Server) Handler() http.Handler {
	m := http.NewServeMux()
	m.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) {
		d := s.Device
		reply(w, 200, map[string]any{"ready": true, "runtime_identity": map[string]any{"pod_uid": d.Pod, "container_id": d.Container, "boot_id": d.Boot, "visible_gpu_uuids": []string{d.GPU}}})
	})
	m.HandleFunc("POST /v1/tela", s.submit)
	m.HandleFunc("GET /v1/tela/{id}", s.lookup)
	m.HandleFunc("POST /v1/tela/{id}/cancel", s.lookup)
	m.HandleFunc("GET /v1/tela/{id}/content", s.lookup)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "GET" && r.URL.Path == "/readyz" && len(s.Token) >= 32 {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		if len(s.Token) < 32 || subtle.ConstantTimeCompare([]byte("Bearer "+s.Token), []byte(r.Header.Get("Authorization"))) != 1 {
			w.WriteHeader(401)
			return
		}
		m.ServeHTTP(w, r)
	})
}
func (s *Server) lookup(w http.ResponseWriter, r *http.Request) {
	s.mu.Lock()
	j := s.current
	if j == nil || j.ID != r.PathValue("id") {
		s.mu.Unlock()
		w.WriteHeader(404)
		return
	}
	if r.Method == "POST" && !j.Settled {
		j.Status = "cancelling"
		j.cancel()
	}
	snap := *j
	s.mu.Unlock()
	if r.Pattern == "GET /v1/tela/{id}/content" {
		if !snap.Settled || snap.Status != "succeeded" {
			w.WriteHeader(409)
			return
		}
		w.Header().Set("Content-Type", "video/mp4")
		http.ServeFile(w, r, snap.path)
		return
	}
	reply(w, 200, snap)
}
func (s *Server) submit(w http.ResponseWriter, r *http.Request) {
	var params map[string]any
	if json.NewDecoder(http.MaxBytesReader(w, r.Body, 128<<10)).Decode(&params) != nil {
		w.WriteHeader(400)
		return
	}
	parent := r.Header.Get("X-VF-GPU-Parent-Task-ID")
	key := fmt.Sprintf("video_task_%x", sha256.Sum256([]byte(parent+"-s1")))[:43]
	project, _ := params["project_id"].(string)
	if project == "" || parent == "" || params["idempotency_key"] != key {
		w.WriteHeader(400)
		return
	}
	if err := s.Device.VerifyGrant(r.Context(), s.Station, r.Header, time.Now()); err != nil {
		reply(w, 403, map[string]string{"code": err.Error()})
		return
	}
	raw, _ := json.Marshal(params)
	hash := sha256.Sum256(raw)
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.current != nil {
		if s.current.hash != hash {
			w.WriteHeader(409)
			return
		}
		reply(w, 200, s.current)
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Hour)
	j := &job{ID: key, Project: project, Status: "running", hash: hash, cancel: cancel}
	s.current = j
	reply(w, 202, j)
	go s.execute(ctx, j, params, r.Header.Clone())
}
func (s *Server) execute(ctx context.Context, j *job, params map[string]any, h http.Header) {
	defer j.cancel()
	finished := make(chan struct{})
	defer close(finished)
	go func() {
		ticker := time.NewTicker(3 * time.Second)
		defer ticker.Stop()
		for {
			select {
			case <-finished:
				return
			case <-ctx.Done():
				return
			case <-ticker.C:
				l, e := s.Station.Get(ctx, h.Get("X-VF-GPU-Lease-ID"))
				if e != nil {
					j.cancel()
					return
				}
				h.Set("X-VF-GPU-Expires-At", l.ExpiresAt)
				if s.Device.VerifyGrant(ctx, s.Station, h, time.Now()) != nil {
					j.cancel()
					return
				}
			}
		}
	}()
	result, err := s.Run(ctx, params)
	s.mu.Lock()
	defer s.mu.Unlock()
	j.Settled = true
	j.Execution = result.Execution
	switch {
	case j.Status == "cancelling":
		j.Status = "cancelled"
	case ctx.Err() != nil:
		j.Status = "failed"
		j.Error = "GPU_LEASE_LOST_OR_TIMEOUT"
	case err != nil || result.Path == "" || len(result.Digest) != 64:
		j.Status = "failed"
		j.Error = "TELA_RENDER_FAILED"
	default:
		j.Status = "succeeded"
		j.path = result.Path
		j.Digest = result.Digest
	}
}
