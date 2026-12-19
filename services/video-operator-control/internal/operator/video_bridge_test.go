package operator_test

import (
	"bytes"
	"encoding/json"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
	"net/http"
	"net/http/httptest"
	"testing"
)

type videoMock struct {
	t *testing.T
	s *operator.Server
}

func mockVideo(t *testing.T, s *operator.Server) {
	t.Setenv("TELA_SUBMIT_TOKEN", "submit")
	t.Setenv("TELA_CALLBACK_TOKEN", "callbackcallbackcallbackcallbackcallbackcallback")
	s.VideoTransport = videoMock{t, s}
}
func (m videoMock) RoundTrip(r *http.Request) (*http.Response, error) {
	var rpc struct {
		Params struct {
			Name      string
			Arguments json.RawMessage
		}
	}
	if json.NewDecoder(r.Body).Decode(&rpc) != nil || rpc.Params.Name != "video.tela.render" || r.Header.Get("Authorization") != "Bearer submit" {
		m.t.Fatal("invalid Video MCP call")
	}
	var scope struct {
		Project string `json:"project_id"`
	}
	json.Unmarshal(rpc.Params.Arguments, &scope)
	req := httptest.NewRequest("POST", "/internal/video/render", bytes.NewReader(rpc.Params.Arguments))
	req.Header = r.Header.Clone()
	req.Header.Set("Authorization", "Bearer callbackcallbackcallbackcallbackcallbackcallback")
	req.Header.Set("X-Project-Id", scope.Project)
	w := httptest.NewRecorder()
	m.s.ServeHTTP(w, req)
	result := httptest.NewRecorder()
	json.NewEncoder(result).Encode(map[string]any{"result": map[string]any{"structuredContent": json.RawMessage(w.Body.Bytes())}})
	return result.Result(), nil
}
