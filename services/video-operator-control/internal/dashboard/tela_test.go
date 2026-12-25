package dashboard

import (
	"bytes"
	"encoding/json"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestTelaRelease(t *testing.T) {
	r := Release{AppID: "tela", AppVersion: "0.1.0"}
	b := Bundle(r)
	for _, file := range []string{"registration.json", "dashboard-declaration.json"} {
		for _, grant := range []string{"artifact.read", "artifact.write"} {
			if !bytes.Contains(b[file], []byte(grant)) {
				t.Fatal("missing grant", file, grant)
			}
		}
	}
	for _, path := range []string{"/inputs/", "/content/"} {
		if bytes.Contains(b["registration.json"], []byte(path)) {
			t.Fatal("exposed binary task route")
		}
	}
	idx := b["asset-index.json"]
	if bytes.Equal(idx, AssetIndex()) || !bytes.Contains(b["dashboard-declaration.json"], []byte("sha256:"+hexSum(idx))) {
		t.Fatal("incorrect asset binding")
	}
	var m struct{ Files map[string]string }
	if json.Unmarshal(idx, &m) != nil || len(m.Files) != 3 {
		t.Fatal(string(idx))
	}
	token := strings.Repeat("t", 32)
	h := NewHandler(r, token)
	for _, name := range []string{"index.html", "static/tela.js", "static/tela.css"} {
		req := httptest.NewRequest("GET", AssetPath+name, nil)
		req.Header.Set("Authorization", "Bearer "+token)
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != 200 || hexSum(w.Body.Bytes()) != m.Files[name] {
			t.Fatal(name, w.Code)
		}
	}
}
