package mcpreg

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"testing"
	"time"
)

// fakeEtcd emulates the etcd v3 JSON gateway endpoints used by the publisher.
type fakeEtcd struct {
	mu          sync.Mutex
	user, pass  string
	validToken  string
	leases      map[string]int64 // id -> ttl
	kv          map[string][]byte
	kvLease     map[string]string
	nextLease   int
	calls       []string
	expireLease bool // next keepalive reports TTL 0
	dropToken   bool // next authed call answers 401
}

func newFakeEtcd(user, pass string) *fakeEtcd {
	return &fakeEtcd{user: user, pass: pass, leases: map[string]int64{}, kv: map[string][]byte{}, kvLease: map[string]string{}}
}

func (f *fakeEtcd) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, r.URL.Path)
	var in map[string]any
	_ = json.NewDecoder(r.Body).Decode(&in)
	write := func(v any) { _ = json.NewEncoder(w).Encode(v) }
	if r.URL.Path == "/v3/auth/authenticate" {
		if in["name"] != f.user || in["password"] != f.pass {
			w.WriteHeader(http.StatusBadRequest)
			write(map[string]any{"code": 3, "message": "authentication failed"})
			return
		}
		f.validToken = fmt.Sprintf("tok-%d", len(f.calls))
		write(map[string]any{"header": map[string]any{}, "token": f.validToken})
		return
	}
	if f.user != "" {
		if f.dropToken {
			f.dropToken = false
			f.validToken = ""
		}
		if r.Header.Get("Authorization") == "" || r.Header.Get("Authorization") != f.validToken {
			w.WriteHeader(http.StatusUnauthorized)
			write(map[string]any{"code": 16, "message": "invalid auth token"})
			return
		}
	}
	switch r.URL.Path {
	case "/v3/lease/grant":
		f.nextLease++
		id := fmt.Sprintf("%d", 7000+f.nextLease)
		ttl := int64(in["TTL"].(float64))
		f.leases[id] = ttl
		write(map[string]any{"ID": id, "TTL": fmt.Sprint(ttl)})
	case "/v3/kv/put":
		key, _ := base64.StdEncoding.DecodeString(in["key"].(string))
		val, _ := base64.StdEncoding.DecodeString(in["value"].(string))
		lease, _ := in["lease"].(string)
		if _, ok := f.leases[lease]; !ok {
			w.WriteHeader(http.StatusNotFound)
			write(map[string]any{"code": 5, "message": "requested lease not found"})
			return
		}
		f.kv[string(key)], f.kvLease[string(key)] = val, lease
		write(map[string]any{"header": map[string]any{}})
	case "/v3/lease/keepalive":
		id, _ := in["ID"].(string)
		ttl, ok := f.leases[id]
		if f.expireLease || !ok {
			f.expireLease = false
			delete(f.leases, id)
			for k, l := range f.kvLease {
				if l == id {
					delete(f.kv, k)
					delete(f.kvLease, k)
				}
			}
			ttl = 0
		}
		// Streaming gateway: newline-delimited result frames.
		fmt.Fprintf(w, "{\"result\":{\"ID\":%q,\"TTL\":%q}}\n", id, fmt.Sprint(ttl))
	case "/v3/lease/revoke":
		id, _ := in["ID"].(string)
		delete(f.leases, id)
		for k, l := range f.kvLease {
			if l == id {
				delete(f.kv, k)
				delete(f.kvLease, k)
			}
		}
		write(map[string]any{"header": map[string]any{}})
	default:
		w.WriteHeader(http.StatusNotFound)
	}
}

func (f *fakeEtcd) get(key string) []byte {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.kv[key]
}

var testTools = []Tool{
	{Name: "videolipsync.sync", Description: "Lip-sync a video to an audio track.", InputSchema: map[string]any{"type": "object"}},
	{Name: "videolipsync.status", Description: "Read one task of this operator.", InputSchema: map[string]any{"type": "object"}},
}

const testEndpoint = "http://video-lipsync-control.verdantflare-app.svc.cluster.local:8080/mcp"

func TestBuildMatchesStudioContract(t *testing.T) {
	now := time.Date(2026, 12, 9, 8, 0, 0, 0, time.UTC)
	reg, err := Build("video-lipsync", "inst-01", testEndpoint, "0.1.6", testTools, now)
	if err != nil {
		t.Fatal(err)
	}
	if reg.Key() != "/verdantflare/mcp/services/video-lipsync" || reg.Domain != "video-lipsync" || reg.AppID != "video-lipsync" || reg.InstallationID != "inst-01" {
		t.Fatalf("identity: %+v", reg)
	}
	if reg.HealthEndpoint != "http://video-lipsync-control.verdantflare-app.svc.cluster.local:8080/healthz" || reg.UpdatedAt != "2026-12-09T08:00:00Z" {
		t.Fatalf("endpoints: %+v", reg)
	}
	// Endpoint host must bind to the declared studio mcp.service (Studio endpointMatchesDeclaredService).
	u, _ := url.Parse(reg.Endpoint)
	if u.Hostname() != "video-lipsync-control.verdantflare-app.svc.cluster.local" {
		t.Fatalf("host = %s", u.Hostname())
	}
	raw, _ := json.Marshal(reg)
	var wire map[string]any
	_ = json.Unmarshal(raw, &wire)
	for _, k := range []string{"domain", "app_id", "installation_id", "endpoint", "health_endpoint", "version", "updated_at", "tools"} {
		if _, ok := wire[k]; !ok {
			t.Fatalf("wire payload lacks %q: %s", k, raw)
		}
	}
	tool := wire["tools"].([]any)[0].(map[string]any)
	if _, ok := tool["inputSchema"]; !ok {
		t.Fatalf("tool lacks inputSchema: %v", tool)
	}

	bad := []struct {
		name                   string
		app, endpoint, version string
		tools                  []Tool
	}{
		{"app id", "Video_Lipsync", testEndpoint, "0.1.6", testTools},
		{"path", "video-lipsync", strings.TrimSuffix(testEndpoint, "/mcp"), "0.1.6", testTools},
		{"query", "video-lipsync", testEndpoint + "?x=1", "0.1.6", testTools},
		{"version", "video-lipsync", testEndpoint, "latest", testTools},
		{"hyphen tool", "video-lipsync", testEndpoint, "0.1.6", []Tool{{Name: "video-lipsync.sync", Description: "d", InputSchema: map[string]any{}}}},
		{"no description", "video-lipsync", testEndpoint, "0.1.6", []Tool{{Name: "videolipsync.sync", InputSchema: map[string]any{}}}},
		{"nil schema", "video-lipsync", testEndpoint, "0.1.6", []Tool{{Name: "videolipsync.sync", Description: "d"}}},
		{"empty", "video-lipsync", testEndpoint, "0.1.6", nil},
	}
	for _, b := range bad {
		if _, err := Build(b.app, "i", b.endpoint, b.version, b.tools, now); err == nil {
			t.Errorf("%s: accepted", b.name)
		}
	}
}

func newPublisher(t *testing.T, f *fakeEtcd, user, pass string) *Publisher {
	t.Helper()
	srv := httptest.NewServer(f)
	t.Cleanup(srv.Close)
	cli, err := NewClient(srv.URL, user, pass)
	if err != nil {
		t.Fatal(err)
	}
	return &Publisher{
		Client: cli, TTL: 30,
		Registration: func(now time.Time) (Registration, error) {
			return Build("video-lipsync", "inst-01", testEndpoint, "0.1.6", testTools, now)
		},
		Logf: func(string, ...any) {},
	}
}

func TestPublishKeepAliveRepublishAndRevoke(t *testing.T) {
	f := newFakeEtcd("video-lipsync", "s3cret")
	p := newPublisher(t, f, "video-lipsync", "s3cret")
	ctx := context.Background()
	if err := p.Tick(ctx); err != nil {
		t.Fatal(err)
	}
	key := "/verdantflare/mcp/services/video-lipsync"
	var reg Registration
	if err := json.Unmarshal(f.get(key), &reg); err != nil || reg.AppID != "video-lipsync" || reg.InstallationID != "inst-01" || len(reg.Tools) != 2 {
		t.Fatalf("published %s (%v)", f.get(key), err)
	}
	first := p.Lease()
	if first == "" || f.kvLease[key] != first || f.leases[first] != 30 {
		t.Fatalf("lease binding: %q %v", first, f.kvLease)
	}

	// Healthy keepalive keeps the same lease.
	if err := p.Tick(ctx); err != nil || p.Lease() != first {
		t.Fatalf("keepalive: %v lease=%s", err, p.Lease())
	}

	// Lease lost (etcd restart / TTL 0): republish under a new lease.
	f.expireLease = true
	if err := p.Tick(ctx); err != nil {
		t.Fatal(err)
	}
	if p.Lease() == first || p.Lease() == "" || f.get(key) == nil {
		t.Fatalf("republish after expiry: lease=%s value=%s", p.Lease(), f.get(key))
	}

	// Expired auth token: transparently re-authenticate.
	f.dropToken = true
	if err := p.Tick(ctx); err != nil {
		t.Fatalf("re-auth: %v", err)
	}

	if err := p.Close(ctx); err != nil {
		t.Fatal(err)
	}
	if f.get(key) != nil || p.Lease() != "" {
		t.Fatalf("revoke must delete the registration")
	}
	auths := 0
	for _, c := range f.calls {
		if c == "/v3/auth/authenticate" {
			auths++
		}
	}
	if auths != 2 {
		t.Fatalf("authenticate calls = %d (%v)", auths, f.calls)
	}
}

func TestCanceledHeartbeatRetainsLeaseForClose(t *testing.T) {
	f := newFakeEtcd("", "")
	p := newPublisher(t, f, "", "")
	if err := p.Publish(context.Background()); err != nil {
		t.Fatal(err)
	}
	key := "/verdantflare/mcp/services/video-lipsync"
	lease := p.Lease()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := p.Tick(ctx); err == nil || p.Lease() != lease || lease == "" {
		t.Fatal("lost lease during shutdown")
	}
	if err := p.Close(context.Background()); err != nil || f.get(key) != nil {
		t.Fatal("registration survived shutdown", err)
	}
}

func TestRunRevokesOnShutdownWithoutAuth(t *testing.T) {
	f := newFakeEtcd("", "")
	p := newPublisher(t, f, "", "")
	p.Interval = 10 * time.Millisecond
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { p.Run(ctx); close(done) }()
	key := "/verdantflare/mcp/services/video-lipsync"
	deadline := time.Now().Add(2 * time.Second)
	for f.get(key) == nil && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if f.get(key) == nil {
		t.Fatal("registration never published")
	}
	time.Sleep(40 * time.Millisecond) // a few keepalives
	cancel()
	<-done
	if f.get(key) != nil {
		t.Fatal("registration survived shutdown")
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	keepalives := 0
	for _, c := range f.calls {
		if c == "/v3/lease/keepalive" {
			keepalives++
		}
	}
	if keepalives == 0 {
		t.Fatalf("no keepalive heartbeat: %v", f.calls)
	}
}

func TestClientFailsOverEndpointsAndRejectsBadCredentials(t *testing.T) {
	f := newFakeEtcd("u", "p")
	srv := httptest.NewServer(f)
	defer srv.Close()
	cli, err := NewClient("http://127.0.0.1:1, "+srv.URL, "u", "wrong")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := cli.Grant(context.Background(), 30); err == nil {
		t.Fatal("bad credentials accepted")
	}
	cli.Password = "p"
	if _, err := cli.Grant(context.Background(), 30); err != nil {
		t.Fatalf("failover grant: %v", err)
	}
	if _, err := NewClient("", "", ""); err == nil {
		t.Fatal("empty endpoints accepted")
	}
	if _, err := NewClient("http://user:pw@etcd:2379", "", ""); err == nil {
		t.Fatal("userinfo endpoint accepted")
	}
}
