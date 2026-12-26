// Package mcpreg publishes the operator's runtime MCP registration to
// /verdantflare/mcp/services/<appId> in the Station etcd, using the etcd v3
// JSON gateway (auth/authenticate, lease/grant, kv/put, lease/keepalive,
// lease/revoke). Studio's MCP gateway only routes a tool when three facts
// agree (resolveToolTableLocked): the Core installed fact (appId +
// installationId), the Control release studio.mcp declaration (service +
// tools) and this registration (same appId, installationId, an endpoint on
// the declared Service, and the declared tool names).
package mcpreg

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

// ServicesPrefix mirrors Studio internal/mcp.ServicesPrefix.
const ServicesPrefix = "/verdantflare/mcp/services/"

// Validation patterns mirror Studio internal/mcp (gateway.go).
var (
	domainPattern  = regexp.MustCompile(`^[a-z][a-z0-9_-]*$`)
	toolPattern    = regexp.MustCompile(`^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$`)
	versionPattern = regexp.MustCompile(`^v?[0-9]+\.[0-9]+\.[0-9]+.*$`)
)

// Tool is one advertised MCP tool.
type Tool struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"inputSchema"`
}

// Registration is the JSON value stored under ServicesPrefix+Domain. Field
// names match Studio internal/mcp.ServiceRegistration.
type Registration struct {
	Domain         string `json:"domain"`
	AppID          string `json:"app_id"`
	InstallationID string `json:"installation_id,omitempty"`
	Endpoint       string `json:"endpoint"`
	HealthEndpoint string `json:"health_endpoint"`
	Version        string `json:"version"`
	UpdatedAt      string `json:"updated_at"`
	Tools          []Tool `json:"tools"`
}

// Key returns the etcd key of the registration.
func (r Registration) Key() string { return ServicesPrefix + r.Domain }

func endpointValid(raw string) (*url.URL, bool) {
	u, err := url.Parse(raw)
	ok := err == nil && u.Host != "" && (u.Scheme == "http" || u.Scheme == "https") && u.User == nil && u.RawQuery == "" && u.Fragment == ""
	return u, ok
}

// Build validates and assembles a registration exactly as Studio's
// validRegistration would accept it (release-bound form).
func Build(appID, installationID, endpoint, version string, tools []Tool, now time.Time) (Registration, error) {
	appID = strings.TrimSpace(appID)
	if !domainPattern.MatchString(appID) {
		return Registration{}, fmt.Errorf("invalid app id %q", appID)
	}
	u, ok := endpointValid(endpoint)
	if !ok || u.Path != "/mcp" {
		return Registration{}, fmt.Errorf("invalid MCP endpoint %q", endpoint)
	}
	health := *u
	health.Path = "/healthz"
	if !versionPattern.MatchString(version) {
		return Registration{}, fmt.Errorf("invalid version %q", version)
	}
	if len(tools) == 0 {
		return Registration{}, errors.New("no MCP tools to register")
	}
	seen := map[string]bool{}
	for _, t := range tools {
		if !toolPattern.MatchString(t.Name) || t.Description == "" || t.InputSchema == nil || seen[t.Name] {
			return Registration{}, fmt.Errorf("invalid MCP tool %q", t.Name)
		}
		seen[t.Name] = true
	}
	return Registration{
		Domain:         appID,
		AppID:          appID,
		InstallationID: strings.TrimSpace(installationID),
		Endpoint:       u.String(),
		HealthEndpoint: health.String(),
		Version:        version,
		UpdatedAt:      now.UTC().Format(time.RFC3339),
		Tools:          tools,
	}, nil
}

// ---- etcd v3 JSON gateway client ----

var errUnauthorized = errors.New("etcd unauthorized")

// Client talks to the etcd v3 JSON gateway. It never inherits HTTP(S)_PROXY.
type Client struct {
	Endpoints          []string
	Username, Password string
	HTTP               *http.Client

	mu    sync.Mutex
	token string
	next  int
}

// NewClient parses a comma-separated endpoint list.
func NewClient(endpoints, username, password string) (*Client, error) {
	var eps []string
	for _, e := range strings.Split(endpoints, ",") {
		e = strings.TrimRight(strings.TrimSpace(e), "/")
		if e == "" {
			continue
		}
		if !strings.Contains(e, "://") {
			e = "http://" + e
		}
		u, err := url.Parse(e)
		if err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") || u.User != nil || (u.Path != "" && u.Path != "/") {
			return nil, fmt.Errorf("invalid etcd endpoint %q", e)
		}
		eps = append(eps, e)
	}
	if len(eps) == 0 {
		return nil, errors.New("no etcd endpoints")
	}
	return &Client{
		Endpoints: eps, Username: username, Password: password,
		HTTP: &http.Client{Timeout: 10 * time.Second, Transport: &http.Transport{Proxy: nil},
			CheckRedirect: func(*http.Request, []*http.Request) error { return errors.New("etcd redirect refused") }},
	}, nil
}

func (c *Client) call(ctx context.Context, path string, in, out any) error {
	c.mu.Lock()
	needAuth := c.token == "" && c.Username != ""
	c.mu.Unlock()
	if needAuth {
		if err := c.Authenticate(ctx); err != nil {
			return err
		}
	}
	err := c.callOnce(ctx, path, in, out)
	if errors.Is(err, errUnauthorized) && c.Username != "" {
		if err = c.Authenticate(ctx); err != nil {
			return err
		}
		return c.callOnce(ctx, path, in, out)
	}
	return err
}

func (c *Client) callOnce(ctx context.Context, path string, in, out any) error {
	body, err := json.Marshal(in)
	if err != nil {
		return err
	}
	c.mu.Lock()
	token, start := c.token, c.next
	c.mu.Unlock()
	var lastErr error
	for i := 0; i < len(c.Endpoints); i++ {
		idx := (start + i) % len(c.Endpoints)
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.Endpoints[idx]+path, bytes.NewReader(body))
		if err != nil {
			return err
		}
		req.Header.Set("Content-Type", "application/json")
		if token != "" && path != "/v3/auth/authenticate" {
			req.Header.Set("Authorization", token)
		}
		resp, err := c.HTTP.Do(req)
		if err != nil {
			lastErr = fmt.Errorf("etcd unavailable: %w", err)
			continue
		}
		raw, rerr := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		resp.Body.Close()
		c.mu.Lock()
		c.next = idx
		c.mu.Unlock()
		if resp.StatusCode == http.StatusUnauthorized {
			return errUnauthorized
		}
		if rerr != nil {
			return fmt.Errorf("etcd response: %w", rerr)
		}
		// Streaming endpoints (lease/keepalive) answer newline-delimited
		// {"result":...} frames; the first frame is the answer.
		if i := bytes.IndexByte(bytes.TrimSpace(raw), '\n'); i > 0 {
			raw = bytes.TrimSpace(raw)[:i]
		}
		var envelope map[string]json.RawMessage
		if json.Unmarshal(raw, &envelope) != nil {
			return fmt.Errorf("invalid etcd response (HTTP %d)", resp.StatusCode)
		}
		if e, ok := envelope["error"]; ok {
			// Streaming errors are wrapped in {"error":{"grpc_code":16,...}}.
			var inner map[string]json.RawMessage
			if json.Unmarshal(e, &inner) == nil {
				envelope = inner
				if code, ok := inner["grpc_code"]; ok {
					envelope["code"] = code
				}
			}
		}
		if code := strings.Trim(string(envelope["code"]), `"`); code != "" && code != "0" {
			if code == "16" {
				return errUnauthorized
			}
			return fmt.Errorf("etcd %s rejected: code %s %s", path, code, strings.Trim(string(envelope["message"]), `"`))
		}
		if resp.StatusCode != http.StatusOK {
			return fmt.Errorf("etcd %s rejected: HTTP %d", path, resp.StatusCode)
		}
		if out == nil {
			return nil
		}
		return json.Unmarshal(raw, out)
	}
	return lastErr
}

// Authenticate exchanges username/password for a simple token.
func (c *Client) Authenticate(ctx context.Context) error {
	if c.Username == "" || c.Password == "" {
		return errors.New("etcd credentials required")
	}
	var out struct {
		Token string `json:"token"`
	}
	if err := c.callOnce(ctx, "/v3/auth/authenticate", map[string]string{"name": c.Username, "password": c.Password}, &out); err != nil {
		return err
	}
	if out.Token == "" {
		return errors.New("etcd token missing")
	}
	c.mu.Lock()
	c.token = out.Token
	c.mu.Unlock()
	return nil
}

// Grant creates a lease and returns its decimal id.
func (c *Client) Grant(ctx context.Context, ttlSeconds int64) (string, error) {
	var out struct {
		ID  string `json:"ID"`
		TTL string `json:"TTL"`
	}
	if err := c.call(ctx, "/v3/lease/grant", map[string]any{"TTL": ttlSeconds}, &out); err != nil {
		return "", err
	}
	if out.ID == "" || out.ID == "0" {
		return "", errors.New("etcd returned no lease")
	}
	return out.ID, nil
}

// Put writes key=value attached to lease.
func (c *Client) Put(ctx context.Context, key string, value []byte, lease string) error {
	return c.call(ctx, "/v3/kv/put", map[string]string{
		"key":   base64.StdEncoding.EncodeToString([]byte(key)),
		"value": base64.StdEncoding.EncodeToString(value),
		"lease": lease,
	}, nil)
}

// KeepAlive renews a lease once and returns the remaining TTL (0 = expired).
func (c *Client) KeepAlive(ctx context.Context, lease string) (int64, error) {
	var out struct {
		Result struct {
			ID  string `json:"ID"`
			TTL string `json:"TTL"`
		} `json:"result"`
	}
	if err := c.call(ctx, "/v3/lease/keepalive", map[string]string{"ID": lease}, &out); err != nil {
		return 0, err
	}
	ttl, _ := strconv.ParseInt(out.Result.TTL, 10, 64)
	return ttl, nil
}

// Revoke deletes a lease and every key attached to it.
func (c *Client) Revoke(ctx context.Context, lease string) error {
	return c.call(ctx, "/v3/lease/revoke", map[string]string{"ID": lease}, nil)
}

// ---- publisher ----

// Publisher keeps one registration alive under a lease.
type Publisher struct {
	Client *Client
	// Registration returns the current registration (UpdatedAt is refreshed on
	// every (re)publish).
	Registration func(now time.Time) (Registration, error)
	TTL          int64         // lease TTL seconds (default 30)
	Interval     time.Duration // keepalive interval (default TTL/3)
	Retry        time.Duration // backoff after a failure (default 5s)
	Now          func() time.Time
	Logf         func(format string, args ...any)

	mu    sync.Mutex
	lease string
}

func (p *Publisher) logf(format string, args ...any) {
	if p.Logf != nil {
		p.Logf(format, args...)
		return
	}
	log.Printf(format, args...)
}

func (p *Publisher) ttl() int64 {
	if p.TTL > 0 {
		return p.TTL
	}
	return 30
}

func (p *Publisher) now() time.Time {
	if p.Now != nil {
		return p.Now()
	}
	return time.Now()
}

// Lease returns the current lease id ("" when not published).
func (p *Publisher) Lease() string {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.lease
}

// Publish grants a fresh lease and writes the registration under it.
func (p *Publisher) Publish(ctx context.Context) error {
	reg, err := p.Registration(p.now())
	if err != nil {
		return err
	}
	value, err := json.Marshal(reg)
	if err != nil {
		return err
	}
	lease, err := p.Client.Grant(ctx, p.ttl())
	if err != nil {
		return err
	}
	if err := p.Client.Put(ctx, reg.Key(), value, lease); err != nil {
		_ = p.Client.Revoke(ctx, lease)
		return err
	}
	p.mu.Lock()
	p.lease = lease
	p.mu.Unlock()
	return nil
}

// Tick renews the lease, republishing when it was lost.
func (p *Publisher) Tick(ctx context.Context) error {
	lease := p.Lease()
	if lease != "" {
		ttl, err := p.Client.KeepAlive(ctx, lease)
		if err == nil && ttl > 0 {
			return nil
		}
		// A canceled or failed heartbeat does not prove expiry. Keep the
		// lease for shutdown until Publish has installed its replacement.
		if err != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			p.logf("mcp registration keepalive failed, republishing: %v", err)
		} else {
			p.mu.Lock()
			p.lease = ""
			p.mu.Unlock()
			p.logf("mcp registration lease expired, republishing")
		}
	}
	return p.Publish(ctx)
}

// Close revokes the lease so the registration disappears immediately.
func (p *Publisher) Close(ctx context.Context) error {
	lease := p.Lease()
	if lease == "" {
		return nil
	}
	p.mu.Lock()
	p.lease = ""
	p.mu.Unlock()
	return p.Client.Revoke(ctx, lease)
}

// Run publishes and keeps the registration alive until ctx is cancelled, then
// revokes the lease.
func (p *Publisher) Run(ctx context.Context) {
	interval := p.Interval
	if interval <= 0 {
		interval = time.Duration(p.ttl()) * time.Second / 3
	}
	retry := p.Retry
	if retry <= 0 {
		retry = 5 * time.Second
	}
	for ctx.Err() == nil {
		wait := interval
		if err := p.Tick(ctx); err != nil && ctx.Err() == nil {
			p.logf("mcp registration publish failed: %v", err)
			wait = retry
		}
		timer := time.NewTimer(wait)
		select {
		case <-ctx.Done():
		case <-timer.C:
		}
		timer.Stop()
	}
	closeCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := p.Close(closeCtx); err != nil {
		p.logf("mcp registration revoke failed: %v", err)
	}
}
