package lease

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestSupervisorIdentityPositiveIntegers(t *testing.T) {
	for _, tc := range []struct {
		name  string
		value any
		want  uint64
	}{
		{"float", float64(123), 123}, {"int", int(123), 123}, {"int64", int64(123), 123},
		{"uint64", uint64(123), 123}, {"number", json.Number("123"), 123},
		{"max", uint64(math.MaxUint64), math.MaxUint64}, {"number-max", json.Number("18446744073709551615"), math.MaxUint64},
		{"zero", 0, 0}, {"negative", int64(-1), 0}, {"fraction", 1.5, 0},
		{"nan", math.NaN(), 0}, {"inf", math.Inf(1), 0}, {"overflow-float", math.Exp2(64), 0},
		{"overflow-number", json.Number("18446744073709551616"), 0},
		{"bad-number", json.Number("bad"), 0}, {"negative-number", json.Number("-1"), 0},
		{"string", "123", 0}, {"nil", nil, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			proof := map[string]any{"supervisor_pid": tc.value, "supervisor_starttime_ticks": tc.value}
			body := (&HTTPClient{}).transitionBody("handoff", Lease{}, TransitionRequest{ReclaimProof: proof})
			for _, key := range []string{"supervisor_pid", "supervisor_starttime_ticks"} {
				got, exists := body[key]
				if tc.want == 0 && exists || tc.want > 0 && got != tc.want {
					t.Fatalf("%s=%v exists=%v want=%d", key, got, exists, tc.want)
				}
			}
		})
	}
}

func TestReleaseModeKeysAndSupervisorWireFields(t *testing.T) {
	keys := map[string]bool{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var b map[string]any
		if err := json.NewDecoder(r.Body).Decode(&b); err != nil {
			t.Error(err)
			w.WriteHeader(400)
			return
		}
		mode, _ := b["reclaim_mode"].(string)
		key := b["idempotency_key"].(string)
		if keys[key] || key != "rel:L1:3:"+firstNonEmpty(mode, "plain") {
			t.Errorf("conflicting/wrong key: %s", key)
		}
		keys[key] = true
		if mode == "epoch_unload" {
			if b["supervisor_pid"] != float64(123) || b["supervisor_starttime_ticks"] != float64(456) {
				t.Errorf("missing supervisor: %v", b)
			}
			w.WriteHeader(503)
			fmt.Fprint(w, `{"code":"RECLAIM_FAILED_QUARANTINED"}`)
			return
		}
		if b["reclaim_proof"] != nil || b["gpu_epoch"] != nil || b["supervisor_pid"] != nil {
			t.Errorf("stale live proof: %v", b)
		}
		fmt.Fprint(w, `{"lease_id":"L1","state":"released"}`)
	}))
	defer srv.Close()
	c := &HTTPClient{BaseURL: srv.URL}
	l := Lease{LeaseID: "L1", FencingToken: 3}
	_, err := c.Release(context.Background(), l, ReleaseRequest{ReclaimMode: "epoch_unload", ReclaimProof: map[string]any{"supervisor_pid": int64(123), "supervisor_starttime_ticks": json.Number("456")}, GPUEpoch: 3})
	if CodeOf(err) != "RECLAIM_FAILED_QUARANTINED" {
		t.Fatalf("unexpected online error: %v", err)
	}
	for _, mode := range []string{"container_exited", ""} {
		if _, err := c.Release(context.Background(), l, ReleaseRequest{ReclaimMode: mode}); err != nil {
			t.Fatal(err)
		}
	}
}

func TestAcquireCandidateIdempotency(t *testing.T) {
	seen := map[string]string{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			w.WriteHeader(400)
			return
		}
		key, _ := body["idempotency_key"].(string)
		raw, _ := json.Marshal(body)
		if prior, ok := seen[key]; ok && prior != string(raw) {
			w.WriteHeader(409)
			fmt.Fprint(w, `{"code":"IDEMPOTENCY_CONFLICT"}`)
			return
		}
		seen[key] = string(raw)
		want := "acq:task:attempt:stage"
		if candidates, ok := body["candidate_gpu_uuids"].([]any); ok {
			var ids []string
			for _, id := range candidates {
				ids = append(ids, id.(string))
			}
			want += ":" + strings.Join(ids, ",")
		}
		if key != want {
			t.Errorf("key=%q, want %q", key, want)
		}
		fmt.Fprint(w, `{"lease_id":"L1","state":"leased"}`)
	}))
	defer srv.Close()
	c := &HTTPClient{BaseURL: srv.URL}
	for _, candidates := range [][]string{nil, {}, {"GPU-0"}, {"GPU-1"}, {"GPU-1", "GPU-0"}, {"GPU-0", "GPU-1"}, {"GPU-0"}} {
		before := append([]string{}, candidates...)
		_, err := c.Acquire(context.Background(), AcquireRequest{TaskID: "task", AttemptID: "attempt", StageID: "stage", CandidateGPUs: candidates})
		if err != nil {
			t.Fatalf("candidates=%v: %v", candidates, err)
		}
		if !reflect.DeepEqual(before, append([]string{}, candidates...)) {
			t.Fatalf("caller slice mutated: %v -> %v", before, candidates)
		}
	}
	if len(seen) != 4 {
		t.Fatalf("got %d distinct keys, want 4: %v", len(seen), seen)
	}
}

func TestMutationRefreshesVersionOnce(t *testing.T) {
	operations := map[string]func(*HTTPClient, context.Context, Lease) (Lease, error){
		"bind": func(c *HTTPClient, ctx context.Context, l Lease) (Lease, error) {
			return c.BindTarget(ctx, l, "pod", "container", "boot")
		},
		"heartbeat": func(c *HTTPClient, ctx context.Context, l Lease) (Lease, error) { return c.Heartbeat(ctx, l) },
		"handoff": func(c *HTTPClient, ctx context.Context, l Lease) (Lease, error) {
			return c.StageHandoff(ctx, l, TransitionRequest{NewStageID: "p2", ReclaimMode: "sealed", ReclaimProof: map[string]any{"ok": true}, GPUEpoch: 9})
		},
		"downgrade": func(c *HTTPClient, ctx context.Context, l Lease) (Lease, error) {
			return c.Downgrade(ctx, l, TransitionRequest{NewStageID: "p3", DowngradeToMiB: 4096})
		},
		"release": func(c *HTTPClient, ctx context.Context, l Lease) (Lease, error) {
			return c.Release(ctx, l, ReleaseRequest{WorkerSettled: true})
		},
	}
	for name, call := range operations {
		for _, code := range []string{"VERSION_CONFLICT", "APP_STOPPED", "LOCK_DOWNGRADE_DISABLED_BEFORE_CUTOVER", "persistent"} {
			t.Run(name+"/"+code, func(t *testing.T) {
				posts, gets := 0, 0
				var first map[string]any
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.Method == http.MethodGet {
						gets++
						fmt.Fprint(w, `{"lease_id":"L1","version":7,"fencing_token":3,"state":"leased"}`)
						return
					}
					posts++
					var body map[string]any
					json.NewDecoder(r.Body).Decode(&body)
					if posts == 1 {
						first = body
					} else if code == "VERSION_CONFLICT" || code == "persistent" {
						if body["expected_version"] != float64(7) || body["idempotency_key"] == first["idempotency_key"] {
							t.Errorf("retry not refreshed: %v", body)
						}
						delete(body, "expected_version")
						delete(body, "idempotency_key")
						copyFirst := map[string]any{}
						for k, v := range first {
							if k != "expected_version" && k != "idempotency_key" {
								copyFirst[k] = v
							}
						}
						if !reflect.DeepEqual(copyFirst, body) {
							t.Errorf("retry changed payload: %v vs %v", copyFirst, body)
						}
					}
					if posts == 1 || code != "VERSION_CONFLICT" {
						w.WriteHeader(409)
						fmt.Fprintf(w, `{"code":%q}`, code)
						return
					}
					fmt.Fprint(w, `{"lease_id":"L1","version":8,"fencing_token":3,"state":"released"}`)
				}))
				defer srv.Close()
				c := &HTTPClient{BaseURL: srv.URL}
				_, err := call(c, context.Background(), Lease{LeaseID: "L1", Version: 1, FencingToken: 3})
				if code == "VERSION_CONFLICT" {
					if err != nil || posts != 2 || gets != 1 {
						t.Fatalf("retry failed: posts=%d gets=%d err=%v", posts, gets, err)
					}
				} else {
					wantPosts, wantGets := 1, 0
					if code == "persistent" {
						wantPosts, wantGets = 2, 1
					}
					if name == "downgrade" && code == "LOCK_DOWNGRADE_DISABLED_BEFORE_CUTOVER" {
						wantPosts = 2
					}
					if err == nil || posts != wantPosts || gets != wantGets {
						t.Fatalf("unexpected retries: posts=%d gets=%d err=%v", posts, gets, err)
					}
				}
			})
		}
	}
}

func TestReleaseStates(t *testing.T) {
	for _, state := range []string{"released", "expired", "reclaiming", "reconciling", "draining", "leased", "running", "queued", "wrong-id"} {
		t.Run(state, func(t *testing.T) {
			gets := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				next, id := state, "L1"
				if state == "wrong-id" {
					id = "L2"
					next = "released"
				}
				if r.Method == http.MethodGet {
					gets++
					next = "released"
				}
				json.NewEncoder(w).Encode(Lease{LeaseID: id, State: next})
			}))
			defer srv.Close()
			c := &HTTPClient{BaseURL: srv.URL}
			out, err := c.Release(context.Background(), Lease{LeaseID: "L1"}, ReleaseRequest{WorkerSettled: true})
			active := state == "leased" || state == "running" || state == "queued" || state == "wrong-id"
			if active {
				if CodeOf(err) != "LEASE_NOT_RELEASED" {
					t.Fatalf("active/mismatched release accepted: %+v %v", out, err)
				}
			} else if err != nil || (out.State != "released" && out.State != "expired") {
				t.Fatalf("release failed: %+v %v", out, err)
			}
			pending := state == "reclaiming" || state == "reconciling" || state == "draining"
			if pending && gets != 1 {
				t.Fatalf("expected reconciliation poll, got %d", gets)
			}
		})
	}
}

func TestReleasePendingTimeoutAccepted(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"lease_id":"L1","state":"reclaiming"}`)
	}))
	defer srv.Close()
	c := &HTTPClient{BaseURL: srv.URL}
	started := time.Now()
	out, err := c.Release(context.Background(), Lease{LeaseID: "L1"}, ReleaseRequest{})
	if err != nil || out.State != "reclaiming" {
		t.Fatalf("accepted release failed: %+v %v", out, err)
	}
	if time.Since(started) < 20*time.Second || time.Since(started) > 23*time.Second {
		t.Fatalf("unexpected wait: %v", time.Since(started))
	}
}
func TestReleaseCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"lease_id":"L1","state":"reclaiming"}`)
		cancel()
	}))
	defer srv.Close()
	c := &HTTPClient{BaseURL: srv.URL}
	if _, err := c.Release(ctx, Lease{LeaseID: "L1"}, ReleaseRequest{}); err == nil {
		t.Fatal("cancellation ignored")
	}
}
func TestDefaultTTL(t *testing.T) {
	if (&HTTPClient{}).ttl() != 180 || (&HTTPClient{TTL: 42}).ttl() != 42 {
		t.Fatal("TTL default/override incorrect")
	}
}

func TestTransitionIdentityFields(t *testing.T) {
	c := &HTTPClient{}
	r := TransitionRequest{PodUID: "prev", ContainerID: "container", BootID: "boot", NextPodUID: "next", NextContainerID: "next-container", NextBootID: "next-boot"}
	body := c.transitionBody("handoff", Lease{}, r)
	for key, want := range map[string]string{"pod_uid": "prev", "container_id": "container", "boot_id": "boot", "next_pod_uid": "next", "next_container_id": "next-container", "next_boot_id": "next-boot"} {
		if body[key] != want {
			t.Fatalf("%s=%v want %s", key, body[key], want)
		}
	}
	body = c.transitionBody("handoff", Lease{}, TransitionRequest{PodUID: "unknown-pod", ContainerID: "unknown-container", NextBootID: "unknown-boot"})
	for _, key := range []string{"pod_uid", "container_id", "boot_id", "next_pod_uid", "next_container_id", "next_boot_id"} {
		if _, ok := body[key]; ok {
			t.Fatalf("placeholder/empty identity serialized: %s", key)
		}
	}
}

func TestBindTargetGPUFallbackAndIdentity(t *testing.T) {
	for _, tc := range []struct {
		name             string
		actual, reserved []string
		primary          string
		want             []string
	}{
		{"actual", []string{"GPU-b", "", "unknown-card", "GPU-a", "GPU-b"}, []string{"GPU-c"}, "GPU-d", []string{"GPU-a", "GPU-b"}},
		{"reserved", []string{"unknown", ""}, []string{"GPU-b", "GPU-a", "GPU-b", "unknown-x"}, "GPU-d", []string{"GPU-a", "GPU-b"}},
		{"primary", nil, []string{"unknown-x", ""}, "GPU-d", []string{"GPU-d"}},
		{"empty", nil, nil, "unknown-card", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var b struct {
					GPUs []string `json:"actual_gpu_uuids"`
					TTL  int      `json:"ttl_seconds"`
				}
				if err := json.NewDecoder(r.Body).Decode(&b); err != nil {
					t.Error(err)
				}
				if !reflect.DeepEqual(b.GPUs, tc.want) || b.TTL != 91 {
					t.Errorf("body=%+v want=%v", b, tc.want)
				}
				fmt.Fprint(w, `{"lease_id":"L1","version":2}`)
			}))
			defer srv.Close()
			c := &HTTPClient{BaseURL: srv.URL, TTL: 91}
			l := Lease{LeaseID: "L1", GPUUUIDs: tc.reserved, GPUUUID: tc.primary, StageID: "stage", AttemptID: "attempt", HolderTaskID: "task", PodUID: "old"}
			out, err := c.BindTarget(context.Background(), l, "pod", "container", "boot", tc.actual...)
			if err != nil || out.StageID != "stage" || out.AttemptID != "attempt" || out.HolderTaskID != "task" || out.PodUID != "pod" || out.ContainerID != "container" || out.BootID != "boot" || out.Version != 2 {
				t.Fatalf("out=%+v err=%v", out, err)
			}
		})
	}
}

func TestHeartbeatPreservesIdentityAndUniqueKeys(t *testing.T) {
	keys := map[string]bool{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var b map[string]any
		if err := json.NewDecoder(r.Body).Decode(&b); err != nil {
			t.Error(err)
		}
		key, _ := b["idempotency_key"].(string)
		if keys[key] {
			t.Error("heartbeat key reused")
		}
		keys[key] = true
		fmt.Fprint(w, `{"lease_id":"L1","version":9}`)
	}))
	defer srv.Close()
	c := &HTTPClient{BaseURL: srv.URL}
	l := Lease{LeaseID: "L1", StageID: "stage", AttemptID: "attempt", HolderTaskID: "task", PodUID: "pod", ContainerID: "container", BootID: "boot"}
	for i := 0; i < 3; i++ {
		out, err := c.Heartbeat(context.Background(), l)
		want := l
		want.Version = 9
		if err != nil || !reflect.DeepEqual(out, want) {
			t.Fatalf("out=%+v err=%v", out, err)
		}
	}
}
