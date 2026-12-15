// Package testfakes provides in-memory :5056, Runtime operator-engine and
// engine doubles that record every call in one ordered journal.
package testfakes

import (
	"context"
	"fmt"
	"net/http"
	"sync"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/lease"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/runtimeengine"
)

// Journal is a shared ordered call log.
type Journal struct {
	mu    sync.Mutex
	Calls []string
}

func (j *Journal) Add(s string) {
	j.mu.Lock()
	defer j.mu.Unlock()
	j.Calls = append(j.Calls, s)
}

func (j *Journal) Snapshot() []string {
	j.mu.Lock()
	defer j.mu.Unlock()
	return append([]string(nil), j.Calls...)
}

// Leases is a fake :5056 that grants on the card chosen by GPUFor(stage).
type Leases struct {
	J        *Journal
	Holder   string
	GPUFor   func(stage string, candidates []string) string
	Budget   int64
	SkipDown bool
	n        int
	Held     map[string]lease.Lease
}

func (f *Leases) HolderAppID() string { return f.Holder }

func (f *Leases) Acquire(_ context.Context, r lease.AcquireRequest) (lease.Lease, error) {
	f.n++
	gpu := "GPU-0"
	if f.GPUFor != nil {
		gpu = f.GPUFor(r.StageID, r.CandidateGPUs)
	}
	l := lease.Lease{LeaseID: fmt.Sprintf("L%d", f.n), FencingToken: int64(f.n), Version: 1, State: "leased", StageID: r.StageID,
		GPUUUID: gpu, PeakBudgetMiB: f.Budget, HolderTaskID: r.TaskID}
	if f.Held == nil {
		f.Held = map[string]lease.Lease{}
	}
	f.Held[l.LeaseID] = l
	f.J.Add(fmt.Sprintf("lease.acquire:%s:%s:%s:%s", f.Holder, r.StageID, l.LeaseID, gpu))
	return l, nil
}

func (f *Leases) Get(_ context.Context, id string) (lease.Lease, error) { return f.Held[id], nil }

func (f *Leases) Heartbeat(_ context.Context, l lease.Lease) (lease.Lease, error) { return l, nil }

func (f *Leases) StageHandoff(_ context.Context, l lease.Lease, r lease.TransitionRequest) (lease.Lease, error) {
	f.J.Add(fmt.Sprintf("lease.handoff:%s:%s", l.LeaseID, r.NewStageID))
	l.StageID = r.NewStageID
	l.Version++
	return l, nil
}

func (f *Leases) Downgrade(ctx context.Context, l lease.Lease, r lease.TransitionRequest) (lease.Lease, error) {
	if f.SkipDown {
		out, err := f.StageHandoff(ctx, l, r)
		out.DowngradeSkipped = true
		return out, err
	}
	f.J.Add(fmt.Sprintf("lease.downgrade:%s:%s:%d", l.LeaseID, r.NewStageID, r.DowngradeToMiB))
	l.StageID = r.NewStageID
	l.PeakBudgetMiB = r.DowngradeToMiB
	l.Version++
	return l, nil
}

func (f *Leases) Release(_ context.Context, l lease.Lease, r lease.ReleaseRequest) (lease.Lease, error) {
	f.J.Add(fmt.Sprintf("lease.release:%s:settled=%v", l.LeaseID, r.WorkerSettled))
	delete(f.Held, l.LeaseID)
	l.State = "released"
	return l, nil
}

// Runtime is a fake operator-engine API scoped to Scope.
type Runtime struct {
	J        *Journal
	Scope    map[string]bool
	Replicas map[string]int
	Desired  string
	mu       sync.Mutex
}

func (f *Runtime) check(w string) error {
	if !f.Scope[w] {
		return &runtimeengine.Error{Status: 403, Code: "OUT_OF_SCOPE"}
	}
	return nil
}

func (f *Runtime) Forward(_ context.Context, method, sub string, _ []byte) (int, []byte, error) {
	f.J.Add("runtime.forward:" + method + ":" + sub)
	return http.StatusOK, []byte(`{"items":[]}`), nil
}

func (f *Runtime) Status(_ context.Context, w string) (runtimeengine.WorkloadStatus, error) {
	if err := f.check(w); err != nil {
		return runtimeengine.WorkloadStatus{}, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	r := f.Replicas[w]
	return runtimeengine.WorkloadStatus{Name: w, Replicas: r, ReadyReplicas: r, DesiredState: f.Desired}, nil
}

func (f *Runtime) Warm(_ context.Context, w string, l lease.Lease, holder, _ string) error {
	if err := f.check(w); err != nil {
		return err
	}
	if !l.Granted() {
		return &runtimeengine.Error{Status: 409, Code: "LEASE_REQUIRED"}
	}
	if f.Desired == "stopped" {
		return &runtimeengine.Error{Status: 409, Code: "APP_STOPPED"}
	}
	f.mu.Lock()
	f.Replicas[w] = 1
	f.mu.Unlock()
	f.J.Add(fmt.Sprintf("runtime.warm:%s:%s:%s", w, l.LeaseID, holder))
	return nil
}

func (f *Runtime) Reclaim(_ context.Context, w string) (bool, error) {
	if err := f.check(w); err != nil {
		return false, err
	}
	f.mu.Lock()
	f.Replicas[w] = 0
	f.mu.Unlock()
	f.J.Add("runtime.reclaim:" + w)
	return true, nil
}

// Engines is a fake set of inference engines; GPUs maps workload -> visible card.
type Engines struct {
	J    *Journal
	GPUs map[string]string
	Fail map[string]bool
	mu   sync.Mutex
	seen map[string]map[string]any
}

func (f *Engines) Health(_ context.Context, w engine.Workload) (engine.Identity, error) {
	gpu := f.GPUs[w.Name]
	if gpu == "" {
		gpu = "GPU-0"
	}
	return engine.Identity{Ready: true, PodUID: "pod-" + w.Name, ContainerID: "c", BootID: "b", VisibleGPUUUIDs: []string{gpu}}, nil
}

func (f *Engines) Submit(_ context.Context, w engine.Workload, id string, p map[string]any, grant map[string]string) error {
	f.mu.Lock()
	if f.seen == nil {
		f.seen = map[string]map[string]any{}
	}
	f.seen[id] = p
	f.mu.Unlock()
	f.J.Add(fmt.Sprintf("engine.submit:%s:src=%v:lease=%s", w.Name, p["source_artifact_id"], grant["X-VF-GPU-Lease-ID"]))
	return nil
}

func (f *Engines) Payload(id string) map[string]any {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.seen[id]
}

func (f *Engines) Poll(_ context.Context, w engine.Workload, id, projectID string) (engine.StageResult, error) {
	if f.Fail[w.Name] {
		return engine.StageResult{Status: "failed", WorkerSettled: true, ErrorCode: "runtime_rejected"}, nil
	}
	return engine.StageResult{Status: "succeeded", ArtifactID: "art-" + w.StageID, WorkerSettled: true}, nil
}

func (f *Engines) ReclaimProof(_ context.Context, w engine.Workload, l lease.Lease) (map[string]any, int64, error) {
	return map[string]any{"sealed_pod_uid": "pod-" + w.Name, "lease_id": l.LeaseID}, 3, nil
}
