package operator

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"sort"
	"sync"
	"time"
)

// Task is one card in the unified ledger shared by UI trial runs and MCP calls.
type Task struct {
	ArchiveOnResult bool              `json:"archiveOnResult,omitempty"`
	FixedInputs     map[string]string `json:"fixedInputs,omitempty"`

	ArchivePending    bool           `json:"archivePending,omitempty"`
	FixedComparisonID string         `json:"fixedComparisonId,omitempty"`
	FixedMediaID      string         `json:"fixedMediaId,omitempty"`
	ParentTaskID      string         `json:"parentTaskId,omitempty"`
	Relation          string         `json:"relation,omitempty"`
	Version           uint64         `json:"version,omitempty"`
	CancelRequested   bool           `json:"cancel_requested,omitempty"`
	TaskID            string         `json:"taskId"`
	AppID             string         `json:"appId"`
	Tool              string         `json:"tool"`
	Source            string         `json:"source"` // ui | mcp
	UserID            string         `json:"userId"`
	OrganizationID    string         `json:"organizationId"`
	ProjectID         string         `json:"projectId"`
	IdempotencyKey    string         `json:"idempotencyKey,omitempty"`
	ParamsDigest      string         `json:"paramsDigest"`
	Params            map[string]any `json:"params"`
	Hidden            bool           `json:"hidden,omitempty"`
	Status            string         `json:"status"` // queued | warming | running | succeeded | failed | cancelled
	Stage             string         `json:"stage,omitempty"`
	WaitReason        string         `json:"wait_reason,omitempty"`
	WaitDetail        string         `json:"wait_detail,omitempty"`
	BlockingTaskID    string         `json:"blocking_task_id,omitempty"`
	Route             string         `json:"route,omitempty"`
	InputArtifact     string         `json:"inputArtifactId,omitempty"`
	OutputArtifact    string         `json:"outputArtifactId,omitempty"`
	StageOutputs      map[string]any `json:"stageOutputs,omitempty"`
	LeaseID           string         `json:"leaseId,omitempty"`
	Trace             []string       `json:"trace,omitempty"`
	FailedStage       string         `json:"failed_stage,omitempty"`
	ErrorCode         string         `json:"errorCode,omitempty"`
	ErrorMessage      string         `json:"errorMessage,omitempty"`
	ErrorRetryable    *bool          `json:"error_retryable,omitempty"`
	CreatedAt         string         `json:"createdAt"`
	UpdatedAt         string         `json:"updatedAt"`
}

// RequestCancellation runs inside a ledger update, serialized with runner claims and completion.
func (t *Task) RequestCancellation() {
	if t.Terminal() || t.CancelRequested {
		return
	}
	t.CancelRequested = true
	t.Version++
	if t.Status == "queued" && (t.Stage == "" || t.Stage == "waiting_slot") && t.LeaseID == "" {
		t.Status = "cancelled"
		t.Stage = "cancelled"
		t.WaitReason = ""
		t.WaitDetail = ""
		t.BlockingTaskID = ""
		t.Trace = append(t.Trace, "cancelled:before-lease")
	}
}

// Cancellable reports whether a caller may cancel this task in its current state.
func (t Task) Cancellable() bool {
	if t.Terminal() {
		return false
	}
	return t.Status == "queued" || t.Status == "warming" || t.Tool == "h3motion.transfer"
}

// Terminal reports whether the task finished.
func (t Task) Terminal() bool {
	switch t.Status {
	case "succeeded", "failed", "cancelled":
		return true
	}
	return false
}

var (
	ErrIdempotencyConflict = errors.New("IDEMPOTENCY_CONFLICT")
	ErrNotFound            = errors.New("NOT_FOUND")
	ErrNotCancellable      = errors.New("NOT_CANCELLABLE")
)

// Digest canonicalizes params (encoding/json sorts map keys).
func Digest(tool string, params map[string]any) string {
	raw, _ := json.Marshal(map[string]any{"tool": tool, "params": params})
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

// Independent H3 operations consume one immutable video source.
func (t Task) ProcessesVideo() bool {
	switch t.Tool {
	case "videoh3.regenerate2k", "videoh3.interpolate", "videoh3.depth":
		return true
	}
	return false
}

// MatchesSubmission keeps retries bound to the recipe selected on first submission.
func (cur Task) MatchesSubmission(t Task) bool {
	if (cur.Tool == "videoh3.generate" || t.Tool == "videoh3.generate" || cur.ProcessesVideo() || t.ProcessesVideo() || cur.Tool == "h3charswap.swap" || t.Tool == "h3charswap.swap" ||
		cur.Tool == "h3motion.transfer" || t.Tool == "h3motion.transfer" ||
		cur.Tool == "videolipsync.sync" || t.Tool == "videolipsync.sync") && (len(cur.FixedInputs) > 0 || len(t.FixedInputs) > 0) &&
		(cur.UserID != t.UserID || !maps.Equal(cur.FixedInputs, t.FixedInputs)) {
		return false
	}
	if cur.ParentTaskID != t.ParentTaskID {
		return false
	}
	if cur.ParamsDigest == t.ParamsDigest {
		return true
	}
	if cur.Tool != "h3motion.transfer" || cur.Tool != t.Tool || cur.Params["resolved_recipe"] != "hmt-14s-v1" || t.Params["resolved_recipe"] != "hmt-14s-v2" {
		return false
	}
	params := maps.Clone(t.Params)
	params["resolved_recipe"] = cur.Params["resolved_recipe"]
	return cur.ParamsDigest == Digest(t.Tool, params)
}

// TaskLedger is the unified task ledger shared by UI trial runs, MCP calls and
// the cluster runner. Ledger is the in-process implementation used by unit
// tests and installations without a database; internal/pgledger persists the
// same contract in the operator's Core-issued PostgreSQL schema (app_<app_id>).
type TaskLedger interface {
	CreateOrReplay(t Task) (Task, bool, error)
	FindSubmission(orgID, projectID, key string) (Task, error)
	Update(id string, fn func(*Task)) (Task, error)
	Get(orgID, id string) (Task, error)
	List(orgID, projectID string) []Task
	FailQueued(code, message string) int
	InFlight() int
}

// Ledger is the in-process task ledger.
type Ledger struct {
	mu     sync.Mutex
	prefix string
	seq    int
	tasks  map[string]*Task
	order  []string
}

var _ TaskLedger = (*Ledger)(nil)

// NewTaskID formats the stable, prefix-scoped task identifier shared by all
// ledger implementations.
func NewTaskID(prefix string, now time.Time, seq int64) string {
	return fmt.Sprintf("%s-%s-%04d", prefix, now.UTC().Format("20060102150405"), seq)
}

func NewLedger(prefix string) *Ledger {
	return &Ledger{prefix: prefix, tasks: map[string]*Task{}}
}

// CreateOrReplay applies idempotency: same key + same params returns the same
// task, same key + different params is a conflict.
func (l *Ledger) CreateOrReplay(t Task) (Task, bool, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if t.IdempotencyKey != "" {
		for _, id := range l.order {
			cur := l.tasks[id]
			if cur.OrganizationID == t.OrganizationID && cur.ProjectID == t.ProjectID && cur.IdempotencyKey == t.IdempotencyKey {
				if !cur.MatchesSubmission(t) {
					return Task{}, false, ErrIdempotencyConflict
				}
				return clone(cur), true, nil
			}
		}
	}
	l.seq++
	now := time.Now().UTC().Format(time.RFC3339Nano)
	t.TaskID = NewTaskID(l.prefix, time.Now(), int64(l.seq))
	t.Status = "queued"
	t.CreatedAt, t.UpdatedAt = now, now
	c := t
	c.FixedInputs = maps.Clone(t.FixedInputs)
	l.tasks[t.TaskID] = &c
	l.order = append(l.order, t.TaskID)
	return clone(&c), false, nil
}

// Update mutates a task under the ledger lock.
func (l *Ledger) Update(id string, fn func(*Task)) (Task, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	t, ok := l.tasks[id]
	if !ok {
		return Task{}, ErrNotFound
	}
	fn(t)
	t.UpdatedAt = time.Now().UTC().Format(time.RFC3339Nano)
	return clone(t), nil
}

// FindSubmission uses the same unique identity as CreateOrReplay without
// starting a job or truncating the search to a page of visible history.
func (l *Ledger) FindSubmission(orgID, projectID, key string) (Task, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	for _, t := range l.tasks {
		if t.OrganizationID == orgID && t.ProjectID == projectID && t.IdempotencyKey == key {
			return clone(t), nil
		}
	}
	return Task{}, ErrNotFound
}

// Get returns a task visible to the organization.
func (l *Ledger) Get(orgID, id string) (Task, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	t, ok := l.tasks[id]
	if !ok || (orgID != "" && t.OrganizationID != orgID) {
		return Task{}, ErrNotFound
	}
	return clone(t), nil
}

// List returns the organization's tasks, newest first.
func (l *Ledger) List(orgID, projectID string) []Task {
	l.mu.Lock()
	defer l.mu.Unlock()
	out := make([]Task, 0)
	for _, id := range l.order {
		t := l.tasks[id]
		if t.OrganizationID != orgID || (projectID != "" && t.ProjectID != projectID) {
			continue
		}
		if !t.Hidden {
			out = append(out, clone(t))
		}
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].CreatedAt > out[j].CreatedAt })
	return out
}

func (l *Ledger) PendingArchives(ctx context.Context) ([]Task, error) {
	return l.pendingArchives(ctx, "tela")
}
func (l *Ledger) PendingH3Archives(ctx context.Context) ([]Task, error) {
	return l.pendingArchives(ctx, "video-engine-cluster")
}
func (l *Ledger) PendingLipSyncArchives(ctx context.Context) ([]Task, error) {
	return l.pendingArchives(ctx, "video-lipsync")
}
func (l *Ledger) PendingMotionArchives(ctx context.Context) ([]Task, error) {
	return l.pendingArchives(ctx, "video-minimax-h3-motion-transfer")
}
func (l *Ledger) PendingSwapArchives(ctx context.Context) ([]Task, error) {
	return l.pendingArchives(ctx, "video-minimax-h3-character-swap")
}
func (l *Ledger) pendingArchives(ctx context.Context, app string) ([]Task, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	var out []Task
	for _, t := range l.tasks {
		if t.AppID == app && t.ArchivePending && !t.Hidden && t.Status == "succeeded" {
			out = append(out, clone(t))
		}
	}
	return out, ctx.Err()
}

// FailQueued immediately marks all unleased queued tasks as failed (D2 stop drain)
// while leaving in-flight leased tasks running to completion.
func (l *Ledger) FailQueued(code, message string) int {
	l.mu.Lock()
	defer l.mu.Unlock()
	now := time.Now().UTC().Format(time.RFC3339Nano)
	n := 0
	for _, id := range l.order {
		t := l.tasks[id]
		if t.Status != "queued" || t.LeaseID != "" {
			continue
		}
		t.Status = "failed"
		t.ErrorCode = code
		t.ErrorMessage = message
		t.Trace = append(t.Trace, "failed:"+code)
		t.UpdatedAt = now
		n++
	}
	return n
}

// InFlight counts unfinished tasks.
func (l *Ledger) InFlight() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	n := 0
	for _, t := range l.tasks {
		if !t.Terminal() {
			n++
		}
	}
	return n
}

func clone(t *Task) Task {
	c := *t
	c.FixedInputs = maps.Clone(t.FixedInputs)
	c.Trace = append([]string(nil), t.Trace...)
	return c
}
