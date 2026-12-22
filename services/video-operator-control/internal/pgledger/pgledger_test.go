package pgledger

import (
	"context"
	"database/sql"
	"database/sql/driver"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/url"
	"os"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
)

// ---- in-memory fake driver that executes exactly the statements pgledger issues ----

type row struct {
	id, org, project, key, status string
	doc                           []byte
	created                       time.Time
}

type fakeDB struct {
	mu       sync.Mutex
	rows     map[string]*row
	seq      int64
	executed []string
	failNext string // substring; the next matching statement fails
}

func (f *fakeDB) record(q string) error {
	f.executed = append(f.executed, q)
	if f.failNext != "" && strings.Contains(q, f.failNext) {
		f.failNext = ""
		return errors.New("injected failure")
	}
	return nil
}

type fakeDriver struct{ db *fakeDB }

func (d fakeDriver) Open(string) (driver.Conn, error) { return &fakeConn{db: d.db}, nil }

type fakeConn struct{ db *fakeDB }

func (c *fakeConn) Prepare(q string) (driver.Stmt, error) { return &fakeStmt{c: c, q: q}, nil }
func (c *fakeConn) Close() error                          { return nil }
func (c *fakeConn) Begin() (driver.Tx, error)             { return fakeTx{}, nil }

type fakeTx struct{}

func (fakeTx) Commit() error   { return nil }
func (fakeTx) Rollback() error { return nil }

type fakeStmt struct {
	c *fakeConn
	q string
}

func (s *fakeStmt) Close() error  { return nil }
func (s *fakeStmt) NumInput() int { return -1 }

func str(v driver.Value) string {
	switch x := v.(type) {
	case string:
		return x
	case []byte:
		return string(x)
	}
	return fmt.Sprint(v)
}

func (s *fakeStmt) Exec(args []driver.Value) (driver.Result, error) {
	db := s.c.db
	db.mu.Lock()
	defer db.mu.Unlock()
	if err := db.record(s.q); err != nil {
		return nil, err
	}
	q := s.q
	switch {
	case strings.HasPrefix(q, "CREATE "):
		return driver.RowsAffected(0), nil
	case strings.HasPrefix(q, "INSERT INTO "):
		id, org, project, key := str(args[0]), str(args[4]), str(args[5]), str(args[7])
		if _, dup := db.rows[id]; dup {
			return driver.RowsAffected(0), nil
		}
		if key != "" {
			for _, r := range db.rows {
				if r.org == org && r.project == project && r.key == key {
					return driver.RowsAffected(0), nil
				}
			}
		}
		db.rows[id] = &row{id: id, org: org, project: project, key: key, status: str(args[9]), doc: []byte(str(args[10])), created: args[11].(time.Time)}
		return driver.RowsAffected(1), nil
	case strings.HasPrefix(q, "UPDATE "):
		r, ok := db.rows[str(args[0])]
		if !ok {
			return driver.RowsAffected(0), nil
		}
		r.status, r.doc = str(args[1]), []byte(str(args[2]))
		return driver.RowsAffected(1), nil
	}
	return nil, fmt.Errorf("unexpected exec: %s", q)
}

type fakeRows struct {
	cols []string
	vals [][]driver.Value
	i    int
}

func (r *fakeRows) Columns() []string { return r.cols }
func (r *fakeRows) Close() error      { return nil }
func (r *fakeRows) Next(dest []driver.Value) error {
	if r.i >= len(r.vals) {
		return io.EOF
	}
	copy(dest, r.vals[r.i])
	r.i++
	return nil
}

func terminal(status string) bool {
	return status == "succeeded" || status == "failed" || status == "cancelled"
}

func (s *fakeStmt) Query(args []driver.Value) (driver.Rows, error) {
	db := s.c.db
	db.mu.Lock()
	defer db.mu.Unlock()
	if err := db.record(s.q); err != nil {
		return nil, err
	}
	q := s.q
	one := func(col string, v driver.Value) driver.Rows {
		return &fakeRows{cols: []string{col}, vals: [][]driver.Value{{v}}}
	}
	none := func(col string) driver.Rows { return &fakeRows{cols: []string{col}} }
	switch {
	case strings.HasPrefix(q, "SELECT nextval("):
		db.seq++
		return one("nextval", db.seq), nil
	case strings.HasPrefix(q, "SELECT doc FROM ") && strings.Contains(q, "idempotency_key = $3"):
		for _, r := range db.rows {
			if r.org == str(args[0]) && r.project == str(args[1]) && r.key == str(args[2]) {
				return one("doc", r.doc), nil
			}
		}
		return none("doc"), nil
	case strings.HasPrefix(q, "SELECT doc FROM ") && strings.Contains(q, "FOR UPDATE"):
		if r, ok := db.rows[str(args[0])]; ok {
			return one("doc", r.doc), nil
		}
		return none("doc"), nil
	case strings.HasPrefix(q, "SELECT doc FROM ") && strings.Contains(q, "WHERE task_id = $1 AND ($2 = '' OR organization_id = $2)"):
		if r, ok := db.rows[str(args[0])]; ok && (str(args[1]) == "" || r.org == str(args[1])) {
			return one("doc", r.doc), nil
		}
		return none("doc"), nil
	case strings.HasPrefix(q, "SELECT doc FROM ") && strings.Contains(q, "ORDER BY created_at DESC, task_id DESC"):
		var list []*row
		for _, r := range db.rows {
			if r.org == str(args[0]) && (str(args[1]) == "" || r.project == str(args[1])) {
				list = append(list, r)
			}
		}
		sort.Slice(list, func(i, j int) bool {
			if !list[i].created.Equal(list[j].created) {
				return list[i].created.After(list[j].created)
			}
			return list[i].id > list[j].id
		})
		out := &fakeRows{cols: []string{"doc"}}
		for _, r := range list {
			out.vals = append(out.vals, []driver.Value{r.doc})
		}
		return out, nil
	case strings.HasPrefix(q, "SELECT count(*) FROM "):
		n := int64(0)
		for _, r := range db.rows {
			if !terminal(r.status) {
				n++
			}
		}
		return one("count", n), nil
	case strings.HasPrefix(q, "SELECT task_id FROM ") && strings.Contains(q, "status NOT IN"):
		out := &fakeRows{cols: []string{"task_id"}}
		var ids []string
		for _, r := range db.rows {
			if !terminal(r.status) {
				ids = append(ids, r.id)
			}
		}
		sort.Strings(ids)
		for _, id := range ids {
			out.vals = append(out.vals, []driver.Value{id})
		}
		return out, nil
	}
	return nil, fmt.Errorf("unexpected query: %s", q)
}

var (
	driverSeq int
	driverMu  sync.Mutex
)

func newFake(t *testing.T) (*Ledger, *fakeDB) {
	t.Helper()
	fdb := &fakeDB{rows: map[string]*row{}}
	driverMu.Lock()
	driverSeq++
	name := fmt.Sprintf("pgledger-fake-%d", driverSeq)
	driverMu.Unlock()
	sql.Register(name, fakeDriver{db: fdb})
	db, err := sql.Open(name, "")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = db.Close() })
	l, err := New(db, "app_video_lipsync", "vls")
	if err != nil {
		t.Fatal(err)
	}
	clock := time.Date(2026, 12, 9, 8, 0, 0, 0, time.UTC)
	l.now = func() time.Time { clock = clock.Add(time.Second); return clock }
	if err := l.Migrate(context.Background()); err != nil {
		t.Fatal(err)
	}
	return l, fdb
}

func task(org, project, key string, params map[string]any) operator.Task {
	return operator.Task{AppID: "video-lipsync", Tool: "videolipsync.sync", Source: "mcp", UserID: "u1", OrganizationID: org,
		ProjectID: project, IdempotencyKey: key, Params: params, ParamsDigest: operator.Digest("videolipsync.sync", params)}
}

// ---- tests ----

func TestConfigFromEnv(t *testing.T) {
	env := func(m map[string]string) func(string) string { return func(k string) string { return m[k] } }
	if _, err := ConfigFromEnv("video-lipsync", env(nil)); !errors.Is(err, ErrNotConfigured) {
		t.Fatalf("empty env must fall back to memory, got %v", err)
	}
	if _, err := ConfigFromEnv("video-lipsync", env(map[string]string{"PGHOST": "h", "PGUSER": "u", "PGDATABASE": "d"})); !errors.Is(err, ErrNotConfigured) {
		t.Fatalf("missing password must not connect, got %v", err)
	}
	cfg, err := ConfigFromEnv("video-minimax-h3-character-swap", env(map[string]string{
		"PGHOST": "station-db.verdantflare-station.svc.cluster.local", "PGUSER": "app_video_minimax_h3_character_swap",
		"PGPASSWORD": "p@ss:/word", "PGDATABASE": "station", "PGSSLMODE": "disable"}))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Schema != "app_video_minimax_h3_character_swap" {
		t.Fatalf("schema = %q", cfg.Schema)
	}
	u, err := url.Parse(cfg.DSN)
	if err != nil {
		t.Fatal(err)
	}
	if pw, _ := u.User.Password(); pw != "p@ss:/word" || u.Host != "station-db.verdantflare-station.svc.cluster.local:5432" || u.Path != "/station" || u.Query().Get("sslmode") != "disable" {
		t.Fatalf("dsn = %s", cfg.DSN)
	}
	cfg, err = ConfigFromEnv("video-lipsync", env(map[string]string{"DATABASE_URL": "postgres://x", "PGSCHEMA": "app_video_lipsync"}))
	if err != nil || cfg.DSN != "postgres://x" || cfg.Schema != "app_video_lipsync" {
		t.Fatalf("DATABASE_URL form: %+v %v", cfg, err)
	}
	if _, err := ConfigFromEnv("video-lipsync", env(map[string]string{"DATABASE_URL": "postgres://x", "PGSCHEMA": `bad"; DROP`})); err == nil {
		t.Fatal("unsafe schema accepted")
	}
}

func TestMigrationIsIdempotentAndSchemaQualified(t *testing.T) {
	l, fdb := newFake(t)
	if err := l.Migrate(context.Background()); err != nil {
		t.Fatal(err)
	}
	stmts := l.MigrationStatements()
	if len(fdb.executed) != 2*len(stmts) {
		t.Fatalf("executed %d statements", len(fdb.executed))
	}
	for _, s := range stmts {
		if !strings.Contains(s, "IF NOT EXISTS") || !strings.Contains(s, `"app_video_lipsync".`) {
			t.Fatalf("non-idempotent or unqualified DDL: %s", s)
		}
	}
	if !strings.Contains(stmts[0], "CREATE TABLE IF NOT EXISTS \"app_video_lipsync\".tasks") || !strings.Contains(stmts[0], "doc JSONB NOT NULL") {
		t.Fatalf("tasks table DDL: %s", stmts[0])
	}
	if !strings.Contains(stmts[1], "UNIQUE INDEX") || !strings.Contains(stmts[1], "(organization_id, project_id, idempotency_key)") {
		t.Fatalf("idempotency index DDL: %s", stmts[1])
	}
}

func TestCreateReplayConflictUpdateGetList(t *testing.T) {
	l, _ := newFake(t)
	p := map[string]any{"video_artifact_id": "a1", "audio_artifact_id": "b1", "project_id": "p1"}
	first, replayed, err := l.CreateOrReplay(task("org1", "p1", "req-1", p))
	if err != nil || replayed {
		t.Fatalf("create: %v %v", replayed, err)
	}
	if !strings.HasPrefix(first.TaskID, "vls-20261209080001-") || first.Status != "queued" || first.CreatedAt == "" {
		t.Fatalf("task = %+v", first)
	}
	again, replayed, err := l.CreateOrReplay(task("org1", "p1", "req-1", p))
	if err != nil || !replayed || again.TaskID != first.TaskID {
		t.Fatalf("replay: %+v %v %v", again, replayed, err)
	}
	p2 := map[string]any{"video_artifact_id": "a2", "project_id": "p1"}
	if _, _, err := l.CreateOrReplay(task("org1", "p1", "req-1", p2)); !errors.Is(err, operator.ErrIdempotencyConflict) {
		t.Fatalf("conflict: %v", err)
	}
	second, _, err := l.CreateOrReplay(task("org1", "p2", "", p2))
	if err != nil || second.TaskID == first.TaskID {
		t.Fatalf("second: %+v %v", second, err)
	}
	if _, _, err := l.CreateOrReplay(task("org2", "p9", "", p2)); err != nil {
		t.Fatal(err)
	}

	updated, err := l.Update(first.TaskID, func(t *operator.Task) {
		t.Status, t.LeaseID, t.OutputArtifact = "succeeded", "lease-1", "out-1"
		t.Trace = append(t.Trace, "done")
	})
	if err != nil || updated.Status != "succeeded" || updated.UpdatedAt == first.UpdatedAt {
		t.Fatalf("update: %+v %v", updated, err)
	}
	got, err := l.Get("org1", first.TaskID)
	if err != nil || got.OutputArtifact != "out-1" || len(got.Trace) != 1 || got.Params["video_artifact_id"] != "a1" {
		t.Fatalf("get: %+v %v", got, err)
	}
	if _, err := l.Get("org2", first.TaskID); !errors.Is(err, operator.ErrNotFound) {
		t.Fatalf("cross-org get must be NOT_FOUND, got %v", err)
	}
	if _, err := l.Get("", first.TaskID); err != nil {
		t.Fatalf("internal get: %v", err)
	}
	if _, err := l.Update("missing", func(*operator.Task) {}); !errors.Is(err, operator.ErrNotFound) {
		t.Fatalf("update missing: %v", err)
	}

	list := l.List("org1", "")
	if len(list) != 2 || list[0].TaskID != second.TaskID || list[1].TaskID != first.TaskID {
		t.Fatalf("list newest-first: %+v", list)
	}
	if only := l.List("org1", "p1"); len(only) != 1 || only[0].TaskID != first.TaskID {
		t.Fatalf("project filter: %+v", only)
	}
	if n := l.InFlight(); n != 2 {
		t.Fatalf("inflight = %d", n)
	}
}

func TestRecoverOrphansFailsUnfinishedTasks(t *testing.T) {
	l, _ := newFake(t)
	done, _, _ := l.CreateOrReplay(task("o", "p", "", map[string]any{"n": 1}))
	_, _ = l.Update(done.TaskID, func(t *operator.Task) { t.Status = "succeeded" })
	running, _, _ := l.CreateOrReplay(task("o", "p", "", map[string]any{"n": 2}))
	_, _ = l.Update(running.TaskID, func(t *operator.Task) { t.Status = "running"; t.LeaseID = "l" })
	ids, err := l.RecoverOrphans(context.Background())
	if err != nil || len(ids) != 1 || ids[0] != running.TaskID {
		t.Fatalf("recover: %v %v", ids, err)
	}
	got, _ := l.Get("", running.TaskID)
	if got.Status != "failed" || got.ErrorCode != "CONTROL_RESTARTED" {
		t.Fatalf("recovered task = %+v", got)
	}
	if n := l.InFlight(); n != 0 {
		t.Fatalf("inflight after recovery = %d", n)
	}
}

func TestListDegradesToEmptyOnError(t *testing.T) {
	l, fdb := newFake(t)
	fdb.failNext = "ORDER BY created_at DESC"
	if got := l.List("o", ""); got == nil || len(got) != 0 {
		t.Fatalf("list on error = %#v", got)
	}
}

func TestDocumentRoundTripKeepsJSONContract(t *testing.T) {
	l, fdb := newFake(t)
	created, _, _ := l.CreateOrReplay(task("o", "p", "k", map[string]any{"route": "fasth3"}))
	var doc map[string]any
	if err := json.Unmarshal(fdb.rows[created.TaskID].doc, &doc); err != nil {
		t.Fatal(err)
	}
	for _, k := range []string{"taskId", "appId", "tool", "organizationId", "projectId", "paramsDigest", "status", "createdAt"} {
		if _, ok := doc[k]; !ok {
			t.Fatalf("stored doc lacks %s: %v", k, doc)
		}
	}
}

// Optional live check against a real PostgreSQL (never started locally):
// VIDEO_OPERATOR_TEST_DATABASE_URL=postgres://... go test ./internal/pgledger -run Live
func TestLivePostgres(t *testing.T) {
	dsn := os.Getenv("VIDEO_OPERATOR_TEST_DATABASE_URL")
	if dsn == "" {
		t.Skip("VIDEO_OPERATOR_TEST_DATABASE_URL not set")
	}
	l, err := Open(context.Background(), Config{DSN: dsn, Schema: "app_video_operator_test"}, "tst")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	key := fmt.Sprintf("live-%d", time.Now().UnixNano())
	a, _, err := l.CreateOrReplay(task("o", "p", key, map[string]any{"x": 1}))
	if err != nil {
		t.Fatal(err)
	}
	b, replayed, err := l.CreateOrReplay(task("o", "p", key, map[string]any{"x": 1}))
	if err != nil || !replayed || a.TaskID != b.TaskID {
		t.Fatalf("live replay: %v %v", replayed, err)
	}
	for _, q := range []struct{ org, project, key string }{
		{"other", "p", key}, {"o", "other", key}, {"o", "p", key + "-other"},
	} {
		if _, err := l.FindSubmission(q.org, q.project, q.key); !errors.Is(err, operator.ErrNotFound) {
			t.Fatalf("wrong submission scope: %v", err)
		}
	}
	for i := 0; i < 2; i++ {
		found, err := l.FindSubmission("o", "p", key)
		if err != nil || found.TaskID != a.TaskID || found.Status != a.Status || found.UserID != a.UserID {
			t.Fatalf("read-only lookup: %+v %v", found, err)
		}
	}
}
