// Package pgledger persists the operator task ledger in the PostgreSQL schema
// that Station Core provisions for every operator app (schema and role
// "app_<app_id with - replaced by _>", Secret "<appId>-db-secret" carrying
// PGHOST/PGPORT/PGDATABASE/PGUSER/PGPASSWORD/PGSCHEMA).
//
// It implements operator.TaskLedger with the same idempotency semantics as the
// in-process ledger: same (organization, project, key) + same params digest
// replays the task, different digest is IDEMPOTENCY_CONFLICT.
package pgledger

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net"
	"net/url"
	"regexp"
	"strings"
	"time"

	// Registers the "pgx" database/sql driver.
	_ "github.com/jackc/pgx/v5/stdlib"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
)

// DriverName is the database/sql driver used in production.
const DriverName = "pgx"

// listLimit bounds one dashboard listing.
const listLimit = 500

var schemaPattern = regexp.MustCompile(`^[a-z_][a-z0-9_]{0,62}$`)

// ErrNotConfigured reports that no database environment is present; callers
// fall back to the in-process ledger.
var ErrNotConfigured = errors.New("operator database not configured")

// Config is the resolved connection target.
type Config struct {
	DSN    string
	Schema string
}

// SchemaForApp derives the Core-provisioned schema name for an app id.
func SchemaForApp(appID string) string {
	return "app_" + strings.ReplaceAll(strings.TrimSpace(appID), "-", "_")
}

// ConfigFromEnv resolves DATABASE_URL, or PGHOST+PGUSER+PGPASSWORD+PGDATABASE
// (optional PGPORT, PGSSLMODE, PGSCHEMA). It returns ErrNotConfigured when
// neither form is complete.
func ConfigFromEnv(appID string, getenv func(string) string) (Config, error) {
	get := func(k string) string { return strings.TrimSpace(getenv(k)) }
	schema := get("PGSCHEMA")
	if schema == "" {
		schema = SchemaForApp(appID)
	}
	if !schemaPattern.MatchString(schema) {
		return Config{}, fmt.Errorf("invalid operator schema %q", schema)
	}
	if dsn := get("DATABASE_URL"); dsn != "" {
		return Config{DSN: dsn, Schema: schema}, nil
	}
	host, user, password, database := get("PGHOST"), get("PGUSER"), getenv("PGPASSWORD"), get("PGDATABASE")
	if host == "" || user == "" || password == "" || database == "" {
		return Config{}, ErrNotConfigured
	}
	port := get("PGPORT")
	if port == "" {
		port = "5432"
	}
	u := url.URL{Scheme: "postgres", User: url.UserPassword(user, password), Host: net.JoinHostPort(host, port), Path: "/" + database}
	q := url.Values{}
	if mode := get("PGSSLMODE"); mode != "" {
		q.Set("sslmode", mode)
	}
	q.Set("application_name", "operator-control-"+strings.TrimSpace(appID))
	u.RawQuery = q.Encode()
	return Config{DSN: u.String(), Schema: schema}, nil
}

// Ledger is the PostgreSQL-backed operator.TaskLedger.
type Ledger struct {
	db     *sql.DB
	schema string
	prefix string
	now    func() time.Time
	// Timeout bounds each ledger statement (default 10s).
	Timeout time.Duration
}

var _ operator.TaskLedger = (*Ledger)(nil)

// New wraps an open database handle. Call Migrate before use.
func New(db *sql.DB, schema, prefix string) (*Ledger, error) {
	if !schemaPattern.MatchString(schema) {
		return nil, fmt.Errorf("invalid operator schema %q", schema)
	}
	return &Ledger{db: db, schema: schema, prefix: prefix, now: time.Now}, nil
}

// Open connects with the production driver, verifies reachability and
// applies the idempotent schema migration.
func Open(ctx context.Context, cfg Config, prefix string) (*Ledger, error) {
	db, err := sql.Open(DriverName, cfg.DSN)
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(4)
	db.SetMaxIdleConns(2)
	db.SetConnMaxIdleTime(5 * time.Minute)
	l, err := New(db, cfg.Schema, prefix)
	if err != nil {
		_ = db.Close()
		return nil, err
	}
	pingCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	if err := db.PingContext(pingCtx); err != nil {
		_ = db.Close()
		return nil, fmt.Errorf("operator database unreachable: %w", err)
	}
	if err := l.Migrate(ctx); err != nil {
		_ = db.Close()
		return nil, err
	}
	return l, nil
}

// Close releases the pool.
func (l *Ledger) Close() error { return l.db.Close() }

func (l *Ledger) table() string { return quoteIdent(l.schema) + ".tasks" }
func (l *Ledger) seq() string   { return quoteIdent(l.schema) + ".task_seq" }

func quoteIdent(s string) string { return `"` + strings.ReplaceAll(s, `"`, `""`) + `"` }

// MigrationStatements returns the idempotent DDL applied at startup.
func (l *Ledger) MigrationStatements() []string {
	t := l.table()
	return []string{
		`CREATE TABLE IF NOT EXISTS ` + t + ` (
  task_id TEXT PRIMARY KEY,
  app_id TEXT NOT NULL,
  tool TEXT NOT NULL,
  source TEXT NOT NULL,
  organization_id TEXT NOT NULL,
  project_id TEXT NOT NULL,
  user_id TEXT NOT NULL,
  idempotency_key TEXT NOT NULL DEFAULT '',
  params_digest TEXT NOT NULL,
  status TEXT NOT NULL,
  doc JSONB NOT NULL,
  created_at TIMESTAMPTZ NOT NULL,
  updated_at TIMESTAMPTZ NOT NULL
)`,
		`CREATE UNIQUE INDEX IF NOT EXISTS tasks_idempotency_uq ON ` + t + ` (organization_id, project_id, idempotency_key) WHERE idempotency_key <> ''`,
		`CREATE INDEX IF NOT EXISTS tasks_org_created_idx ON ` + t + ` (organization_id, created_at DESC)`,
		`CREATE INDEX IF NOT EXISTS tasks_status_idx ON ` + t + ` (status)`,
		`CREATE SEQUENCE IF NOT EXISTS ` + l.seq(),
	}
}

// Migrate applies MigrationStatements.
func (l *Ledger) Migrate(ctx context.Context) error {
	for _, stmt := range l.MigrationStatements() {
		c, cancel := l.ctx(ctx)
		_, err := l.db.ExecContext(c, stmt)
		cancel()
		if err != nil {
			return fmt.Errorf("migrate operator ledger: %w", err)
		}
	}
	return nil
}

func (l *Ledger) ctx(parent context.Context) (context.Context, context.CancelFunc) {
	d := l.Timeout
	if d <= 0 {
		d = 10 * time.Second
	}
	return context.WithTimeout(parent, d)
}

func stamp(t time.Time) string { return t.UTC().Format(time.RFC3339Nano) }

func decode(raw []byte) (operator.Task, error) {
	var t operator.Task
	if err := json.Unmarshal(raw, &t); err != nil {
		return operator.Task{}, fmt.Errorf("decode task: %w", err)
	}
	return t, nil
}

func (l *Ledger) findByKey(ctx context.Context, t operator.Task) (operator.Task, bool, error) {
	var raw []byte
	err := l.db.QueryRowContext(ctx, `SELECT doc FROM `+l.table()+` WHERE organization_id = $1 AND project_id = $2 AND idempotency_key = $3`,
		t.OrganizationID, t.ProjectID, t.IdempotencyKey).Scan(&raw)
	if errors.Is(err, sql.ErrNoRows) {
		return operator.Task{}, false, nil
	}
	if err != nil {
		return operator.Task{}, false, err
	}
	cur, err := decode(raw)
	return cur, err == nil, err
}

func replay(cur, t operator.Task) (operator.Task, bool, error) {
	if !cur.MatchesSubmission(t) {
		return operator.Task{}, false, operator.ErrIdempotencyConflict
	}
	return cur, true, nil
}

// CreateOrReplay inserts a queued task or replays the idempotent original.
func (l *Ledger) CreateOrReplay(t operator.Task) (operator.Task, bool, error) {
	ctx, cancel := l.ctx(context.Background())
	defer cancel()
	if t.IdempotencyKey != "" {
		cur, found, err := l.findByKey(ctx, t)
		if err != nil {
			return operator.Task{}, false, err
		}
		if found {
			return replay(cur, t)
		}
	}
	var seq int64
	if err := l.db.QueryRowContext(ctx, `SELECT nextval('`+strings.ReplaceAll(l.seq(), `'`, `''`)+`')`).Scan(&seq); err != nil {
		return operator.Task{}, false, err
	}
	now := l.now()
	t.TaskID = operator.NewTaskID(l.prefix, now, seq)
	t.Status = "queued"
	t.CreatedAt, t.UpdatedAt = stamp(now), stamp(now)
	doc, err := json.Marshal(t)
	if err != nil {
		return operator.Task{}, false, err
	}
	res, err := l.db.ExecContext(ctx, `INSERT INTO `+l.table()+` (task_id, app_id, tool, source, organization_id, project_id, user_id, idempotency_key, params_digest, status, doc, created_at, updated_at)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13) ON CONFLICT DO NOTHING`,
		t.TaskID, t.AppID, t.Tool, t.Source, t.OrganizationID, t.ProjectID, t.UserID, t.IdempotencyKey, t.ParamsDigest, t.Status, string(doc), now.UTC(), now.UTC())
	if err != nil {
		return operator.Task{}, false, err
	}
	if n, err := res.RowsAffected(); err == nil && n == 0 {
		// Lost an idempotency race against a concurrent submit.
		if t.IdempotencyKey == "" {
			return operator.Task{}, false, fmt.Errorf("task id collision: %s", t.TaskID)
		}
		cur, found, err := l.findByKey(ctx, t)
		if err != nil {
			return operator.Task{}, false, err
		}
		if !found {
			return operator.Task{}, false, operator.ErrNotFound
		}
		return replay(cur, t)
	}
	return t, false, nil
}

// Update mutates one task under a row lock.
func (l *Ledger) Update(id string, fn func(*operator.Task)) (operator.Task, error) {
	ctx, cancel := l.ctx(context.Background())
	defer cancel()
	tx, err := l.db.BeginTx(ctx, nil)
	if err != nil {
		return operator.Task{}, err
	}
	defer func() { _ = tx.Rollback() }()
	var raw []byte
	err = tx.QueryRowContext(ctx, `SELECT doc FROM `+l.table()+` WHERE task_id = $1 FOR UPDATE`, id).Scan(&raw)
	if errors.Is(err, sql.ErrNoRows) {
		return operator.Task{}, operator.ErrNotFound
	}
	if err != nil {
		return operator.Task{}, err
	}
	t, err := decode(raw)
	if err != nil {
		return operator.Task{}, err
	}
	fn(&t)
	t.TaskID = id
	now := l.now()
	t.UpdatedAt = stamp(now)
	doc, err := json.Marshal(t)
	if err != nil {
		return operator.Task{}, err
	}
	if _, err := tx.ExecContext(ctx, `UPDATE `+l.table()+` SET status = $2, doc = $3, updated_at = $4 WHERE task_id = $1`, id, t.Status, string(doc), now.UTC()); err != nil {
		return operator.Task{}, err
	}
	if err := tx.Commit(); err != nil {
		return operator.Task{}, err
	}
	return t, nil
}

// Get returns a task visible to the organization ("" = internal caller).
func (l *Ledger) FindSubmission(orgID, projectID, key string) (operator.Task, error) {
	ctx, cancel := l.ctx(context.Background())
	defer cancel()
	t, found, err := l.findByKey(ctx, operator.Task{OrganizationID: orgID, ProjectID: projectID, IdempotencyKey: key})
	if err == nil && !found {
		err = operator.ErrNotFound
	}
	return t, err
}

func (l *Ledger) Get(orgID, id string) (operator.Task, error) {
	ctx, cancel := l.ctx(context.Background())
	defer cancel()
	var raw []byte
	err := l.db.QueryRowContext(ctx, `SELECT doc FROM `+l.table()+` WHERE task_id = $1 AND ($2 = '' OR organization_id = $2)`, id, orgID).Scan(&raw)
	if errors.Is(err, sql.ErrNoRows) {
		return operator.Task{}, operator.ErrNotFound
	}
	if err != nil {
		return operator.Task{}, err
	}
	return decode(raw)
}

// PendingArchives selects only tasks explicitly enrolled at creation.
func (l *Ledger) PendingArchives(parent context.Context) ([]operator.Task, error) {
	return l.pendingArchives(parent, "tela")
}
func (l *Ledger) PendingH3Archives(parent context.Context) ([]operator.Task, error) {
	return l.pendingArchives(parent, "video-engine-cluster")
}
func (l *Ledger) PendingLipSyncArchives(parent context.Context) ([]operator.Task, error) {
	return l.pendingArchives(parent, "video-lipsync")
}
func (l *Ledger) PendingMotionArchives(parent context.Context) ([]operator.Task, error) {
	return l.pendingArchives(parent, "video-minimax-h3-motion-transfer")
}
func (l *Ledger) PendingSwapArchives(parent context.Context) ([]operator.Task, error) {
	return l.pendingArchives(parent, "video-minimax-h3-character-swap")
}
func (l *Ledger) pendingArchives(parent context.Context, app string) ([]operator.Task, error) {
	ctx, cancel := l.ctx(parent)
	defer cancel()
	rows, err := l.db.QueryContext(ctx, `SELECT doc FROM `+l.table()+` WHERE app_id=$1 AND status='succeeded' AND doc->>'archivePending'='true' AND (doc->>'hidden') IS DISTINCT FROM 'true' ORDER BY created_at`, app)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []operator.Task
	for rows.Next() {
		var raw []byte
		if err := rows.Scan(&raw); err != nil {
			return nil, err
		}
		t, err := decode(raw)
		if err != nil {
			return nil, err
		}
		out = append(out, t)
	}
	return out, rows.Err()
}

// List returns the organization's tasks, newest first.
func (l *Ledger) List(orgID, projectID string) []operator.Task {
	out := make([]operator.Task, 0)
	ctx, cancel := l.ctx(context.Background())
	defer cancel()
	rows, err := l.db.QueryContext(ctx, fmt.Sprintf(`SELECT doc FROM %s WHERE organization_id = $1 AND ($2 = '' OR project_id = $2) AND (doc->>'hidden') IS DISTINCT FROM 'true' ORDER BY created_at DESC, task_id DESC LIMIT %d`, l.table(), listLimit), orgID, projectID)
	if err != nil {
		log.Printf("operator ledger list failed: %v", err)
		return out
	}
	defer rows.Close()
	for rows.Next() {
		var raw []byte
		if err := rows.Scan(&raw); err != nil {
			log.Printf("operator ledger list scan failed: %v", err)
			return out
		}
		if t, err := decode(raw); err == nil {
			out = append(out, t)
		}
	}
	if err := rows.Err(); err != nil {
		log.Printf("operator ledger list failed: %v", err)
	}
	return out
}

const terminalStatuses = `('succeeded', 'failed', 'cancelled')`

// FailQueued immediately marks all unleased queued tasks in PostgreSQL as failed (D2 stop drain).
func (l *Ledger) FailQueued(code, message string) int {
	c, cancel := l.ctx(context.Background())
	rows, err := l.db.QueryContext(c, `SELECT task_id FROM `+l.table()+` WHERE status = 'queued' ORDER BY created_at`)
	if err != nil {
		cancel()
		return 0
	}
	var ids []string
	for rows.Next() {
		var id string
		if rows.Scan(&id) == nil {
			ids = append(ids, id)
		}
	}
	_ = rows.Close()
	cancel()

	failed := 0
	for _, id := range ids {
		var changed bool
		_, uErr := l.Update(id, func(t *operator.Task) {
			if t.Status != "queued" || t.LeaseID != "" {
				return
			}
			t.Status = "failed"
			t.ErrorCode = code
			t.ErrorMessage = message
			t.Trace = append(t.Trace, "failed:"+code)
			changed = true
		})
		if uErr == nil && changed {
			failed++
		}
	}
	return failed
}

// InFlight counts unfinished tasks.
func (l *Ledger) InFlight() int {
	ctx, cancel := l.ctx(context.Background())
	defer cancel()
	var n int
	if err := l.db.QueryRowContext(ctx, `SELECT count(*) FROM `+l.table()+` WHERE status NOT IN `+terminalStatuses).Scan(&n); err != nil {
		log.Printf("operator ledger inflight failed: %v", err)
		return 0
	}
	return n
}

// PendingTaskIDs includes motion tasks with a committed result and pending lease cleanup.
func (l *Ledger) PendingTaskIDs(ctx context.Context) ([]string, error) {
	c, cancel := l.ctx(ctx)
	where := "status NOT IN " + terminalStatuses
	if l.prefix == "hmt" {
		where += " OR COALESCE(doc->>'leaseId', '') <> ''"
	}
	rows, err := l.db.QueryContext(c, `SELECT task_id FROM `+l.table()+` WHERE `+where+` ORDER BY created_at`)
	if err != nil {
		cancel()
		return nil, err
	}
	var ids []string
	for rows.Next() {
		var id string
		if err := rows.Scan(&id); err != nil {
			_ = rows.Close()
			cancel()
			return nil, err
		}
		ids = append(ids, id)
	}
	err = rows.Err()
	_ = rows.Close()
	cancel()
	if err != nil {
		return nil, err
	}
	return ids, nil
}

func (l *Ledger) RecoverOrphans(ctx context.Context) ([]string, error) {
	ids, err := l.PendingTaskIDs(ctx)
	if err != nil {
		return nil, err
	}
	recovered := make([]string, 0, len(ids))
	for _, id := range ids {
		_, err := l.Update(id, func(t *operator.Task) {
			if t.Terminal() {
				return
			}
			t.Status = "failed"
			t.ErrorCode = "CONTROL_RESTARTED"
			t.ErrorMessage = "control plane restarted before the task finished; resubmit with a new request id"
			t.Trace = append(t.Trace, "failed:control-restarted")
		})
		if err != nil {
			return recovered, err
		}
		recovered = append(recovered, id)
	}
	return recovered, nil
}
