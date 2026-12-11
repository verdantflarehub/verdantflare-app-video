"""Durable receipts shared by the supervisor, worker process and read endpoints."""
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path


# Private worker exit statuses consumed by the supervisor, never raw Tela exit codes.
GPU_OOM_EXIT = 71
MISSING_WEIGHTS_EXIT = 72
UNAVAILABLE_RECIPE_EXIT = 73
WORKER_FAILURES = {
    GPU_OOM_EXIT: "GPU_OOM",
    MISSING_WEIGHTS_EXIT: "MODEL_WEIGHTS_MISSING",
    UNAVAILABLE_RECIPE_EXIT: "RECIPE_UNAVAILABLE",
}


class TaskStore:
    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        self.db = root / "tasks.sqlite3"
        with closing(self.connect()) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS tasks (
                id TEXT PRIMARY KEY, request TEXT NOT NULL, digest TEXT NOT NULL,
                status TEXT NOT NULL, cancel_requested INTEGER NOT NULL DEFAULT 0,
                result TEXT NOT NULL DEFAULT '{}')""")

    def connect(self):
        db = sqlite3.connect(self.db, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    def submit(self, request):
        task = request["idempotency_key"]
        if not re.fullmatch(r"video_task_[a-f0-9]{32}", task):
            raise ValueError("invalid stage key")
        payload = json.dumps(request, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(payload.encode()).hexdigest()
        with closing(self.connect()) as db, db:
            db.execute("INSERT INTO tasks(id,request,digest,status) VALUES(?,?,?,'queued') ON CONFLICT(id) DO NOTHING",
                       (task, payload, digest))
            record = db.execute("SELECT digest FROM tasks WHERE id=?", (task,)).fetchone()
            if record["digest"] != digest:
                raise ValueError("IDEMPOTENCY_CONFLICT")
        return self.status(task)

    def claim(self, task):
        with closing(self.connect()) as db, db:
            claimed = db.execute("UPDATE tasks SET status='running' WHERE id=? AND status='queued'", (task,))
            if claimed.rowcount:
                return json.loads(db.execute("SELECT request FROM tasks WHERE id=?", (task,)).fetchone()[0])

    def status(self, task):
        with closing(self.connect()) as db:
            row = db.execute("SELECT status,cancel_requested,result FROM tasks WHERE id=?", (task,)).fetchone()
        if row is None:
            raise KeyError(task)
        return {**json.loads(row["result"]), "id": task, "status": row["status"],
                "cancel_requested": bool(row["cancel_requested"]),
                "worker_settled": row["status"] in {"succeeded", "failed", "cancelled"}}

    def unfinished(self):
        with closing(self.connect()) as db:
            return [row[0] for row in db.execute("SELECT id FROM tasks WHERE status IN ('queued','running') ORDER BY rowid")]

    def cancel(self, task):
        with closing(self.connect()) as db, db:
            db.execute("""UPDATE tasks SET cancel_requested=1,
                       status=CASE WHEN status='queued' THEN 'cancelled' ELSE status END
                       WHERE id=? AND status IN ('queued','running')""", (task,))
        return self.status(task)

    def finish(self, task, result, error=None):
        """Called by the supervisor only after reaping the worker and its children."""
        with closing(self.connect()) as db, db:
            db.execute("""UPDATE tasks SET status=CASE WHEN cancel_requested THEN 'cancelled' ELSE ? END,
                       result=CASE WHEN cancel_requested THEN '{}' ELSE ? END
                       WHERE id=? AND status='running'""",
                       ("failed" if error else "succeeded",
                        json.dumps({"error": {"code": error}} if error else result), task))
        return self.status(task)
