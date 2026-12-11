"""Single-slot supervisor for a lease-bound Tela worker subprocess."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from .tasks import TaskStore, WORKER_FAILURES
from .inputs import sha256


def stop_group(process):
    if os.name == "nt":
        if process.poll() is None:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           capture_output=True, check=False)
        process.wait(timeout=10)
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            process.wait(timeout=5)
            return
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if process.poll() is not None:
                # Subreaper adoption moves any surviving grandchildren to this
                # supervisor. Reap only this job's process group.
                while True:
                    try:
                        pid, _ = os.waitpid(-process.pid, os.WNOHANG)
                    except ChildProcessError:
                        break
                    if not pid:
                        break
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                process.wait(timeout=5)
                return
            time.sleep(0.05)
    raise RuntimeError("WORKER_NOT_SETTLED")


class Supervisor:
    def __init__(self, root, fence, identity, command=None, slot_fd=None):
        self.root = Path(root).resolve()
        self.store = TaskStore(self.root)
        self.fence = fence
        self.identity = identity
        self.command = command or [sys.executable, "-m", "h3_motion_transfer.worker"]
        self.lock = threading.RLock()
        self.active = None
        self.slot_fd = slot_fd
        self.model_error = None

    def recover(self):
        """Called at startup with exclusive ownership of the shared worker slot."""
        for task in self.store.unfinished():
            row = self.store.status(task)
            if row["status"] == "queued":
                self.store.claim(task)
            receipt = {}
            error = None
            if not row["cancel_requested"]:
                try:
                    work = self.root / task
                    receipt = json.loads((work / "receipt.json").read_bytes())
                    for role in ("output", "comparison"):
                        path = work / (role + ".mp4")
                        if path.is_symlink() or sha256(path) != receipt[role + "_sha256"]:
                            raise ValueError("artifact digest mismatch")
                except (OSError, ValueError, KeyError, TypeError):
                    error = "ENGINE_FAILED"
            self.fence.seal_task_epoch(task)
            self.store.finish(task, receipt, error)

    def health(self):
        return {"ready": self.fence.policy == "enforce" and not self.model_error, "model_error": self.model_error, "runtime_identity": self.identity,
                "active_task_id": self.active, "gpu_epoch": self.fence.current_epoch}

    def submit(self, payload, headers):
        task = payload["idempotency_key"]
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        with self.lock:
            if self.model_error:
                raise ValueError(self.model_error)
            if self.fence.policy != "enforce":
                raise PermissionError("GPU_GRANT_REQUIRED")
            _, replay = self.fence.extract_and_validate(headers, key_id=task, request_digest=digest, identity=self.identity)
            if replay and replay != task:
                raise ValueError("IDEMPOTENCY_CONFLICT")
            if self.active and self.active != task:
                raise ValueError("WORKER_BUSY")
            if self.fence.is_key_revoked_or_sealed(task):
                try:
                    existing = self.store.status(task)
                except KeyError:
                    raise PermissionError("REVOKED_GRANT") from None
                if not existing["worker_settled"]:
                    raise PermissionError("REVOKED_GRANT")
                return self.store.submit(payload)
            record = self.store.submit(payload)
            if record["status"] != "queued":
                return record
            self.fence.bind_task_id(task, task)
            self.fence.allocate_worker_epoch(task)
            request = self.store.claim(task)
            if request is None:
                self.fence.seal_task_epoch(task)
                return self.store.status(task)
            self.active = task
            threading.Thread(target=self._run, args=(task, request), daemon=True).start()
            return record

    def _run(self, task, request):
        result = {}
        error = None
        process = None
        try:
            opts = {"start_new_session": True} if os.name != "nt" else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if self.slot_fd is not None:
                opts.update(pass_fds=(self.slot_fd,), env={**os.environ, "MOTION_SLOT_FD": str(self.slot_fd)})
            process = subprocess.Popen(self.command, stdin=subprocess.PIPE, **opts)
            process.stdin.write(json.dumps({"request": request, "directory": str(self.root / task)}).encode())
            process.stdin.close()
            while process.poll() is None and not self.store.status(task)["cancel_requested"]:
                time.sleep(0.1)
        except (OSError, ValueError):
            error = "ENGINE_FAILED"
        finally:
            if process is not None:
                stop_group(process)
        if not self.store.status(task)["cancel_requested"] and error is None:
            try:
                if process.returncode:
                    error = WORKER_FAILURES.get(process.returncode, "ENGINE_FAILED")
                else:
                    result = json.loads((self.root / task / "receipt.json").read_bytes())
                    if not isinstance(result, dict) or not result.get("output_sha256") or not result.get("comparison_sha256"):
                        raise ValueError("incomplete worker receipt")
            except (ValueError, OSError):
                error = "ENGINE_FAILED"
        with self.lock:
            self.fence.seal_task_epoch(task)
            self.store.finish(task, result, error)
            self.active = None
