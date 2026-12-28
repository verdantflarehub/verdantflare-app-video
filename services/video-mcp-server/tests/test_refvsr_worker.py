"""Run with the GPU worker dependencies and video-super-resolution on PYTHONPATH."""
from pathlib import Path
from types import SimpleNamespace
import threading
import time

import pytest


def test_controller_renewal_is_bound_and_cannot_revive_expiry(tmp_path, monkeypatch):
    service = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(service / "app"))
    monkeypatch.syspath_prepend(str(service.parent / "video-super-resolution"))
    from refvsr_worker.guard import Guard, StaleFenceError
    from refvsr_worker.main import Renewal, app, renew
    from fastapi import HTTPException

    monkeypatch.setenv("VIDEO_GPU_GRANT_POLICY", "enforce")
    guard = Guard(state_path=tmp_path / "guard.json")
    now = time.time()
    grant = dict(lease_id="lease", fencing_token=12, expires_epoch=now + 12)
    guard._task_grants["job"] = grant
    queue = SimpleNamespace(lock=threading.RLock(), active_task_ids=lambda: ["job"], fence_guard=guard)
    monkeypatch.setattr(app.state, "queue", queue, raising=False)
    receipt = Renewal(lease_id="lease", fencing_token=12, expires_at=str(now + 90))
    assert renew("job", receipt) == {"ok": True}
    assert grant["expires_epoch"] == now + 90
    for wrong in (dict(fencing_token=13), dict(lease_id="other"), dict(expires_at=str(now - 1))):
        with pytest.raises(HTTPException) as exc:
            renew("job", receipt.model_copy(update=wrong))
        assert exc.value.status_code == 409
    grant["expires_epoch"] = now - 1
    with pytest.raises(HTTPException):
        renew("job", receipt)
    with pytest.raises(StaleFenceError):
        guard.verify_before_inference("job")
