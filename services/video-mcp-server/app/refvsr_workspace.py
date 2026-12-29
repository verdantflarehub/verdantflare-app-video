"""Project-scoped adapter for the RefVSR Studio control service."""
import hashlib
import hmac
import json
import os
import re
import time

from . import sr_fixed
from .delivery import CALLER, authorize, request_id
from .refvsr import PROFILE


def projects(client, actor):
    url = os.environ["VIDEO_PROJECT_SERVICE_URL"].rstrip("/")
    token = os.environ["VIDEO_PROJECT_SERVICE_TOKEN"]
    if not url or not token:
        raise PermissionError
    items, query = [], {"limit": 100}
    for _ in range(20):
        res = client.post(url + "/internal/v1/project/list", headers={
            "Authorization": "Bearer " + token, "X-Request-Id": request_id(),
            "X-User-Id": actor["user_id"], "X-Organization-Id": actor["organization_id"],
        }, json=query, timeout=5, follow_redirects=False)
        res.raise_for_status()
        page = res.json()
        items.extend(dict(project_id=p["project_id"], name=p["name"]) for p in page["items"])
        if not page.get("next_cursor"):
            return {"items": items}
        query = dict(limit=100, cursor=page["next_cursor"])
    raise ValueError("project_limit")


def visible(row, project, actor):
    return (row.project_id == project and row.service == "sr"
            and row.request.get("backend") == PROFILE["backend"]
            and all((row.authority or {}).get(k) == actor[k] for k in ("organization_id", "user_id"))
            and bool((row.provider_state or {}).get("fixed_inputs")))


def summary(row):
    fixed = row.provider_state["fixed_inputs"]
    refs = [fixed[k] for k in ("reference", "reference_2", "reference_3", "reference_4") if k in fixed]
    return dict(task_id=row.video_task_id, status=row.status, created_at=str(row.created_at),
                origin="UI 创作" if row.idempotency_key.startswith("refvsrui_") else "MCP 调用",
                stage=row.runtime_stage, source_artifact_id=fixed["source"],
                first_frame_artifact_id=fixed.get("first"), reference_artifact_ids=refs,
                seed=row.request.get("seed", 42), prompt=row.request.get("prompt", ""),
                error="超分失败，请检查原片、首帧和参考图后重试" if row.status == "failed" else "")


def proof(actor, args, key, expires):
    message = json.dumps([actor["organization_id"], actor["user_id"], args, key, expires],
                         sort_keys=True, allow_nan=False).encode()
    return hmac.new(os.environ["REFVSR_SUBMIT_TOKEN"].encode(), message, hashlib.sha256).hexdigest()


def dispatch(executor, restricted, action, project_id, payload):
    actor = CALLER.get() or {}
    if not actor.get("refvsr_bridge") or not actor.get("user_id") or not actor.get("organization_id"):
        raise PermissionError
    principal = {k: actor[k] for k in ("user_id", "organization_id", "station_id") if k in actor}
    ctx = CALLER.set(principal)
    try:
        return _run(executor, restricted, action, project_id, payload, principal)
    finally:
        CALLER.reset(ctx)


def _run(executor, restricted, action, project_id, payload, actor):
    if action == "projects":
        return projects(executor.client, actor)
    if not project_id:
        raise ValueError
    authorize(executor.client, project_id, require_write=action in ("preflight", "submit", "cancel"))
    if action == "engine":
        return {"authorized": True}
    if action == "tasks":
        from .server import _active_ratings
        rows, _ = executor.tasks.list_tasks(project_id=project_id, service="sr", limit=None,
                                            ratings_store=_active_ratings())
        return {"items": [summary(r) for r in rows if visible(r, project_id, actor) and not restricted(r)][:200]}
    if action in ("preflight", "submit"):
        data = dict(payload)
        key = data.pop("idempotency_key")
        ticket = data.pop("confirmation", {})
        if not re.fullmatch(r"[a-zA-Z0-9_-]{16,96}", key) or data.keys() - {
                "source_artifact_id", "first_frame_artifact_id", "reference_artifact_ids", "seed", "prompt"}:
            raise ValueError
        args = dict(data, project_id=project_id, **PROFILE)
        now = int(time.time())
        if action == "preflight":
            check = sr_fixed.preflight(executor, args)
            expires = now + 600
            return dict(parameters=check["parameters"], confirmation=dict(
                expires=expires, signature=proof(actor, args, key, expires)))
        expires = ticket["expires"]
        if (type(expires) is not int or not now < expires <= now + 600
                or not hmac.compare_digest(ticket["signature"], proof(actor, args, key, expires))):
            raise PermissionError
        record = sr_fixed.generate(executor, project_id, key, data.pop("source_artifact_id"), **data, **PROFILE)
        if not visible(record, project_id, actor) or restricted(record):
            raise PermissionError
        return summary(record)
    task = payload["task_id"]
    if not re.fullmatch(r"video_task_[a-f0-9]{32}", task):
        raise ValueError
    row = sr_fixed.checked_task(executor, task, restricted)
    if not visible(row, project_id, actor):
        raise PermissionError
    if action in ("result", "preview"):
        result = sr_fixed.result(executor, task, restricted, preview=action == "preview")
        return dict(task_id=task, artifact_id=result["artifact_id"], sha256=result["media"]["sha256"])
    if action not in ("status", "cancel"):
        raise ValueError
    adapter = executor.processing["sr"]
    row = adapter.cancel(task) if action == "cancel" else adapter.status(task)
    if not visible(row, project_id, actor) or restricted(row):
        raise PermissionError
    return summary(row)


def media_receipt(executor, restricted, task, role):
    """Read immutable bindings only. Never trigger an archive or a provider poll."""
    from .film_archive import h3_receipt
    if not re.fullmatch(r"video_task_[a-f0-9]{32}", task):
        raise ValueError
    row = sr_fixed.checked_task(executor, task, restricted)
    actor = CALLER.get() or {}
    if not visible(row, row.project_id, actor):
        raise PermissionError
    if role in {"source", "first", "reference", "reference_2", "reference_3", "reference_4"}:
        fixed = row.provider_state["fixed_inputs"][role]
        digest = row.provider_state[role + "_sha256"]
    elif role in {"output", "preview"} and row.status == "succeeded":
        preview = role == "preview"
        key = task + ("#comparison" if preview else "")
        receipt = h3_receipt(executor.artifacts, actor["organization_id"], row.project_id, key)
        digest = row.media["preview_sha256" if preview else "output_sha256"]
        native = row.media["preview_artifact_id"] if preview else row.artifact_id
        if (not receipt or receipt["owner"] != actor["user_id"] or receipt["native"] != native
                or receipt["sha256"] != digest or row.media["preview_artifact_id"] == row.artifact_id):
            raise PermissionError
        fixed = "vfa1_" + receipt["version_id"]
    else:
        raise ValueError
    return dict(project_id=row.project_id, task_id=task, role=role, artifact_id=fixed, sha256=digest)
