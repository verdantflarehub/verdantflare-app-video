"""Read-only projection of owned H3 generations. Never enqueue local work."""
from __future__ import annotations

import re
from urllib.parse import urlsplit, urlunsplit

import httpx

from . import operator_forward as op
from .delivery import CALLER
from .tasks import TaskRecord, TaskNotFound

_ID = re.compile(r"vec-[0-9]{14}-[0-9]{4,}")
_ROUTES = {"h3-fasth3", "h3-singularity"}


def _project(t, org, user, project, task_id):
    if not isinstance(t, dict) or t.get("organizationId") != org or t.get("userId") != user:
        return None
    tid, pid = t.get("taskId"), t.get("projectId")
    if not isinstance(tid, str) or not _ID.fullmatch(tid) or (task_id and tid != task_id):
        return None
    if not isinstance(pid, str) or not pid or (project and pid != project):
        return None
    if t.get("appId") != op.ENGINE_CLUSTER or t.get("tool") != "videoh3.generate" or t.get("hidden"):
        return None
    params = t.get("params") or {}
    route = t.get("route") or params.get("route")
    if route not in _ROUTES:
        return None
    stages = t.get("stageOutputs") or {}
    request = {k: params[k] for k in ("prompt", "aspect_ratio", "duration_seconds", "quality_profile",
                                      "references", "image_guidance", "model") if k in params}
    request.setdefault("model", "minimax-h3-ref2va")
    request["route"] = route
    return TaskRecord(
        video_task_id=tid, runtime_task_id=tid, project_id=pid, service=route, runtime_route=route,
        request=request, authority={"organization_id": org, "user_id": user},
        idempotency_key="", input_digest=t.get("paramsDigest", ""), status=t["status"],
        runtime_stage=t.get("stage"), created_at=t["createdAt"], updated_at=t["updatedAt"],
        dispatched_at=t.get("startedAt") or t.get("dispatchedAt"),
        completed_at=t.get("completedAt") or (t["updatedAt"] if t["status"] in {"succeeded", "failed", "cancelled"} else None),
        artifact_id=t.get("outputArtifactId") if t["status"] == "succeeded" else None,
        media=stages.get("media"), error={"code": t["errorCode"]} if t.get("errorCode") else None,
    )


def records(project: str = "", *, task_id: str = "") -> list[TaskRecord]:
    caller = CALLER.get() or {}
    user, org = caller.get("user_id"), caller.get("organization_id")
    url = op.operator_url(op.ENGINE_CLUSTER)
    if not url or not user or not org or (task_id and not _ID.fullmatch(task_id)):
        return []
    parts = urlsplit(url)
    path = parts.path.rstrip("/").removesuffix("/mcp") + "/api/v1/tasks"
    if task_id:
        path += "/" + task_id
    api = urlunsplit((parts.scheme, parts.netloc, path, "", ""))
    client = op._client or httpx.Client(timeout=6, trust_env=False)
    try:
        r = client.get(api, headers={"X-User-Id": user, "X-Organization-Id": org,
                                     "X-Project-Id": project or ""}, follow_redirects=False)
        if r.status_code in (403, 404):
            return []
        r.raise_for_status()
        data = r.json()
        items = [data] if task_id else data["items"]
        if not isinstance(items, list):
            raise ValueError("invalid history")
        rows = {}
        for t in items:
            record = _project(t, org, user, project, task_id)
            if record is not None:
                rows[record.video_task_id] = record
        return list(rows.values())
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RuntimeError("h3_history_unavailable") from exc
    finally:
        if op._client is None:
            client.close()


def get(store, task_id):
    if not task_id.startswith("vec-"):
        return store.get(task_id)
    rows = records(task_id=task_id)
    if not rows:
        raise TaskNotFound("not_found")
    return rows[0]


def merge(local, project="", *, best_effort=False):
    try:
        remote = records(project)
    except RuntimeError:
        if not best_effort:
            raise
        # Keep unrelated local Dashboard tasks accessible during an operator outage.
        return local
    return sorted([*local, *remote], key=lambda row: (row.created_at, row.video_task_id), reverse=True)


def remove(items: list[tuple[str, str]], project: str = "") -> set[str]:
    valid = [(tid, status) for tid, status in items if isinstance(tid, str) and _ID.fullmatch(tid) and status]
    if not valid:
        return set()
    caller = CALLER.get() or {}
    user, org = caller.get("user_id"), caller.get("organization_id")
    url = op.operator_url(op.ENGINE_CLUSTER)
    if not url or not user or not org:
        return set()
    parts = urlsplit(url)
    path = parts.path.rstrip("/").removesuffix("/mcp") + "/api/v1/tasks/remove"
    api = urlunsplit((parts.scheme, parts.netloc, path, "", ""))
    client = op._client or httpx.Client(timeout=15, trust_env=False)
    removed: set[str] = set()
    try:
        headers = {
            "X-User-Id": user,
            "X-Organization-Id": org,
            "X-Project-Id": project or "",
        }
        for start in range(0, len(valid), 500):
            batch = valid[start : start + 500]
            payload = {"items": [{"id": tid, "status": status} for tid, status in batch]}
            r = client.post(api, headers=headers, json=payload, follow_redirects=False)
            if r.status_code != 200:
                continue
            data = r.json()
            if not isinstance(data, dict):
                continue
            raw_ids = data.get("removed_ids")
            if isinstance(raw_ids, list):
                removed.update(str(v) for v in raw_ids if isinstance(v, str))
            else:
                failed_ids = set()
                for reason in data.get("reasons") or []:
                    if isinstance(reason, str):
                        prefix = reason.split(" ", 1)[0]
                        if _ID.fullmatch(prefix):
                            failed_ids.add(prefix)
                if int(data.get("removed") or 0) > 0:
                    removed.update(tid for tid, _ in batch if tid not in failed_ids)
        return removed
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        return removed
    finally:
        if op._client is None:
            client.close()
