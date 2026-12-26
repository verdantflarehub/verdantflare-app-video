"""Project-scoped projection of authorized Tela tasks for the Video dashboard."""
import os
import re

import httpx

from . import h3_history, operator_forward as op
from .delivery import CALLER
from .tasks import TaskNotFound, TaskRecord

_ID = re.compile(r"tela-[0-9]{14}-[0-9]{4,}")


def _project(row, org, project, task_id):
    if not isinstance(row, dict) or row.get("organizationId") != org or row.get("hidden"):
        return None
    tid, pid = row.get("taskId"), row.get("projectId")
    if not isinstance(tid, str) or not _ID.fullmatch(tid) or (task_id and tid != task_id):
        return None
    if not isinstance(pid, str) or not pid or (project and project != pid):
        return None
    if row.get("appId") != "tela" or row.get("tool") != "tela.render":
        return None
    params = row.get("params") or {}
    status = row["status"]
    artifact = row.get("outputArtifactId") if status == "succeeded" else None
    fixed = op._fixed_tela(row.get("fixedMediaId"))
    state = {}
    if status == "succeeded":
        if row.get("archivePending") or row.get("fixedMediaId") or op._fixed_tela(artifact):
            stages = row.get("stageOutputs")
            digest = stages.get("output_sha256") if isinstance(stages, dict) else None
            if (row.get("archivePending") or not fixed or artifact != fixed or not isinstance(digest, str)
                    or not re.fullmatch(r"[0-9a-f]{64}", digest) or stages.get("artifact_id") != fixed):
                return None
            state = {"archive_on_result": True, "fixed_media_id": fixed}
        elif not isinstance(artifact, str) or not re.fullmatch(r"art_[0-9a-f]{32}", artifact):
            return None
    request = {"model": "MiniMax H3 · Tela", "route": "tela", "mode": params.get("mode"),
               "prompt": params.get("prompt"), "duration_seconds": params.get("seconds"), "seed": None}
    media = {key: params[key] for key in ("width", "height") if params.get(key)}
    if state:
        media["sha256"] = digest
    return TaskRecord(
        service="tela", video_task_id=tid, runtime_task_id=tid, runtime_route="tela",
        project_id=pid, status=status, request=request, media=media, artifact_id=artifact, provider_state=state,
        authority={"organization_id": org, "user_id": row["userId"]},
        idempotency_key="", input_digest="", created_at=row["createdAt"], updated_at=row["updatedAt"],
        completed_at=row["updatedAt"] if status in ("succeeded", "failed", "cancelled") else None,
    )


def _read(project="", task_id=""):
    caller = CALLER.get() or {}
    user, org = caller.get("user_id"), caller.get("organization_id")
    token = os.environ.get("TELA_CALLBACK_TOKEN")
    if not user or not org or not token or (task_id and not _ID.fullmatch(task_id)):
        return []
    headers = {"X-User-Id": user, "X-Organization-Id": org, "X-Project-Id": project or ""}
    if task_id:
        path = "/api/v1/tasks/" + task_id
    elif project:
        path = "/api/v1/tasks"
    else:
        path = "/internal/video/history"
        headers["Authorization"] = "Bearer " + token
    client = op._client or httpx.Client(timeout=6, trust_env=False)
    try:
        response = client.get(op._tela_api_url(path), headers=headers, follow_redirects=False)
        if response.status_code in (403, 404):
            return []
        response.raise_for_status()
        data = response.json()
        items = [data] if task_id else data["items"]
        return [r for item in items if (r := _project(item, org, project, task_id))]
    except (httpx.HTTPError, KeyError, TypeError, AttributeError, ValueError) as exc:
        raise RuntimeError("tela_history_unavailable") from exc
    finally:
        if op._client is None:
            client.close()


def get(store, task_id, *, read_client):
    if not task_id.startswith("tela-"):
        return h3_history.get(store, task_id, read_client=read_client)
    rows = _read(task_id=task_id)
    if not rows:
        raise TaskNotFound("not_found")
    return rows[0]


def read_task(store, task_id, *, read_client):
    if task_id.startswith("tela-"):
        return get(store, task_id, read_client=read_client)
    record = h3_history.get(store, task_id, read_client=read_client, processing=True)
    if not h3_history.dashboard_ready(record):
        raise TaskNotFound("not_found")
    return record


def merge(local, project="", *, read_client, search=""):
    records = h3_history.merge(local, project, best_effort=True, read_client=read_client)
    try:
        # Exact IDs and scoped views also work against older Tela releases.
        exact = str(search or "").strip().lower()
        if (exact.startswith(("vec-", "vls-", "hcs-", "hmt-"))
                and not any(r.video_task_id == exact for r in records)):
            rows = h3_history.records(project, task_id=exact, read_client=read_client, processing=True)
            records = [*records, *(r for r in rows if h3_history.processing_result(r) and h3_history.dashboard_ready(r))]
        remote = _read(project, exact if _ID.fullmatch(exact) else "")
    except RuntimeError:
        # A stopped operator must not hide other providers' tasks.
        return records
    if not remote:
        return records
    unique = {r.video_task_id: r for r in [*records, *remote]}
    return sorted(unique.values(), key=lambda r: (r.created_at, r.video_task_id), reverse=True)


def remove_selected(ids, *, read_client):
    """Reload authorized rows before grouping a confirmed dashboard selection."""
    try:
        rows = _read()
    except RuntimeError:
        return set()
    return remove_failed([r for r in rows if r.video_task_id in ids], read_client=read_client)


def remove_failed(records, *, read_client):
    """Only hide confirmed failures. Tela checks project and status again on update."""
    return _remove(records, "failed", read_client=read_client)


def remove_one(record, *, read_client):
    """A successful work requires individual confirmation, never bulk cleanup."""
    if record.status not in {"succeeded", "failed", "cancelled"}:
        return set()
    return _remove([record], record.status, read_client=read_client)


def _remove(records, status, *, read_client):
    from .delivery import authorize
    from .executor import ExecutionError

    caller = CALLER.get() or {}
    user, org = caller.get("user_id"), caller.get("organization_id")
    if not user or not org or not os.environ.get("TELA_CALLBACK_TOKEN"):
        return set()
    groups = {}
    for rec in records:
        if (rec.service == "tela" and rec.status == status and rec.project_id
                and (rec.authority or {}).get("organization_id") == org and _ID.fullmatch(rec.video_task_id)):
            groups.setdefault(rec.project_id, []).append(rec.video_task_id)
    removed = set()
    client = op._client or httpx.Client(timeout=30, trust_env=False)
    try:
        for project, ids in groups.items():
            try:
                authorize(read_client, project, require_write=True)
            except (ExecutionError, PermissionError, httpx.HTTPError):
                continue
            headers = {"X-User-Id": user, "X-Organization-Id": org, "X-Project-Id": project}
            for start in range(0, len(ids), 500):
                batch = ids[start:start + 500]
                try:
                    response = client.post(
                        op._tela_api_url("/api/v1/tasks/remove"), headers=headers,
                        json={"items": [{"id": tid, "status": status} for tid in batch]},
                        follow_redirects=False)
                    response.raise_for_status()
                    ack = response.json().get("removed_ids")
                    if isinstance(ack, list) and all(isinstance(tid, str) for tid in ack):
                        removed.update(set(batch).intersection(ack))
                except (httpx.HTTPError, AttributeError, ValueError):
                    continue
    finally:
        if op._client is None:
            client.close()
    return removed
