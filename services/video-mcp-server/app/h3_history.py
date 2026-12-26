"""Owned H3 history and explicitly linked, read-only project results."""
from __future__ import annotations

import re
from urllib.parse import urlsplit, urlunsplit

import httpx

from . import operator_forward as op
from .delivery import CALLER, ExecutionError, project_head
from .tasks import TaskRecord, TaskNotFound

_ID = re.compile(r"vec-[0-9]{14}-[0-9]{4,}")
_ROUTES = {"h3-fasth3", "h3-singularity"}


def linked_runs(manifest):
    return {r["run_id"] for r in manifest["run_refs"]
            if isinstance(r, dict) and r.get("service_id") in ("video", "video-mcp", op.ENGINE_CLUSTER)
            and isinstance(r.get("run_id"), str)}


def _archive_stage(task, params, stages):
    """Only the verified last output of a normalized generation chain is deliverable."""
    if task.get("archiveOnResult") is not True or task.get("source") != "mcp":
        return None
    post = params.get("postprocess")
    if post in (None, {}):
        return None if "regenerate_2k" in stages or "postprocess_rife" in stages else "generation"
    if not isinstance(post, dict) or set(post) - {"regenerate_2k", "rife"}:
        return None
    chain = ["generation"]
    if "regenerate_2k" in post:
        regen = post["regenerate_2k"]
        if not isinstance(regen, dict) or regen.get("grid_mode") not in {"budget_1440p", "exact_2x"}:
            return None
        chain.append("regenerate_2k")
    if "rife" in post:
        if post["rife"] != {"target_fps_num": 48, "target_fps_den": 1}:
            return None
        chain.append("postprocess_rife")
    if any(k in stages and k not in chain for k in ("regenerate_2k", "postprocess_rife")):
        return None
    previous = None
    ids = set()
    for stage in chain:
        aid = stages.get(stage)
        digest = stages.get(stage + "_sha256")
        if (not isinstance(aid, str) or not re.fullmatch(r"art_[0-9a-f]{32}", aid) or aid in ids
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or (previous and stages.get(stage + "_input_sha256") != previous)):
            return None
        ids.add(aid)
        previous = digest
    media = stages.get("media")
    if (task.get("outputArtifactId") != stages[chain[-1]] or stages.get("output_sha256") != previous
            or not isinstance(media, dict) or media.get("sha256") != previous
            or type(media.get("size")) is not int or media["size"] <= 0):
        return None
    return chain[-1]


def _project(t, org, user, project, task_id, *, links=None):
    if not isinstance(t, dict) or t.get("organizationId") != org:
        return None
    tid, pid = t.get("taskId"), t.get("projectId")
    if not isinstance(tid, str) or not _ID.fullmatch(tid) or (task_id and tid != task_id):
        return None
    if not isinstance(pid, str) or not pid or (project and pid != project):
        return None
    if t.get("appId") != op.ENGINE_CLUSTER or t.get("tool") != "videoh3.generate" or t.get("hidden"):
        return None
    owner = t.get("userId")
    shared = owner != user
    if shared and (not isinstance(owner, str) or not owner.strip() or links is None
                   or t.get("status") != "succeeded" or not isinstance(t.get("outputArtifactId"), str)
                   or not re.fullmatch(r"art_[0-9a-f]{32}", t["outputArtifactId"]) or tid not in links(pid)):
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
    media = stages.get("media")
    if shared:
        # A project run grants access to its result only, never to its inputs.
        request = {"route": route, "model": "minimax-h3-ref2va"}
        media = {k: v for k, v in (media or {}).items()
                 if k in {"width", "height", "duration_seconds", "frames", "fps", "sha256", "size"}}
    stage = _archive_stage(t, params, stages)
    return TaskRecord(
        video_task_id=tid, runtime_task_id=tid, project_id=pid, service=route, runtime_route=route,
        provider_state={"archive_on_result": bool(stage), "archive_stage": stage,
                        "postprocessed": bool(params.get("postprocess")) or
                        "regenerate_2k" in stages or "postprocess_rife" in stages},
        request=request, authority={"organization_id": org, "user_id": owner},
        idempotency_key="", input_digest="" if shared else t.get("paramsDigest", ""), status=t["status"],
        runtime_stage=t.get("stage"), created_at=t["createdAt"], updated_at=t["updatedAt"],
        dispatched_at=t.get("startedAt") or t.get("dispatchedAt"),
        completed_at=t.get("completedAt") or (t["updatedAt"] if t["status"] in {"succeeded", "failed", "cancelled"} else None),
        artifact_id=t.get("outputArtifactId") if t["status"] == "succeeded" else None,
        media=media, error={"code": t["errorCode"]} if t.get("errorCode") and not shared else None,
    )


def records(project: str = "", *, task_id: str = "", read_client=None, output_id="") -> list[TaskRecord]:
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
        linked = {}

        def links(pid):
            if pid not in linked:
                try:
                    _, head = project_head(read_client, pid)
                    linked[pid] = linked_runs(head["manifest"])
                except (PermissionError, ValueError, ExecutionError):
                    linked[pid] = set()
            return linked[pid]

        rows = {}
        for t in items:
            matches_output = output_id and isinstance(t, dict) and t.get("outputArtifactId") == output_id
            scoped = read_client is not None and (task_id or matches_output or (project and project != "all"))
            record = _project(t, org, user, project, task_id, links=links if scoped else None)
            if record is not None:
                rows[record.video_task_id] = record
        return list(rows.values())
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RuntimeError("h3_history_unavailable") from exc
    finally:
        if op._client is None:
            client.close()


def get(store, task_id, *, read_client=None):
    if not task_id.startswith("vec-"):
        return store.get(task_id)
    rows = records(task_id=task_id, read_client=read_client)
    if not rows:
        raise TaskNotFound("not_found")
    return rows[0]


def merge(local, project="", *, best_effort=False, read_client=None, output_id=""):
    try:
        remote = records(project, read_client=read_client, output_id=output_id)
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
