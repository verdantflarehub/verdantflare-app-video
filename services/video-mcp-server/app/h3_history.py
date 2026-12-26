"""Owned H3 history and explicitly linked, read-only project results."""
from __future__ import annotations

import re
from urllib.parse import urlsplit, urlunsplit

import httpx

from . import operator_forward as op, motion_fixed
from .delivery import CALLER, ExecutionError, project_head
from .imports import UUID7
from .tasks import TaskRecord, TaskNotFound

_ID = re.compile(r"vec-[0-9]{14}-[0-9]{4,}")
LIP_ID = re.compile(r"vls-[0-9]{14}-[0-9]{4,}")
_ROUTES = {"h3-fasth3", "h3-singularity"}


def linked_runs(manifest):
    return {r["run_id"] for r in manifest["run_refs"]
            if isinstance(r, dict) and r.get("service_id") in ("video", "video-mcp", op.ENGINE_CLUSTER)
            and isinstance(r.get("run_id"), str)}


PROCESSING = {"videoh3.regenerate2k": "regenerate_2k", "videoh3.interpolate": "postprocess_rife",
              "videoh3.depth": "depth"}


def _archive_stage(task, params, stages):
    """Only the verified last output of a normalized generation chain is deliverable."""
    if task.get("archiveOnResult") is not True or task.get("source") != "mcp":
        return None
    post = params.get("postprocess")
    if task.get("tool") == "videoh3.generate" and post in (None, {}):
        return None if "regenerate_2k" in stages or "postprocess_rife" in stages else "generation"
    if post is None:
        post = {}
    if not isinstance(post, dict) or set(post) - {"regenerate_2k", "rife"}:
        return None
    initial = "lipsync" if task.get("tool") == "videolipsync.sync" else PROCESSING.get(task.get("tool"), "generation")
    if initial != "generation" and (post and (initial != "regenerate_2k" or set(post) != {"rife"})
                                    or initial == "depth" and params.get("output_format") != "mp4"):
        return None
    chain = [initial]
    if "regenerate_2k" in post:
        regen = post["regenerate_2k"]
        if not isinstance(regen, dict) or regen.get("grid_mode") not in {"budget_1440p", "exact_2x"}:
            return None
        chain.append("regenerate_2k")
    if "rife" in post:
        if post["rife"] != {"target_fps_num": 48, "target_fps_den": 1}:
            return None
        chain.append("postprocess_rife")
    if any(k in stages and k not in chain for k in ("generation", "depth", "regenerate_2k", "postprocess_rife")):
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


def _project(t, org, user, project, task_id, *, links=None, processing=False):
    if not isinstance(t, dict) or t.get("organizationId") != org:
        return None
    tid, pid = t.get("taskId"), t.get("projectId")
    swap = bool(processing and motion_fixed.SWAP_ID.fullmatch(task_id))
    if swap or processing and motion_fixed.ID.fullmatch(task_id):
        if tid != task_id or not isinstance(pid, str) or not pid or (project and project != pid):
            return None
        return motion_fixed.project_record(t, user, swap=swap)
    lip = bool(processing and LIP_ID.fullmatch(task_id))
    if not isinstance(tid, str) or not (LIP_ID if lip else _ID).fullmatch(tid) or (task_id and tid != task_id):
        return None
    if not isinstance(pid, str) or not pid or (project and pid != project):
        return None
    initial = PROCESSING.get(t.get("tool")) if processing and task_id else None
    if lip:
        if t.get("appId") != op.LIPSYNC or t.get("tool") != "videolipsync.sync" or t.get("hidden"):
            return None
        initial = "lipsync"
    elif t.get("appId") != op.ENGINE_CLUSTER or (not initial and t.get("tool") != "videoh3.generate") or t.get("hidden"):
        return None
    owner = t.get("userId")
    shared = owner != user
    if shared and (not isinstance(owner, str) or not owner.strip() or links is None
                   or t.get("status") != "succeeded" or not isinstance(t.get("outputArtifactId"), str)
                   or not re.fullmatch(r"art_[0-9a-f]{32}", t["outputArtifactId"]) or tid not in links(pid)):
        return None
    params = t.get("params") or {}
    if initial:
        native, fixed = t.get("inputArtifactId"), t.get("fixedInputs")
        stages = t.get("stageOutputs") or {}
        stage = _archive_stage(t, params, stages)
        if (shared or not stage or t.get("status") != "succeeded" or t.get("stage") != "completed"
                or not isinstance(native, str) or not re.fullmatch(r"art_[0-9a-f]{32}", native)
                or native != params.get("source_video_artifact_id" if lip else "source_artifact_id") or not isinstance(fixed, dict)
                or set(fixed) != ({"source", "audio"} if lip else {"source"}) or native == t.get("outputArtifactId")):
            return None
        request = {"source_artifact_id": native}
        if lip:
            audio = params.get("audio_artifact_id")
            if (not isinstance(audio, str) or not re.fullmatch(r"art_[0-9a-f]{32}", audio)
                    or audio in (native, t["outputArtifactId"])):
                return None
            request["audio_artifact_id"] = audio
        return TaskRecord(video_task_id=tid, runtime_task_id=tid, project_id=pid, service=initial,
            runtime_route=initial, runtime_stage=t["stage"], status="succeeded", request=request,
            authority={"organization_id": org, "user_id": owner}, idempotency_key="", input_digest="",
            provider_state={"archive_on_result": True, "archive_stage": stage, "fixed_inputs": fixed,
                            "archive_pending": t.get("archivePending") is True, "fixed_media_id": t.get("fixedMediaId"),
                            "audio_sha256": stages.get("lipsync_audio_sha256"),
                            "source_sha256": stages.get(initial + "_input_sha256")},
            created_at=t["createdAt"], updated_at=t["updatedAt"], artifact_id=t["outputArtifactId"],
            media=stages["media"])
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
                        "archive_requested": t.get("archiveOnResult") is True,
                        "archive_pending": t.get("archivePending") is True, "fixed_media_id": t.get("fixedMediaId"),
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


def records(project: str = "", *, task_id: str = "", read_client=None, output_id="", processing=False) -> list[TaskRecord]:
    caller = CALLER.get() or {}
    user, org = caller.get("user_id"), caller.get("organization_id")
    lip = processing and LIP_ID.fullmatch(task_id)
    motion = processing and motion_fixed.ID.fullmatch(task_id)
    swap = processing and motion_fixed.SWAP_ID.fullmatch(task_id)
    owner = op.CHARSWAP if swap else op.MOTION_TRANSFER if motion else op.LIPSYNC if lip else op.ENGINE_CLUSTER
    url = op.operator_url(owner)
    if not url or not user or not org or (task_id and not swap and not motion and not lip and not _ID.fullmatch(task_id)):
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
            record = _project(t, org, user, project, task_id, links=links if scoped else None, processing=processing)
            if record is not None:
                rows[record.video_task_id] = record
        return list(rows.values())
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RuntimeError("h3_history_unavailable") from exc
    finally:
        if op._client is None:
            client.close()


def output_owner(artifact, *, read_client):
    """Only the visible producer can authorize a legacy shot, never a consumer."""
    rows = records(artifact.project_id, read_client=read_client, output_id=artifact.artifact_id)
    matches = [row for row in rows if row.artifact_id == artifact.artifact_id and row.status == "succeeded"]
    return matches[0] if len(matches) == 1 else None


def processing_result(record):
    state = record.provider_state or {}
    return ("fixed_inputs" in state or "motion_inputs" in state) and any(
        pattern.fullmatch(record.video_task_id) for pattern in (_ID, LIP_ID, motion_fixed.ID, motion_fixed.SWAP_ID))


def dashboard_ready(record):
    if not processing_result(record):
        return True
    state = record.provider_state
    ids = [state.get("fixed_media_id")]
    if "motion_inputs" in state:
        ids.append(state.get("comparison_fixed"))
    return bool(state.get("archive_on_result") and not state.get("archive_pending")
                and all(isinstance(v, str) and v.startswith("vfa1_") and UUID7.fullmatch(v[5:]) for v in ids)
                and len(set(ids)) == len(ids))


def get(store, task_id, *, read_client=None, processing=False):
    if not task_id.startswith("vec-") and not (processing and any(pattern.fullmatch(task_id) for pattern in (LIP_ID, motion_fixed.ID, motion_fixed.SWAP_ID))):
        return store.get(task_id)
    rows = records(task_id=task_id, read_client=read_client, processing=processing)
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
