"""One approved Project shot -> H3 operator -> persistent server-side collection."""
from __future__ import annotations

from contextlib import closing, contextmanager
import json
import logging
import os
import re
import sqlite3
import time

from . import film_archive, h3_history, image_source, operator_forward
from .artifact_output import uuid7
from .delivery import CALLER, authorize
from .imports import UUID7
from .singularity import output_spec

LOG = logging.getLogger(__name__)
FIXED = dict(route="h3-singularity", model="minimax-h3-ref2va", mode="reference_to_video",
             quality_profile="du-0", image_guidance="first_frame", aspect_ratio="16:9")


def project_call(client, operation, project, actor, **payload):
    if operation not in {"production_resolve", "production_event"}:
        raise ValueError("unsupported_operation")
    root = os.environ["VIDEO_PROJECT_SERVICE_URL"].rstrip("/")
    headers = {"Authorization": "Bearer " + os.environ["VIDEO_PROJECT_SERVICE_TOKEN"],
               "X-User-Id": actor["user_id"], "X-Organization-Id": actor["organization_id"],
               "X-Request-Id": uuid7()}
    r = client.post(root + "/internal/v1/project/" + operation, headers=headers,
                    json={"project_id": project, **payload}, timeout=40, follow_redirects=False)
    r.raise_for_status()
    data = r.json()
    if data.get("project_id") != project or not data.get("production"):
        raise ValueError("film_project_receipt")
    return data["production"]


def checked_input(state, project, attempt, digest, import_status):
    frame = state["shot"]["frame"]
    spec = state["request"]
    refs = {"images": [dict(artifact_id=frame["artifact_id"], purpose="first frame")]}
    if (state.get("phase") != "approved" or state["attempt"] != attempt or
            state["input_digest"] != digest or not state.get("approval") or
            state["shot"]["schema_version"] != "vf.shot.nature/1"):
        raise ValueError("shot_preview_changed")
    # Pre-duration approved shots were all six seconds. Never reinterpret them
    # using the duration of a new draft or an untrusted provider override.
    shot = state["shot"]
    duration = shot.get("duration_seconds", 6)
    if type(duration) is not int or not 4 <= duration <= 15:
        raise ValueError("shot_preview_changed")
    cursor = 0
    if not 1 <= len(shot["beats"]) <= 6:
        raise ValueError("shot_preview_changed")
    for index, beat in enumerate(shot["beats"], 1):
        if (beat.get("id") != f"B{index}" or type(beat.get("start")) is not int
                or type(beat.get("end")) is not int or beat["start"] != cursor or beat["end"] <= cursor):
            raise ValueError("shot_preview_changed")
        cursor = beat["end"]
    if cursor != 24 * duration or type(spec.get("duration_seconds")) is not int:
        raise ValueError("shot_preview_changed")
    expected = {**FIXED, "duration_seconds": duration, "project_id": project, "idempotency_key": "film-" + state["draft_id"],
                "references": refs, "prompt": "<Picture 1> " + " ".join(
                    [state["shot"]["composition"], state["shot"]["movement"]] +
                    [b["action"] for b in state["shot"]["beats"]])}
    if spec != expected:
        raise ValueError("shot_preview_changed")
    want = dict(project_id=project, status="committed",
                source_verification="station_artifact", image_task_id=frame["image_task_id"],
                source_content_ref=frame["content_ref"], sha256=frame["sha256"])
    fixed = frame["artifact_id"].startswith("vfa1_")
    if fixed:
        if frame.get("import_id") or frame["artifact_id"] != "vfa1_" + frame["content_ref"]["version_id"]:
            raise ValueError("image_source_mismatch")
        want["artifact_id"] = frame["artifact_id"]
    else:
        want["import_id"] = frame["import_id"]
    asset = import_status.get("artifact", {})
    if (any(import_status.get(k) != v for k, v in want.items()) or asset.get("sha256") != frame["sha256"]
            or not re.fullmatch("art_[a-f0-9]{32}", asset.get("artifact_id") or "")
            or not fixed and asset.get("artifact_id") != frame["artifact_id"]):
        raise ValueError("image_source_mismatch")
    # Keep the approved request immutable. Only the provider sees a local binding.
    if fixed:
        expected["references"] = {"images": [dict(artifact_id=asset["artifact_id"], purpose="first frame")]}
    return expected


def check_preflight(spec, result):
    actual = result.structured_content or {}
    mapping = actual.get("reference_mapping") or []
    output = actual.get("resolved_output") or {}
    expected = output_spec(spec["aspect_ratio"], spec["duration_seconds"])
    if (not isinstance(output, dict) or output.get("frames") != expected["frames"]
            or output.get("requested_seconds", spec["duration_seconds"]) != spec["duration_seconds"]
            or output.get("fps", 24) != 24):
        raise ValueError("shot_preview_changed")
    if (result.is_error or actual.get("status") != "validated" or actual.get("prompt") != spec["prompt"]
            or not actual.get("input_digest") or actual.get("image_guidance") != "first_frame"
            or actual.get("operator_app_id") != operator_forward.ENGINE_CLUSTER
            or len(mapping) != 1 or mapping[0].get("tag") != "<Picture 1>"
            or mapping[0].get("artifact_id") != spec["references"]["images"][0]["artifact_id"]):
        raise ValueError("shot_preview_changed")
    return {k: actual[k] for k in ("input_digest", "reference_mapping", "resolved_output", "prompt")}


@contextmanager
def ledger(store):
    # This lives on the same persistent volume as the native media. No secrets are persisted.
    with closing(sqlite3.connect(store.root / ".film-receipts.db", timeout=10)) as db:
        db.row_factory = sqlite3.Row
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS film (
                attempt TEXT PRIMARY KEY, project TEXT NOT NULL, owner TEXT NOT NULL, org TEXT NOT NULL,
                draft TEXT NOT NULL, digest TEXT NOT NULL, native TEXT NOT NULL, first_image TEXT NOT NULL,
                submit_id TEXT NOT NULL, write_id TEXT NOT NULL, finish_id TEXT NOT NULL,
                task TEXT, phase TEXT NOT NULL, retry_after REAL NOT NULL DEFAULT 0, detail TEXT)""")
            yield db


def start(executor, preflight, project, attempt, digest, action, native=""):
    if not UUID7.fullmatch(project) or not UUID7.fullmatch(attempt) or action not in {"preflight", "submit", "status"}:
        raise ValueError("invalid_request")
    actor = authorize(executor.client, project)
    state = project_call(executor.client, "production_resolve", project, actor, attempt=attempt)
    if state.get("input_digest") != digest:
        raise ValueError("shot_preview_changed")
    with ledger(executor.artifacts) as db:
        prior = db.execute("SELECT * FROM film WHERE attempt=?", (attempt,)).fetchone()
    if prior:
        if (prior["owner"], prior["org"], prior["project"], prior["digest"]) != (
                actor["user_id"], actor["organization_id"], project, digest):
            raise PermissionError("project_access_denied")
    if state["phase"] == "archived":
        ref = state.get("media")
        if (not isinstance(ref, dict) or not state.get("task_id") or not state.get("file_id")
                or not all(isinstance(ref.get(k), str) and UUID7.fullmatch(ref[k])
                           for k in ("store_id", "artifact_id", "version_id"))
                or prior and prior["task"] != state["task_id"]):
            raise ValueError("film_readback_failed")
        return dict(status="archived", task_id=state["task_id"], project_phase="archived",
                    attempt=attempt, artifact_id="vfa1_" + ref["version_id"], file_id=state["file_id"])
    if prior:
        return dict(status=prior["phase"], task_id=prior["task"], project_phase=state["phase"],
                    detail=prior["detail"], attempt=attempt)
    if action == "status":
        return dict(status=state["phase"], task_id=state.get("task_id"), attempt=attempt)
    frame = state["shot"]["frame"]
    fixed = frame["artifact_id"].startswith("vfa1_")
    if fixed:
        if state["phase"] != "approved" or state["attempt"] != attempt or not state.get("approval"):
            raise ValueError("shot_preview_changed")
        imports = image_source.import_station(
            executor, authorize, project_id=project, image_task_id=frame["image_task_id"],
            artifact_id=frame["artifact_id"], approved_frame=frame, purpose="reference",
            source_content_ref=None, filename=None, size=None, sha256=None,
            idempotency_key="film-frame-" + attempt)
    else:
        imports = executor.imports.status(project_id=project, import_id=frame["import_id"],
                                          authorize_image=lambda: authorize(executor.client, project))
    spec = checked_input(state, project, attempt, digest, imports)
    payload = {k: v for k, v in spec.items() if k != "idempotency_key"}
    receipt = check_preflight(spec, preflight(**payload))
    if fixed:
        receipt["reference_mapping"] = [dict(tag="<Picture 1>", artifact_id=frame["artifact_id"])]
    if action == "preflight":
        return dict(status="validated", approved_digest=digest, attempt=attempt, **receipt)
    if native != receipt["input_digest"]:
        raise ValueError("shot_preview_changed")
    if project_call(executor.client, "production_resolve", project, actor, attempt=attempt) != state:
        raise ValueError("shot_preview_changed")
    # Reserve before calling the operator. A transport timeout is *not* permission to generate again.
    with ledger(executor.artifacts) as db:
        inserted = db.execute("""INSERT OR IGNORE INTO film
           (attempt,project,owner,org,draft,digest,native,first_image,submit_id,write_id,finish_id,phase)
           VALUES(?,?,?,?,?,?,?,?,?,?,?, 'acceptance_unknown')""",
           (attempt, project, actor["user_id"], actor["organization_id"], state["draft_id"], digest, native,
            spec["references"]["images"][0]["artifact_id"], uuid7(), uuid7(), uuid7())).rowcount
    if not inserted:
        return dict(status="check_original", attempt=attempt)
    args = {k: spec[k] for k in ("prompt", "route", "duration_seconds", "aspect_ratio", "references",
                                    "quality_profile", "image_guidance")}
    reply = operator_forward.forward("video.create", args, project_id=project, idempotency_key=spec["idempotency_key"])
    task = reply.get("task_id", "")
    if (not isinstance(task, str) or not re.fullmatch(r"vec-[a-zA-Z0-9_-]{1,60}", task)
            or reply.get("project_id") != project or reply.get("request_id") != spec["idempotency_key"]):
        return dict(status="acceptance_unknown", attempt=attempt)
    with ledger(executor.artifacts) as db:
        db.execute("UPDATE film SET task=?,phase='accepted' WHERE attempt=?", (task, attempt))
    return dict(status="accepted", task_id=task, attempt=attempt, automatic_collection=True)


def validate_task(job, result):
    refs = result.get("reference_mapping", [])
    if (result.get("task_id") != job["task"] or result.get("project_id") != job["project"]
            or result.get("request_id") != "film-" + job["draft"] or result.get("route") != FIXED["route"]
            or result.get("image_guidance") != "first_frame" or len(refs) != 1
            or refs[0].get("artifact_id") != job["first_image"] or refs[0].get("tag") != "<Picture 1>"):
        raise ValueError("film_task_mismatch")


def collect(executor, job, actor):
    project = job["project"]
    authorize(executor.client, project, actor)
    result = operator_forward.status(job["task"], project_id=project)
    validate_task(job, result)

    def event(phase, operation, **extra):
        return project_call(executor.client, "production_event", project, actor, attempt=job["attempt"],
                            operation_id=operation, task_id=job["task"], phase=phase, **extra)
    if job["phase"] == "accepted":
        event("submitted", job["submit_id"])
        return "submitted"
    if result.get("status") in ("failed", "canceled", "cancelled"):
        event("failed", job["finish_id"])
        return "failed"
    if result.get("status") != "succeeded":
        return "submitted"
    record = h3_history.get(executor.tasks, job["task"], read_client=executor.client)
    if executor.tasks.is_record_nsfw(record):
        raise PermissionError("project_access_denied")
    media = film_archive.project_receipt(executor.artifacts, actor, job, result, record)
    authorize(executor.client, project, actor)
    saved = event("archived", job["finish_id"], **media)
    if not saved.get("file_id") or saved.get("media") != media["media"]:
        raise ValueError("film_readback_failed")
    return "archived"


def sync(executor):
    with ledger(executor.artifacts) as db:
        jobs = db.execute("""SELECT * FROM film WHERE phase IN ('accepted','submitted') AND retry_after<=?
                             ORDER BY retry_after LIMIT 8""", (time.time(),)).fetchall()
    for job in jobs:
        actor = {"organization_id": job["org"], "user_id": job["owner"]}
        token = CALLER.set(actor)
        try:
            phase, detail = collect(executor, job, actor), None
        except Exception as exc:
            detail = type(exc).__name__
            phase = job["phase"]
            LOG.warning("Film receipt deferred for %s (%s)", job["task"], detail)
        finally:
            CALLER.reset(token)
        with ledger(executor.artifacts) as db:
            db.execute("""UPDATE film SET phase=?,detail=?,retry_after=? WHERE attempt=? AND phase=?""",
                       (phase, detail, time.time() + (45 if detail else 4), job["attempt"], job["phase"]))
