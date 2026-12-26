"""SeedVR2 binds an authorized fixed input. Only the runtime sees the cache ID."""
import json
import sqlite3
import subprocess
from fractions import Fraction

from .artifacts import ArtifactError, require_project_id
from .delivery import authorize
from .film_archive import _shot_result, h3_receipt
from .lipsync_fixed import check_ratings
from .tela_inputs import resolve


def _source_geometry(path, target):
    # Admission checks the container and stream geometry. The runtime checks
    # every frame timestamp and owns the GPU capacity decision.
    try:
        proc = subprocess.run(["ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe", "-f", "mov",
                               "-show_streams", "-of", "json", str(path)], capture_output=True, check=True, timeout=30)
        streams = json.loads(proc.stdout)["streams"]
        video, = (s for s in streams if s["codec_type"] == "video")
        audio = [s for s in streams if s["codec_type"] == "audio"]
        w, h = video["width"], video["height"]
        if (len(audio) > 1 or not 0 < Fraction(video["avg_frame_rate"]) <= 120
                or not 0 < w <= 4096 or not 0 < h <= 2048 or w % 2 or h % 2
                or video.get("pix_fmt") not in ("yuv420p", "yuvj420p")
                or video.get("color_transfer") not in (None, "unknown", "bt709")
                or video.get("sample_aspect_ratio") not in (None, "N/A", "1:1")
                or any(s.get("rotation", 0) for s in video.get("side_data_list", []))):
            raise ValueError("invalid_source_media")
    except (ValueError, TypeError, KeyError, ZeroDivisionError, OSError, subprocess.SubprocessError) as exc:
        raise ValueError("invalid_source_media") from exc
    tw, th = target["target_width"], target["target_height"]
    if tw < w or th < h or tw * h != th * w:
        raise ValueError("invalid_target_geometry")
    return {"width": w, "height": h, "frame_rate": video["avg_frame_rate"]}


def _bind(executor, project, fixed, target):
    project = require_project_id(project)
    actor = authorize(executor.client, project)
    from .server import _active_ratings
    versions = []
    native = resolve(executor.artifacts, actor, project, {"source": fixed}, resolved_versions=versions)["source"]
    check_ratings(_active_ratings(), versions)
    store = executor.artifacts
    source = _source_geometry(store.content_path(store.get(native, project)), target)
    if authorize(executor.client, project) != actor:
        raise PermissionError("project_access_denied")
    return native, actor, source


def preflight(executor, args):
    if set(args) - {"project_id", "route", "operation", "mode", "source_artifact_id", "target_width",
                    "target_height", "quality_mode", "backend", "seed"} or any(
            args[k] != "sr" for k in ("route", "operation", "mode") if k in args):
        raise ValueError("invalid_sr_request")
    options = {k: args[k] for k in ("target_width", "target_height", "quality_mode", "backend", "seed") if k in args}
    target = executor.processing["sr"].validate_parameters(options)
    project, fixed = args["project_id"], args["source_artifact_id"]
    if not isinstance(project, str) or not isinstance(fixed, str):
        raise ValueError("invalid_sr_request")
    _, _, source = _bind(executor, project, fixed, target)
    return dict(route="sr", project_id=project, source_artifact_id=fixed, source_media=source,
                parameters=target, gpu_verified=False)


def generate(executor, project, key, fixed, **options):
    target = executor.processing["sr"].validate_parameters(options)
    native, actor, _ = _bind(executor, project, fixed, target)
    return executor.processing["sr"].generate(project_id=project, idempotency_key=key,
        source_artifact_id=native, _sr_binding=(fixed, actor), **target)


def recheck_source(executor, record):
    """Check the saved submitter before dispatch, including a queued retry."""
    from .server import _active_ratings
    state = record.provider_state or {}
    actor = authorize(executor.client, record.project_id, authority=record.authority)
    if not record.authority or actor != record.authority or state.get("archive_on_result") is not True:
        raise PermissionError("project_access_denied")
    versions = []
    resolve(executor.artifacts, actor, record.project_id, state["fixed_inputs"],
            admitted={"source": record.request["source_artifact_id"]}, resolved_versions=versions)
    check_ratings(_active_ratings(), versions)
    if (len(versions) != 1 or versions[0]["sha256"] != record.request.get("source_sha256")
            or versions[0]["sha256"] != state.get("source_sha256")):
        raise ValueError("film_source_mismatch")


def checked_task(executor, task, restricted):
    record = executor.tasks.get(task)
    if record.service != "sr" or restricted(record):
        raise ValueError("task_not_found")
    actor = authorize(executor.client, record.project_id, require_write=False)
    owner = record.authority or {}
    if any(actor[k] != owner.get(k) for k in ("user_id", "organization_id")):
        raise PermissionError("project_access_denied")
    return record


def result(executor, task, restricted, *, preview=False):
    try:
        with executor.tasks.task_lock(task, purpose="archive"):
            record = checked_task(executor, task, restricted)
            state = record.provider_state or {}
            if (state.get("archive_on_result") is not True or state.get("archive_stage") != "sr" or not state.get("fixed_inputs")
                    or state.get("fixed_media_id") or state.get("source_sha256") != record.request.get("source_sha256")):
                raise ValueError("result_not_ready")
            record = executor.processing["sr"].result(task)
            media = record.media or {}
            if (restricted(record) or media.get("input_sha256") != state["source_sha256"]
                    or not record.artifact_id or not media.get("preview_artifact_id")
                    or record.artifact_id == media["preview_artifact_id"]):
                raise ValueError("film_media_mismatch")
            native = media["preview_artifact_id"] if preview else record.artifact_id
            digest = media["preview_sha256" if preview else "output_sha256"]
            # Once committed, the verified receipt survives eviction of the local file.
            key = task + ("#comparison" if preview else "")
            row = h3_receipt(executor.artifacts, record.authority["organization_id"], record.project_id, key)
            size = row["size"] if row else executor.artifacts.get(native, record.project_id).size
            selected = record.model_copy(update=dict(artifact_id=native, media=dict(sha256=digest, size=size)))
            out = _shot_result(executor, task, selected, restricted, stage="sr_preview" if preview else "sr")
            checked_task(executor, task, restricted)
            return out
    except PermissionError:
        raise
    except (sqlite3.Error, subprocess.SubprocessError, ArtifactError, KeyError, OSError) as exc:
        raise ValueError("result_not_ready") from exc
