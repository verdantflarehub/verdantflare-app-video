"""Explicit local derivatives. Only the authenticated order grants access."""
from contextlib import contextmanager
from pathlib import Path
import base64
import hashlib
import json
import os
import re
import subprocess
import tempfile
from fractions import Fraction

from .tasks import TaskConflict


def target_width(record):
    m = record.media or {}
    try:
        width, height = m["width"], m["height"]
        target = round(height * Fraction(record.request["aspect_ratio"].replace(":", "/")))
        if (m.get("validation") == "mismatch" and m.get("integrity") == "passed"
                and width < target <= min(width + 128, 8192) and 0 < height <= 8192
                and not (target % 2 or height % 2) and m.get("duration_ms", 0) <= 120000):
            return target
    except (KeyError, TypeError, ValueError, AttributeError, ZeroDivisionError):
        pass
    return None


def fingerprint(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("version_missing")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def corrected_path(tasks, record, digest):
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid_version")
    return tasks.root / (record.video_task_id + "." + digest + ".corrected.mp4")


def transcode(source, dst, record, method, width):
    from .generation_orders import specifications_match
    height = record.media["height"]
    expression = (f"pad={width}:{height}:(ow-iw)/2:0:black" if method == "pad"
                  else f"scale={width}:{height}:flags=lanczos")
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y", "-protocol_whitelist", "file",
                        "-f", "mov", "-i", str(source), "-map", "0:v:0", "-map", "0:a?", "-map_metadata", "-1",
                        "-vf", expression + ",setsar=1", "-c:v", "libx264", "-threads", "2",
                        "-pix_fmt", "yuv420p", "-crf", "17", "-c:a", "copy", "-movflags", "+faststart",
                        str(dst)], timeout=100, check=True, capture_output=True)
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                "-show_entries", "stream=width,height,avg_frame_rate,duration", "-of", "json",
                                str(dst)], timeout=10, check=True, capture_output=True)
        stream = json.loads(probe.stdout)["streams"][0]
        media = dict(record.media, width=stream["width"], height=stream["height"],
                     duration_ms=round(float(stream["duration"]) * 1000),
                     frame_rate=float(Fraction(stream["avg_frame_rate"])))
        if (media["width"], media["height"]) != (width, height) or not specifications_match(record, media):
            raise ValueError("corrected_spec_mismatch")
    except (OSError, subprocess.SubprocessError, IndexError, KeyError, ZeroDivisionError) as exc:
        raise ValueError("correction_failed") from exc


def order_receipt(adapter, record, role):
    """A private download never promotes a rejected original to final output."""
    from .artifact_output import source, validate_media
    from .generation_orders import snapshot
    from .imports import UUID7
    fixed = adapter.verified_version(record, original=True)
    media = record.media
    origin = source(record)
    if role == "corrected":
        media = snapshot(record)["correction"]
        if not media or media.get("validation") != "passed":
            raise ValueError("missing_correction")
        fixed = media.get("artifact_id")
        origin = dict(kind="task_output", service_id="video", project_id=record.project_id, run_id=record.order_id)
    elif role != "original":
        raise ValueError("invalid_role")
    validate_media(media)
    if not isinstance(fixed, str) or not fixed.startswith("vfa1_") or not UUID7.fullmatch(fixed[5:]):
        raise ValueError("missing_version")
    return dict(task_id=record.video_task_id, project_id=record.project_id, artifact_id=fixed,
                source=origin, sha256=media["sha256"], size=media["size"])


def _fetch_original(record, fixed, path, actor):
    from .artifact_output import uuid7
    from .image_source import _client, _download
    url = os.environ["VIDEO_ARTIFACT_SERVICE_URL"].rstrip("/") + "/v2/artifacts/media/" + fixed
    headers = {"Authorization": "Bearer " + os.environ["VIDEO_ARTIFACT_SERVICE_TOKEN"],
               "X-Organization-Id": actor["organization_id"], "X-User-Id": actor["user_id"],
               "X-Request-Id": uuid7(), "X-Project-Id": record.project_id, "Accept-Encoding": "identity"}
    with _client() as client, path.open("xb") as stream:
        _download(client, url, {}, headers, stream, record.media["size"], record.media["sha256"])


@contextmanager
def verified_input(adapter, record, *, original):
    """Use the same caller for metadata and bytes. Never repair historical files."""
    from .artifact_output import validate_media
    try:
        local = adapter.content_path(record, original=original)
    except ValueError as exc:
        if str(exc) != "media_integrity_failed":
            raise
    else:
        yield local
        return
    validate_media(record.media)
    fixed = adapter.verified_version(record, original=original)
    actor = adapter.authorize_record(record)
    with tempfile.TemporaryDirectory(dir=adapter.executor.tasks.root) as d:
        path = Path(d) / "verified.mp4"
        _fetch_original(record, fixed, path, actor)
        if adapter.verified_version(record, original=original) != fixed:
            raise PermissionError("version_changed")
        yield path


def _render(tasks, record, fixed, method, width, expected=None):
    with tempfile.TemporaryDirectory(dir=tasks.root) as d:
        source = Path(d) / "original.mp4"
        _fetch_original(record, fixed, source, record.authority)
        tmp = Path(d) / "corrected.mp4"
        transcode(source, tmp, record, method, width)
        digest = fingerprint(tmp)
        if expected and digest != expected:
            raise TaskConflict("correction_changed")
        dest = corrected_path(tasks, record, digest)
        if dest.is_symlink() or (dest.exists() and fingerprint(dest) != digest):
            raise TaskConflict("version_conflict")
        if not dest.exists():
            os.replace(tmp, dest)
        return digest, dest.stat().st_size


def correct(adapter, task_id, body):
    from .artifact_output import uuid7, validate_media
    from .film_archive import upload
    from .generation_orders import event, replayed, snapshot
    from .image_source import _client
    op, method = body.get("operation_id"), body.get("method")
    if (set(body) != {"operation_id", "method", "source_sha256"} or method not in ("pad", "stretch")
            or not isinstance(op, str) or not re.fullmatch("[0-9a-f]{32}", op)):
        raise ValueError("invalid_correction")
    tasks = adapter.executor.tasks
    with tasks.task_lock(task_id):
        record = tasks.get(task_id)
        original = order_receipt(adapter, record, "original")
        sha = original["sha256"]
        if body["source_sha256"] != sha:
            raise TaskConflict("source_changed")
        if replayed(record, op, "correction"):
            prior = next(e for e in record.order_events if e.get("operation_id") == op)
            if prior["method"] != method or prior["source_sha256"] != sha:
                raise TaskConflict("operation_conflict")
            return snapshot(record)
        width = target_width(record)
        if not width or snapshot(record)["correction"]:
            raise TaskConflict("correction_unavailable")
        state = dict(record.provider_state or {})
        pending = state.get("pending_correction")
        if not pending:
            digest, size = _render(tasks, record, original["artifact_id"], method, width)
            pending = dict(source_sha256=sha, method=method, width=width, height=record.media["height"],
                           write_id=uuid7(), sha256=digest, size=size, operation_id=op)
            validate_media(pending)
            state["pending_correction"] = pending
            record = tasks.update(record, provider_state=state)
        elif pending["source_sha256"] != sha or pending["method"] != method or pending["width"] != width:
            raise TaskConflict("pending_correction_conflict")

        def verified_path():
            path = corrected_path(tasks, record, pending["sha256"])
            if not path.exists():
                _render(tasks, record, original["artifact_id"], method, width, pending["sha256"])
            if fingerprint(path) != pending["sha256"] or path.stat().st_size != pending["size"]:
                raise TaskConflict("version_changed")
            return path

        row = dict(pending, task=record.order_id, project=record.project_id, output_id="1")
        with _client() as client:
            ref = upload(client, record.authority, row, verified_path)
        adapter.verified_version(record, original=True)
        state.pop("pending_correction")
        public = {k: v for k, v in pending.items() if k != "write_id"}
        receipt = event("correction", **public, artifact_id="vfa1_" + ref["version_id"],
                        validation="passed", rule="video-v1")
        return snapshot(tasks.update(record, provider_state=state, order_events=[*record.order_events, receipt]))


def read_legacy_correction(adapter, record, body, reader):
    from .generation_orders import snapshot
    index = body.get("index")
    correction = snapshot(record)["correction"]
    if (type(index) is not int or index < 0 or set(body) != {"index", "version", "sha256"}
            or body["version"] != "corrected" or not correction or "artifact_id" in correction):
        raise ValueError("invalid_chunk")
    adapter.verified_version(record, original=True)
    digest = correction["sha256"]
    path = corrected_path(adapter.executor.tasks, record, digest)
    if fingerprint(path) != digest:
        raise ValueError("version_changed")
    if body["sha256"] != digest:
        raise TaskConflict("version_changed")
    part = reader(path, index)
    if not part:
        raise ValueError("invalid_chunk")
    chunk, size, total = part
    return dict(data_b64=base64.b64encode(chunk).decode("ascii"), sha256=digest, size=size,
                total_chunks=total, chunk_index=index)
