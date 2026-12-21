"""Explicit local derivatives. Only the authenticated order grants access."""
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


def correct(adapter, task_id, body):
    from .generation_orders import event, replayed, snapshot
    op, method = body.get("operation_id"), body.get("method")
    if (set(body) != {"operation_id", "method", "source_sha256"} or method not in ("pad", "stretch")
            or not isinstance(op, str) or not re.fullmatch("[0-9a-f]{32}", op)):
        raise ValueError("invalid_correction")
    tasks = adapter.executor.tasks
    with tasks.task_lock(task_id):
        record = tasks.get(task_id)
        source = adapter.content_path(record, original=True)
        sha = record.media["sha256"]
        if body["source_sha256"] != sha or fingerprint(source) != sha:
            raise TaskConflict("source_changed")
        if replayed(record, op, "correction"):
            prior = next(e for e in record.order_events if e.get("operation_id") == op)
            if prior["method"] != method:
                raise TaskConflict("operation_conflict")
            return snapshot(record)
        width = target_width(record)
        if not width or snapshot(record)["correction"]:
            raise TaskConflict("correction_unavailable")
        with tempfile.TemporaryDirectory(dir=tasks.root) as d:
            from pathlib import Path
            tmp = Path(d) / "corrected.mp4"
            transcode(source, tmp, record, method, width)
            digest = fingerprint(tmp)
            dest = corrected_path(tasks, record, digest)
            if dest.is_symlink() or (dest.exists() and fingerprint(dest) != digest):
                raise TaskConflict("version_conflict")
            if not dest.exists():
                os.replace(tmp, dest)
        receipt = event("correction", operation_id=op, source_sha256=sha, sha256=digest, method=method,
                        width=width, height=record.media["height"], validation="passed", rule="video-v1")
        return snapshot(tasks.update(record, order_events=[*record.order_events, receipt]))


def read_chunk(adapter, record, body, reader):
    from .generation_orders import snapshot
    index = body.get("index")
    if (type(index) is not int or index < 0 or set(body) != {"index", "version", "sha256"}
            or body["version"] not in ("original", "corrected")):
        raise ValueError("invalid_chunk")
    path = adapter.content_path(record, original=True)
    digest = record.media["sha256"]
    if body["version"] == "corrected":
        correction = snapshot(record)["correction"]
        if not correction:
            raise ValueError("version_missing")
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
