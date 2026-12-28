"""On-demand, read-only evidence for one existing, fixed H3 result."""
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory

from . import delivery, film_archive, h3_history, image_source
from .artifact_output import uuid7
from .generation_route import MODERN_H3_SERVICES
from .imports import UUID7


def _positive(value, cast):
    n = cast(value)
    if not math.isfinite(n) or n <= 0:
        raise ValueError("inspection_decode_failed")
    return n


def _probe(path):
    # -count_frames decodes the streams, rather than assuming packet counts or
    # trusting container declarations. ffprobe can log errors and still exit 0.
    try:
        result = subprocess.run([
            "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", "mov",
            "-threads", "1", "-err_detect", "explode", "-count_frames", "-show_entries",
            "format=duration:stream=index,codec_type,codec_name,width,height,avg_frame_rate,"
            "nb_read_frames,duration,channels,sample_rate:stream_disposition=attached_pic:stream_side_data=rotation",
            "-of", "json", str(path)
        ], check=True, capture_output=True, timeout=90)
        if result.stderr.strip():
            raise ValueError("inspection_decode_failed")
        data = json.loads(result.stdout)
        videos = [s for s in data["streams"] if s["codec_type"] == "video"
                  and not s.get("disposition", {}).get("attached_pic")]
        if len(videos) != 1:
            raise ValueError("inspection_decode_failed")
        video = videos[0]
        rotation = int(next((x["rotation"] for x in video.get("side_data_list", []) if "rotation" in x), 0))
        width, height = (_positive(video[k], int) for k in ("width", "height"))
        if rotation % 90:
            raise ValueError("inspection_decode_failed")
        if rotation % 180:
            width, height = height, width
        audio = [dict(index=s["index"], codec=s["codec_name"], channels=_positive(s["channels"], int),
                      sample_rate=_positive(s["sample_rate"], int), decoded_frames=_positive(s["nb_read_frames"], int))
                 for s in data["streams"] if s["codec_type"] == "audio"]
        # Decode the selected stream and all audio to a null sink. Do not require
        # an audio stream here: its absence is itself evidence for the reviewer.
        decoded = subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file",
            "-threads", "1", "-f", "mov", "-i", str(path), "-map", f"0:{int(video['index'])}",
            "-map", "0:a?", "-f", "null", "-"
        ], check=True, capture_output=True, timeout=180)
        if decoded.stderr.strip():
            raise ValueError("inspection_decode_failed")
        rate = _positive(video["avg_frame_rate"], Fraction)
        facts = dict(duration_seconds=_positive(data["format"]["duration"], float),
                     width=width, height=height, video_codec=video["codec_name"], fps=float(rate),
                     avg_frame_rate=str(rate), frames=_positive(video["nb_read_frames"], int),
                     decoded=True, complete_decode_verified=True, has_audio=bool(audio), audio_streams=audio)
        if "duration" in video:
            facts["video_duration_seconds"] = _positive(video["duration"], float)
        for stream, info in zip((s for s in data["streams"] if s["codec_type"] == "audio"), audio):
            if "duration" in stream:
                info["duration_seconds"] = _positive(stream["duration"], float)
        return facts
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("inspection_unavailable") from exc
    except (subprocess.CalledProcessError, KeyError, AttributeError, ValueError, TypeError,
            OverflowError, ZeroDivisionError) as exc:
        raise ValueError("inspection_decode_failed") from exc


def invalid_target(project_id, task_id, artifact_id):
    if not UUID7.fullmatch(project_id):
        return "project_id"
    if not h3_history._ID.fullmatch(task_id):
        return "task_id"
    if not artifact_id.startswith("vfa1_") or not UUID7.fullmatch(artifact_id[5:]):
        return "artifact_id"
    return None


def inspect(executor, restricted, project_id, task_id, artifact_id):
    if invalid_target(project_id, task_id, artifact_id):
        raise ValueError("invalid_request")
    actor = delivery.authorize(executor.client, project_id, require_write=False)
    record = h3_history.get(executor.tasks, task_id, read_client=executor.client, processing=True)
    if record.project_id != project_id or record.service not in MODERN_H3_SERVICES:
        raise ValueError("inspection_mismatch")
    state = record.provider_state or {}
    if state.get("postprocessed") and not state.get("archive_stage"):
        raise ValueError("inspection_mismatch")
    try:
        receipt = film_archive._shot_result(executor, task_id, record, restricted,
                                            stage=state.get("archive_stage") or "generation", read_only=True)
        if receipt["artifact_id"] != artifact_id:
            raise ValueError("inspection_mismatch")
        media = receipt["media"]
        endpoint = os.environ["VIDEO_ARTIFACT_SERVICE_URL"].rstrip("/") + "/v2/artifacts/media/" + artifact_id
        headers = {"Authorization": "Bearer " + os.environ["VIDEO_ARTIFACT_SERVICE_TOKEN"],
                   "X-User-Id": actor["user_id"], "X-Organization-Id": actor["organization_id"],
                   "X-Request-Id": uuid7(), "X-Project-Id": project_id, "Accept-Encoding": "identity"}
        with TemporaryDirectory(dir=executor.artifacts.root) as work:
            path = Path(work) / "result.mp4"
            with image_source._client() as client, path.open("xb") as stream:
                image_source._download(client, endpoint, {}, headers, stream, media["size"], media["sha256"])
            facts = _probe(path)
        if delivery.authorize(executor.client, project_id, require_write=False) != actor or restricted(record):
            raise PermissionError("project_access_denied")
        return dict(project_id=project_id, task_id=task_id, artifact_id=artifact_id, status="inspected",
                    media=dict(media, **facts), scope="technical_only")
    except ValueError as exc:
        if str(exc) == "image_source_unavailable":
            raise ValueError("inspection_unavailable") from exc
        if str(exc) in ("image_source_mismatch", "film_result_mismatch"):
            raise ValueError("inspection_mismatch") from exc
        raise
    except PermissionError:
        raise
    except (KeyError, OSError, sqlite3.Error) as exc:
        raise ValueError("inspection_unavailable") from exc
