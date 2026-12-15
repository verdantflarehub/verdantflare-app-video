"""Single-lease continuation experiment. No external job IDs or persistent sessions."""
import json
from pathlib import Path
import re
import subprocess
import time
from tempfile import TemporaryDirectory

from . import omni
from .errors import RuntimeErrorCode


def _check(response):
    if response.status_code not in (200, 201, 202):
        raise RuntimeErrorCode(f"omni_http_{response.status_code}")


def _completed(client, data, uploads):
    response = client.post("/v1/videos", data=data, files=uploads)
    _check(response)
    job = response.json()
    key = job.get("id")
    if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,160}", key):
        raise RuntimeErrorCode("omni_invalid_job_id")
    deadline = time.monotonic() + 7200
    while job.get("status") != "completed":
        if job.get("status") not in ("queued", "in_progress", "running", "pending"):
            raise RuntimeErrorCode("omni_job_failed")
        if time.monotonic() >= deadline:
            raise RuntimeErrorCode("omni_job_timeout")
        time.sleep(2)
        response = client.get(f"/v1/videos/{key}", timeout=30)
        _check(response)
        job = response.json()
        if job.get("id") != key:
            raise RuntimeErrorCode("omni_job_mismatch")
    return key


def run_chain(requests, files, directory):
    """Use one freshly started server, preserving every verified segment on failure."""
    if not 2 <= len(requests) <= 6 or not files["images"]:
        raise RuntimeErrorCode("invalid_continuation_chain")
    geo = omni.canvas(requests[0], files)
    for req in requests:
        if (req.keys() & {"continue_from", "long_video", "keep_for_continuation"}
                or req.get("image_guides") or req.get("image_guidance") == "first_frame"
                or req.get("audio_guidance") == "timeline" or omni.canvas(req, files) != geo):
            raise RuntimeErrorCode("invalid_continuation_request")
        omni.resolve_timing(req["seconds"])
    directory.mkdir(exist_ok=False)
    records = []
    with omni.service() as client:
        for i, req in enumerate(requests):
            parent = records[-1]["id"] if records else None
            with omni.multipart(req, files, geo) as (data, uploads):
                if parent:
                    data["extra_params"] = json.dumps(dict(json.loads(data["extra_params"]),
                                                          continue_from=parent, continue_overlap_frames=22))
                key = _completed(client, data, uploads)
            if any(key == record["id"] for record in records):
                raise RuntimeErrorCode("omni_repeated_job_id")
            frames = int(data["num_frames"])
            with TemporaryDirectory(dir=directory) as temp:
                path = Path(temp) / "segment.mp4"
                with client.stream("GET", f"/v1/videos/{key}/content") as response:
                    _check(response)
                    with path.open("xb") as fp:
                        for chunk in response.iter_bytes(1024 * 1024):
                            if fp.tell() + len(chunk) > 1024**3:
                                raise RuntimeErrorCode("omni_output_too_large")
                            fp.write(chunk)
                media = omni.output_info(path, geo, frames - 5 if parent else frames)
                path.rename(directory / f"{i}.mp4")
            records.append(dict(id=key, continue_from=parent, requested_frames=frames, media=media))
            with (directory / f"{i}.json").open("x", encoding="utf8") as fp:
                json.dump(records[-1], fp)
    return records


def run(request, files, output, stage):
    started = time.monotonic()
    part = dict(request, seconds=5, target=dict(request["target"], duration_seconds=5))
    prompt = part.pop("continuation_prompt")
    directory = output.parent / "segments"
    stage("sampling")
    segments = run_chain([part, dict(part, prompt=prompt)], files, directory)
    stage("encoding")
    geo = omni.canvas(request, files)
    timing = omni.resolve_timing(request["seconds"])
    for seg in segments:
        media = seg["media"]
        if abs(media["audio_duration_seconds"] - media["frames"] / 24) > 1 / 24:
            raise RuntimeErrorCode("omni_segment_av_drift")
    with TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / "joined.mp4"
        graph = ("[0:v][1:v]concat=n=2:v=1:a=0[v];"
                 "[0:a]atrim=duration=5.166667[a0];[1:a]atrim=duration=4.958333[a1];"
                 "[a0][a1]concat=n=2:v=0:a=1[a]")
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-xerror",
                        "-i", str(directory / "0.mp4"), "-i", str(directory / "1.mp4"),
                        "-filter_complex", graph, "-map", "[v]", "-map", "[a]",
                        "-c:v", "libx264", "-crf", "15", "-preset", "fast",
                        "-c:a", "aac", "-b:a", "192k", str(path)], check=True, timeout=300)
        media = omni.output_info(path, geo, timing["frames"])
        if abs(media["audio_duration_seconds"] - media["video_duration_seconds"]) > 1 / 24:
            raise RuntimeErrorCode("omni_join_av_drift")
        path.replace(output)
    return dict(content_sha256=media["sha256"], media=media, model=omni.MODEL, lora=None,
                runtime_metrics=dict(backend="vllm-omni", quality_profile="fasth3-nvfp4",
                                     resolved_output={**geo, **timing}, nfe=8, segments=segments,
                                     seed=request.get("seed", 7), sequence_frames=media["frames"],
                                     runtime_total_seconds=time.monotonic() - started))
