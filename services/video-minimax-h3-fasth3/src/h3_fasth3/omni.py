"""Lease-local vLLM-Omni process and the FastH3 multipart contract."""
from collections import deque
from contextlib import contextmanager, ExitStack
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time

import httpx

from .contract import resolve_geometry, resolve_timing
from .errors import RuntimeErrorCode
from .image_guides import validate_guides

MODEL = "FastVideo/FastH3-Omni-NVFP4-QAD"


def probe(path, count=False):
    args = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json"]
    if count:
        args.append("-count_frames")
    return json.loads(subprocess.check_output([*args, str(path)], timeout=120))


def output_info(path, geometry, frames):
    data = probe(path, True)
    streams = {s["codec_type"]: s for s in data["streams"]}
    if "video" not in streams or "audio" not in streams:
        raise RuntimeErrorCode("omni_missing_stream")
    v, a = streams["video"], streams["audio"]
    if (v["width"], v["height"], int(v["nb_read_frames"]), Fraction(v["r_frame_rate"])) != (
            geometry["width"], geometry["height"], frames, 24):
        raise RuntimeErrorCode("omni_output_mismatch")
    if int(a.get("nb_read_frames", 0)) < 1:
        raise RuntimeErrorCode("omni_empty_audio")
    with path.open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    return dict(width=v["width"], height=v["height"], frames=frames, frame_rate=v["r_frame_rate"],
                duration_seconds=float(data["format"]["duration"]), video_codec=v["codec_name"],
                audio_codec=a["codec_name"], audio_sample_rate=int(a["sample_rate"]),
                video_duration_seconds=float(v["duration"]), audio_duration_seconds=float(a["duration"]),
                audio_channels=a["channels"], sha256=digest, bytes=path.stat().st_size)


def media_type(path, kind):
    with path.open("rb") as fp:
        header = fp.read(16)
    if kind == "images":
        if header.startswith(b"\x89PNG\r\n\x1a\n"):
            return "png", "image/png"
        if header.startswith(b"\xff\xd8"):
            return "jpg", "image/jpeg"
        if header[8:12] == b"WEBP":
            return "webp", "image/webp"
    elif kind == "videos" and header[4:8] == b"ftyp":
        return "mp4", "video/mp4"
    elif kind == "audios":
        if header[8:12] == b"WAVE":
            return "wav", "audio/wav"
        if header.startswith(b"fLaC"):
            return "flac", "audio/flac"
        if header.startswith(b"ID3") or header[:2] in (b"\xff\xfb", b"\xff\xf3"):
            return "mp3", "audio/mpeg"
    raise RuntimeErrorCode("unsupported_reference_media")


def canvas(request, files):
    ratio = request["target"]["aspect_ratio"]
    size = None
    if ratio == "adaptive":
        visual = (files["images"] or files["videos"])[0]
        v = next(s for s in probe(visual)["streams"] if s["codec_type"] == "video")
        size = v["width"], v["height"]
    return resolve_geometry(ratio, size)


def _verify_form(request, files, data, uploads):
    """Audit the opened files and the serialized manifest, before service startup."""
    expected = resolve_timing(request["seconds"])
    ratio = request.get("target", {}).get("aspect_ratio")
    if ratio and ratio != "adaptive":
        size = resolve_geometry(ratio)
        if data.get("size") != f"{size['width']}x{size['height']}":
            raise RuntimeErrorCode("shot_canvas_changed")
    if (data.get("prompt") != request["prompt"] or data.get("fps") != str(expected["fps"])
            or data.get("num_inference_steps") != "8"
            or data.get("num_frames") != str(expected["frames"])
            or data.get("seed") != str(request.get("seed", 7))):
        raise RuntimeErrorCode("shot_request_changed")
    audio = request.get("audio_guidance") == "timeline"
    ordinary = files["images"] + files["videos"] + ([] if audio else files["audios"])
    by_kind = [(name, Path(part[1].name)) for name, part in uploads]
    if by_kind[:len(ordinary)] != [("input_references", Path(p)) for p in ordinary]:
        raise RuntimeErrorCode("shot_references_changed")

    # Read back the actual upload indices. A repeated anchor must refer to the
    # same file slot even when ordinary and guide upload orders differ.
    anchors = request.get("image_guides") or []
    if request.get("image_guidance") == "first_frame":
        anchors = [{"image_index": 0, "frame_index": 0}]
    indices = list(dict.fromkeys(row["image_index"] for row in anchors))
    expected_files = [("guide_files", Path(files["images"][i])) for i in indices]
    if audio:
        expected_files.append(("guide_files", Path(files["audios"][0])))
    if by_kind[len(ordinary):] != expected_files:
        raise RuntimeErrorCode("shot_guide_files_changed")
    points = {row["frame_index"]: {"image": {"upload_index": indices.index(row["image_index"])}}
              for row in anchors}
    if audio:
        points.setdefault(0, {})["audio"] = {"upload_index": len(indices)}
    timeline = [dict(frame_index=f, **points[f]) for f in sorted(points)]
    try:
        actual = json.loads(data.get("timeline_guides", "[]"))
    except (TypeError, ValueError):
        raise RuntimeErrorCode("shot_timeline_changed") from None
    if (json.dumps(actual, sort_keys=True) != json.dumps(timeline, sort_keys=True)
            or (timeline and data.get("quality") != "lossless")):
        raise RuntimeErrorCode("shot_timeline_changed")


@contextmanager
def multipart(request, files, geometry):
    timing = resolve_timing(request["seconds"])
    w, h = geometry["width"], geometry["height"]
    data = dict(prompt=request["prompt"], size=f"{w}x{h}", fps="24",
                num_frames=str(timing["frames"]), seed=str(request.get("seed", 7)),
                num_inference_steps="8", guidance_scale="1", extra_params='{"task":"ref2va"}')
    guides = request.get("image_guides")
    validate_guides(guides, len(files["images"]), timing["frames"], request.get("image_guidance"))
    if request.get("image_guidance") == "first_frame":
        guides = [{"image_index": 0, "frame_index": 0}]
    with ExitStack() as stack:
        uploads = []
        def upload(key, path, kind):
            ext, mime = media_type(path, kind)
            file = stack.enter_context(path.open("rb"))
            uploads.append((key, (f"ref_{len(uploads)}.{ext}", file, mime)))

        for kind in ("images", "videos", "audios"):
            for path in files[kind]:
                if kind in ("videos", "audios") and float(probe(path)["format"]["duration"]) > 15:
                    raise RuntimeErrorCode("reference_duration_exceeded")
                if kind != "audios" or request.get("audio_guidance") != "timeline":
                    upload("input_references", path, kind)
        manifest, by_image = [], {}
        for guide in guides or []:
            idx = guide["image_index"]
            if idx not in by_image:
                path = files["images"][idx]
                stream = probe(path)["streams"][0]
                if (stream["width"], stream["height"]) != (w, h):
                    raise RuntimeErrorCode("image_guide_canvas_mismatch")
                by_image[idx] = len(by_image)
                upload("guide_files", path, "images")
            manifest.append(dict(frame_index=guide["frame_index"], image={"upload_index": by_image[idx]}))
        if request.get("audio_guidance") == "timeline":
            upload("guide_files", files["audios"][0], "audios")
            if not manifest or manifest[0]["frame_index"]:
                manifest.insert(0, {"frame_index": 0})
            manifest[0]["audio"] = {"upload_index": len(by_image)}
        if len(manifest) > 8:
            raise RuntimeErrorCode("too_many_timeline_guides")
        if manifest:
            data.update(timeline_guides=json.dumps(manifest), quality="lossless")
        _verify_form(request, files, data, uploads)
        yield data, uploads


_NON_RETRYABLE_PATTERNS = (
    "LocalEntryNotFoundError",
    "weight_missing",
    "FileNotFoundError",
    "unsupported FastH3",
    "ModuleNotFoundError",
    "ImportError",
)


def _summarize_omni_stderr(lines: list[str], returncode: int) -> tuple[str, bool]:
    cleaned = [line.strip() for line in lines if line and line.strip()]
    picked = ""
    for line in reversed(cleaned):
        if any(tok in line for tok in ("Error:", "Exception:", "LocalEntryNotFoundError", "OutOfMemoryError", "ValueError", "RuntimeError", "OSError")):
            picked = line
            break
    if not picked and cleaned:
        picked = cleaned[-1]
    picked = re.sub(r"(?i)(bearer\s+|token[=:]\s*)[^\s,;]+", r"\1[redacted]", picked)
    if len(picked) > 260:
        picked = picked[:257] + "..."
    joined = "\n".join(cleaned[-20:])
    retryable = not any(pat in joined for pat in _NON_RETRYABLE_PATTERNS)
    if picked:
        return f"vllm-omni exited with code {returncode}: {picked}", retryable
    return f"vllm-omni exited with code {returncode} before becoming ready", retryable


@contextmanager
def service():
    # Inherit the supervisor's process group so lease revocation reaps descendants.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if not k.endswith(("_TOKEN", "_SECRET", "_PASSWORD"))}
    env.update(VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_OMNI_VIDEO_SYNC_TIMEOUT="7200",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    args = ["vllm", "serve", MODEL, "--omni", "--config", "/opt/h3-fasth3/omni.yaml",
            "--host", "127.0.0.1", "--port", str(port)]
    if env.get("FASTH3_MODEL_REVISION"):
        args.extend(["--revision", env["FASTH3_MODEL_REVISION"]])
    proc = subprocess.Popen(
        args,
        env=env,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    tail: deque[str] = deque(maxlen=40)

    def _drain_stderr():
        if proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                tail.append(line.rstrip("\r\n"))
                try:
                    sys.stderr.write(line)
                    sys.stderr.flush()
                except Exception:
                    pass
        except Exception:
            pass

    reader = threading.Thread(target=_drain_stderr, name="omni-stderr", daemon=True)
    reader.start()
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=7200) as client:
            deadline = time.monotonic() + 3600
            while time.monotonic() < deadline:
                rc = proc.poll()
                if rc is not None:
                    reader.join(timeout=1.0)
                    detail, retryable = _summarize_omni_stderr(list(tail), rc)
                    raise RuntimeErrorCode("omni_start_failed", detail=detail, retryable=retryable)
                try:
                    if client.get("/health", timeout=3).status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(1)
            else:
                raise RuntimeErrorCode(
                    "omni_start_timeout",
                    detail="vllm-omni did not become healthy before startup timeout",
                    retryable=True,
                )
            yield client
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        reader.join(timeout=1.0)


def run(request, files, output: Path, stage):
    started = time.monotonic()
    geo = canvas(request, files)
    timing = resolve_timing(request["seconds"])
    temp = output.with_suffix(".partial.mp4")
    try:
        with multipart(request, files, geo) as (data, uploads), service() as client:
            ready = time.monotonic()
            stage("sampling")
            with client.stream("POST", "/v1/videos/sync", data=data, files=uploads) as response:
                if response.status_code != 200:
                    raise RuntimeErrorCode(f"omni_http_{response.status_code}")
                with temp.open("xb") as fp:
                    for chunk in response.iter_bytes(1024 * 1024):
                        if fp.tell() + len(chunk) > 1024**3:
                            raise RuntimeErrorCode("omni_output_too_large")
                        fp.write(chunk)
            finished = time.monotonic()
        stage("encoding")
        media = output_info(temp, geo, timing["frames"])
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return dict(content_sha256=media["sha256"], media=media, model=MODEL, lora=None,
                runtime_metrics=dict(backend="vllm-omni", quality_profile="fasth3-nvfp4",
                                    resolved_output={**geo, **timing}, nfe=8,
                                    seed=request.get("seed", 7), sequence_frames=media["frames"],
                                    model_load_seconds=ready-started, generation_seconds=finished-ready,
                                    runtime_total_seconds=time.monotonic()-started))
