"""One offline RefVSR subprocess per granted task."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from typing import Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator
from refvsr import MODEL, parameters
from video_sr.gpu_guard import StaleFenceError
from video_sr.schemas import ProcessingRequest
from .media import inspect, synchronize
from .runtime import source_path

ROOT = Path("/opt/models/refvsr-12253298-af560946")
ROLES = ("reference", "reference_2", "reference_3", "reference_4", "first")


class Guide(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    artifact_id: str = Field(pattern="^art_[0-9a-f]{32}$")
    sha256: str = Field(pattern="^[0-9a-f]{64}$")


class Request(ProcessingRequest):
    backend: Literal["video-refvsr"]
    target_width: Literal[1440]
    target_height: Literal[2560]
    quality_mode: Literal["standard"]
    seed: int
    prompt: str
    guides: dict[str, Guide]

    @model_validator(mode="after")
    def validate_profile(self):
        parameters(self.options(exclude_guides=True))
        refs = set(self.guides) - {"first"}
        if len(refs) > 4 or refs != set(ROLES[:len(refs)]):
            raise ValueError("invalid_guides")
        return self

    def options(self, exclude_guides=False):
        skip = set(ProcessingRequest.model_fields)
        if exclude_guides:
            skip.add("guides")
        return self.model_dump(exclude=skip)


class Engine:
    metadata = MODEL
    request_type = Request

    def __init__(self):
        self.cancelled = None

    def interrupt(self, task):
        self.cancelled = task

    def check(self, task, queue):
        if self.cancelled == task or queue.stop.is_set():
            raise StaleFenceError("cancelled")
        queue.fence_guard.verify_before_inference(task)

    def run(self, args, queue, task, cwd, timeout):
        env = {k: v for k, v in os.environ.items() if k.startswith(("NVIDIA_", "CUDA_", "LD_")) or k == "PATH"}
        env.update(HOME="/tmp", HF_HOME="/tmp/hf", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   PYTHONPATH=f"{ROOT}/deps-v1:{ROOT}/source-473f0d9", TORCH_HOME="/tmp/torch",
                   XDG_CACHE_HOME="/tmp/cache", TRITON_CACHE_DIR="/tmp/triton", CUDA_CACHE_PATH="/tmp/cuda",
                   OMP_NUM_THREADS="6")
        self.check(task, queue)
        start = time.monotonic()
        with subprocess.Popen(args, cwd=cwd, env=env, start_new_session=True, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL) as child:
            try:
                while child.poll() is None:
                    self.check(task, queue)
                    if time.monotonic() - start > timeout:
                        raise TimeoutError("worker_timeout")
                    time.sleep(1)
                if child.returncode:
                    raise RuntimeError(f"worker_exit_{child.returncode}")
            finally:
                if child.poll() is None:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()

    def restore(self, source, directory, req, queue):
        start = time.monotonic()
        task = req.idempotency_key
        src, times, duration = inspect(source, (720, 1280))
        output = directory / "output.mp4"
        preview = directory / "preview.mp4"
        with tempfile.TemporaryDirectory(dir="/tmp") as temp:
            clip, raw = Path(temp) / "input.mp4", Path(temp) / "raw.mp4"
            command = [sys.executable, "-B", "infer.py", "--input", str(clip), "--output", str(raw),
                       "--model-root", str(ROOT / "MiniMax-H3"), "--weights", str(ROOT / "TaoMate-RefVSR"),
                       "--prompt=" + (req.prompt or "Preserve the original subject, motion, lighting and details."),
                       "--low-vram", "--scale", "2", "--size", "1440x2560", "--steps", "2",
                       "--sigma", "0.5", "--seed", str(req.seed), "--work-dir", temp]
            for role in ROLES:
                if role not in req.guides:
                    continue
                guide = req.guides[role]
                item = req.model_copy(update=dict(source_artifact_id=guide.artifact_id, source_sha256=guide.sha256))
                path = source_path(item, queue.artifact_root, "image/")
                with Image.open(path, formats=("PNG", "JPEG", "WEBP")) as image:
                    if image.width * image.height > 16777216 or getattr(image, "is_animated", False):
                        raise ValueError("invalid_guide")
                    image.verify()
                command.extend(["--hd-reference" if role == "first" else "--ref", str(path)])
            ffmpeg = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file,pipe",
                      "-f", "mov", "-i", str(source)]
            self.run(ffmpeg + ["-map", "0:v:0", "-vf", "settb=1/24,setpts=N", "-r", "24", "-fps_mode", "cfr",
                               "-c:v", "libx264", "-crf", "0", "-preset", "veryfast", str(clip)], queue, task, temp, 120)
            self.run(command, queue, task, ROOT / "source-473f0d9", 2400)
            synchronize(raw, source, output, times, duration)
            preview_raw = Path(temp) / "preview.mp4"
            self.run(ffmpeg[:-1] + [str(clip), "-i", str(raw), "-filter_complex",
                     "[0:v]scale=1214:2160,setsar=1[a];[1:v]scale=1214:2160,setsar=1[b];[a][b]hstack=inputs=2[v]",
                     "-map", "[v]", "-r", "24",
                     "-c:v", "libx264", "-bf", "0", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                     "-crf", "18", str(preview_raw)], queue, task, temp, 240)
            synchronize(preview_raw, source, preview, times, duration)
            # Encode the comparison on the same uniform grid before restoring source PTS.
            media, restored, _ = inspect(output, (1440, 2560))
            comparison, compared, _ = inspect(preview, (2428, 2160))
            if restored != times or compared != times:
                raise ValueError("timeline_mismatch")
        return dict(input_media=src, media=media, preview_media=comparison, parameters=req.options(),
                    runtime_metrics=dict(elapsed_seconds=time.monotonic() - start))
