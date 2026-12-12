"""Run a single Tela invocation in the supervisor-owned worker process group."""
import json
import os
from pathlib import Path
import re
import subprocess

from .inputs import resolve_inputs, sha256
from .media import package_render, prepare_guide
from .recipe import MissingWeight, render_command
from .tasks import GPU_OOM_EXIT, MISSING_WEIGHTS_EXIT, UNAVAILABLE_RECIPE_EXIT


def tela_failure_exit(log):
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 65536))
        tail = stream.read().lower()
    if any(marker in tail for marker in (b"cuda_error_out_of_memory", b"cudaerrormemoryallocation",
                                          b"cuda out of memory", b"cuda error: out of memory",
                                          b"cuda error: memory allocation")):
        return GPU_OOM_EXIT
    return 1


def execute(request, work: Path, artifact_root: Path, models: Path, checkpoint: str, lora: str):
    inputs = resolve_inputs(artifact_root, request)
    source = inputs["source_artifact_id"]
    work.mkdir(parents=True, exist_ok=False)
    guide = work / "guide.mp4"
    prepare_guide(source, guide)
    args, env = render_command(work, models, checkpoint, lora, inputs["character_image_artifact_id"],
                               guide, inputs.get("environment_image_artifact_id"), request["prompt"], request["seed"],
                               outfit=inputs.get("outfit_image_artifact_id"))
    log = work / "tela.log"
    (work / "tela-argv.json").write_text(json.dumps(args, ensure_ascii=False), encoding="utf-8")
    with log.open("xb") as stream:
        inherited = os.environ.get("MOTION_SLOT_FD")
        options = {"pass_fds": (int(inherited),)} if inherited is not None else {}
        render = subprocess.run(args, env=env, cwd=work, stdout=stream, stderr=subprocess.STDOUT, **options)
    if render.returncode:
        raise SystemExit(tela_failure_exit(log))
    raw = work / "render" / "raw.mp4"
    evidence = render_evidence(log, raw)
    (work / "render-evidence.json").write_text(json.dumps(evidence), encoding="utf-8")
    if evidence["window_counts"] != [1] or not evidence["output_reported"]:
        raise SystemExit(UNAVAILABLE_RECIPE_EXIT)
    result = package_render(source, raw, work, request["audio_mode"])
    result.update(recipe="hmt-14s-v2", seed=request["seed"], input_sha256=request["input_sha256"],
                  output_sha256=sha256(work / "output.mp4"), comparison_sha256=sha256(work / "comparison.mp4"),
                  tela_log_sha256=sha256(log), frame_counts=[336, 345, 345, 336])
    receipt = work / "receipt.json"
    pending = work / "receipt.tmp"
    pending.write_text(json.dumps(result), encoding="utf-8")
    pending.replace(receipt)
    return result


def render_evidence(log: Path, raw: Path):
    # Only explicit runtime evidence may establish the executed window count.
    counts = []
    reported_output = False
    path = re.escape(str(raw))
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if line.startswith("context_window "):
                counts.extend(re.findall(r"\bwindows=(\d+)(?=\s|$)", line))
            if re.search(rf"^clip i=\d+/\d+ .*?\bout={path}(?=\s|$)", line):
                reported_output = True
            elif re.search(rf"{path}(?=\s|$)", line) and re.search(r"(?i)\b(?:saved|wrote|written)\b", line):
                reported_output = True
    return {"window_counts": sorted({int(value) for value in counts}), "output_reported": reported_output}


if __name__ == "__main__":
    import sys

    job = json.load(sys.stdin)
    try:
        execute(job["request"], Path(job["directory"]), Path(os.environ["VIDEO_ARTIFACT_ROOT"]),
                Path(os.environ["MOTION_MODEL_ROOT"]), os.environ["MOTION_CHECKPOINT"], os.environ["MOTION_LORA"])
    except MissingWeight as exc:
        raise SystemExit(MISSING_WEIGHTS_EXIT) from exc
