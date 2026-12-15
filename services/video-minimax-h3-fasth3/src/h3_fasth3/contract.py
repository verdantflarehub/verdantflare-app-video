"""Native FastH3 canvas, temporal grids, Ref2VA request validation, and zero-CUDA health contracts."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from . import __version__
from .errors import RuntimeErrorCode


ASPECT_RATIOS = ("21:9", "16:9", "4:3", "1:1", "3:4", "9:16", "adaptive")
DEFAULT_QUALITY_PROFILE = "fasth3-nvfp4"
QUALITY_PROFILES = (DEFAULT_QUALITY_PROFILE,)
FASTH3_NFE = 8
MAX_PIXELS = 768 * 1344
SHA256_RE = re.compile(r"[0-9a-f]{64}")


def resolve_geometry(aspect_ratio: str, source_size: tuple[int, int] | None = None) -> dict:
    if aspect_ratio not in ASPECT_RATIOS:
        raise RuntimeErrorCode("unsupported_aspect_ratio")
    if aspect_ratio == "adaptive":
        if source_size is None or min(source_size) <= 0:
            raise RuntimeErrorCode("adaptive_requires_visual_reference")
        numerator, denominator = source_size
    else:
        numerator, denominator = map(int, aspect_ratio.split(":"))
    ratio = numerator / denominator
    width, height = (768 * ratio, 768) if ratio >= 1 else (768, 768 / ratio)
    scale = min(1, math.sqrt(MAX_PIXELS / (width * height)))
    width, height = max(32, round(width * scale / 32) * 32), max(32, round(height * scale / 32) * 32)
    divisor = math.gcd(width, height)
    return {
        "requested_aspect_ratio": aspect_ratio,
        "width": width,
        "height": height,
        "actual_aspect_ratio": f"{width // divisor}:{height // divisor}",
        "canvas_basis": "first_visual_reference" if aspect_ratio == "adaptive" else "requested_aspect_ratio",
    }


def resolve_timing(seconds: int) -> dict:
    if type(seconds) is not int or not 4 <= seconds <= 15:
        raise RuntimeErrorCode("seconds_must_be_integer_4_to_15")
    frames = seconds * 24
    frames += (5 - frames) % 17
    return {"requested_seconds": seconds, "frames": frames, "fps": 24, "video_duration_seconds": frames / 24}


def validate_request(payload: dict, reference_base_url: str):
    required = {"idempotency_key", "model", "task", "prompt", "seconds", "conditions", "target"}
    allowed = required | {
        "num_inference_steps",
        "num_outputs_per_prompt",
        "flow_shift",
        "audio_flow_shift",
        "seed",
        "quality_profile",
        "audio_guidance",
        "image_guidance",
        "image_guides",
        "continuation_prompt",
    }
    if not isinstance(payload, dict) or not required <= payload.keys() or payload.keys() - allowed:
        raise RuntimeErrorCode("invalid_request_fields")
    if payload["model"] != "MiniMaxAI/MiniMax-H3" or payload["task"] != "ref2va":
        raise RuntimeErrorCode("unsupported_model_or_task")
    image_guidance = payload.get("image_guidance", "reference")
    if not isinstance(image_guidance, str) or image_guidance not in {"reference", "first_frame"}:
        raise RuntimeErrorCode("unsupported_image_guidance")
    audio_guidance = payload.get("audio_guidance", "reference")
    if not isinstance(audio_guidance, str) or audio_guidance not in {"reference", "timeline"}:
        raise RuntimeErrorCode("unsupported_audio_guidance")
    if not isinstance(payload["prompt"], str) or not payload["prompt"].strip():
        raise RuntimeErrorCode("prompt_required")
    resolve_timing(payload["seconds"])
    quality_profile = payload.get("quality_profile", DEFAULT_QUALITY_PROFILE)
    if not isinstance(quality_profile, str) or quality_profile not in QUALITY_PROFILES:
        raise RuntimeErrorCode("quality_profile_not_available")
    steps = payload.get("num_inference_steps", FASTH3_NFE)
    if type(steps) is not int or steps != FASTH3_NFE:
        raise RuntimeErrorCode("fasth3_nvfp4_requires_8_nfe")
    if type(payload.get("num_outputs_per_prompt", 1)) is not int or payload.get("num_outputs_per_prompt", 1) != 1:
        raise RuntimeErrorCode("single_output_required")
    for name, expected in (("flow_shift", 12.0), ("audio_flow_shift", 3.0)):
        value = payload.get(name, expected)
        if type(value) not in (int, float) or value != expected:
            raise RuntimeErrorCode("unsupported_" + name)
    seed = payload.get("seed", 7)
    if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
        raise RuntimeErrorCode("invalid_seed")
    target = payload["target"]
    if not isinstance(target, dict) or target.keys() - {"aspect_ratio", "short_edge", "duration_seconds", "width", "height"}:
        raise RuntimeErrorCode("invalid_target")
    ratio = target.get("aspect_ratio")
    if ratio not in ASPECT_RATIOS:
        raise RuntimeErrorCode("unsupported_aspect_ratio")
    if target.get("duration_seconds", payload["seconds"]) != payload["seconds"]:
        raise RuntimeErrorCode("inconsistent_target_duration")
    if target.get("short_edge", 768) != 768:
        raise RuntimeErrorCode("unsupported_short_edge")
    if "width" in target or "height" in target:
        if ratio == "adaptive":
            raise RuntimeErrorCode("adaptive_canvas_is_resolved_from_reference")
        geometry = resolve_geometry(ratio)
        if (target.get("width"), target.get("height")) != (geometry["width"], geometry["height"]):
            raise RuntimeErrorCode("inconsistent_target_geometry")
    refs = payload["conditions"]
    if not isinstance(refs, list) or not 1 <= len(refs) <= 12:
        raise RuntimeErrorCode("reference_count_must_be_1_to_12")
    counts = {"image": 0, "video": 0, "audio": 0}
    for item in refs:
        validate_reference(item, reference_base_url)
        counts[item["type"]] += 1
    if counts["image"] > 9 or counts["video"] > 3 or counts["audio"] > 3:
        raise RuntimeErrorCode("too_many_references_of_type")
    if "continuation_prompt" in payload:
        prompt = payload["continuation_prompt"]
        if (not isinstance(prompt, str) or not prompt.strip() or payload["seconds"] != 10
                or image_guidance != "reference" or payload.get("image_guides")
                or counts["audio"] or counts["video"]):
            raise RuntimeErrorCode("invalid_continuation_request")
    if image_guidance == "first_frame" and not counts["image"]:
        raise RuntimeErrorCode("first_frame_requires_image")
    from .image_guides import validate_guides
    validate_guides(payload.get("image_guides"), counts["image"], resolve_timing(payload["seconds"])["frames"], image_guidance)
    if audio_guidance == "timeline" and (counts["audio"] != 1 or counts["video"]):
        raise RuntimeErrorCode("timeline_requires_one_audio_and_no_video")
    if ratio == "adaptive" and not counts["image"] and not counts["video"]:
        raise RuntimeErrorCode("adaptive_requires_visual_reference")


def validate_reference(item: dict, reference_base_url: str):
    if not isinstance(item, dict) or set(item) != {"type", "role", "uri", "size", "sha256"}:
        raise RuntimeErrorCode("invalid_reference_fields")
    if item["type"] not in {"image", "video", "audio"} or item["role"] != "reference":
        raise RuntimeErrorCode("invalid_reference_type_or_role")
    if type(item["size"]) is not int or not 0 < item["size"] <= 1024**3:
        raise RuntimeErrorCode("invalid_reference_size")
    if not isinstance(item["sha256"], str) or not SHA256_RE.fullmatch(item["sha256"]):
        raise RuntimeErrorCode("invalid_reference_hash")
    uri = item["uri"]
    if not isinstance(uri, str):
        raise RuntimeErrorCode("invalid_reference_uri")
    parsed, base = urlsplit(uri), urlsplit(reference_base_url)
    if (
        parsed.scheme not in {"http", "https"}
        or (parsed.scheme, parsed.netloc) != (base.scheme, base.netloc)
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or not re.fullmatch(r"/runtime-artifacts/art_[0-9a-f]{32}/content", parsed.path)
    ):
        raise RuntimeErrorCode("reference_source_not_allowed")


def check_weights_health(
    *,
    model_root: Path | None = None,
    component_root: Path | None = None,
    gpu_worker_active: bool = False,
    active_task_ids: list[str] | None = None,
) -> dict:
    """Check the same offline Hugging Face cache that the local Omni process uses."""
    hub = Path(model_root or os.environ.get("HF_HUB_CACHE", "/models/MiniMax-H3/omni/hub"))
    revisions = {}
    for repo, revision, folder in (
        ("FastH3-Omni-NVFP4-QAD", os.getenv("FASTH3_MODEL_REVISION") or None, ""),
        ("FastH3-NVFP4-VAE-Decoder", "ddd17469cab7e490b1a04baaf26b247f0f0dcf0e", "fast-8L"),
    ):
        base = hub / ("models--FastVideo--" + repo)
        if revision is None:
            try:
                revision = (base / "refs/main").read_text().strip()
            except OSError:
                raise RuntimeErrorCode("weight_missing:" + repo) from None
        if not re.fullmatch("[a-f0-9]{40}", revision):
            raise RuntimeErrorCode("weight_revision_invalid:" + repo)
        snapshot = base / "snapshots" / revision / folder
        revisions[repo] = revision
        weights = list(snapshot.rglob("*.safetensors"))
        for index in snapshot.rglob("*.safetensors.index.json"):
            try:
                shards = set(json.loads(index.read_text(encoding="utf8"))["weight_map"].values())
                if not shards or any(index.parent / name not in weights for name in shards):
                    raise ValueError
            except (OSError, KeyError, AttributeError, ValueError, TypeError):
                raise RuntimeErrorCode("weight_index_invalid:" + repo) from None
        if not weights or any(not file.is_file() or file.stat().st_size == 0 for file in weights):
            raise RuntimeErrorCode("weight_missing:" + repo, retryable=False)

    qad_snapshot = hub / "models--FastVideo--FastH3-Omni-NVFP4-QAD" / "snapshots" / revisions["FastH3-Omni-NVFP4-QAD"]
    base_ref = None
    for meta_name, key in (("fastvideo_inference.json", "base_model_revision"), ("provenance.json", "base_model")):
        meta_file = qad_snapshot / meta_name
        if meta_file.is_file():
            try:
                candidate = json.loads(meta_file.read_text(encoding="utf8")).get(key)
            except (OSError, ValueError, TypeError, AttributeError):
                raise RuntimeErrorCode("weight_index_invalid:FastH3-Omni-NVFP4-QAD", retryable=False) from None
            if isinstance(candidate, str) and candidate.strip():
                base_ref = candidate.strip()
                break
    if base_ref is not None:
        prefix = "hf://MiniMaxAI/MiniMax-H3@"
        if not base_ref.startswith(prefix):
            raise RuntimeErrorCode("weight_revision_invalid:MiniMax-H3", retryable=False)
        base_rev = base_ref[len(prefix):]
        if not re.fullmatch("[a-f0-9]{40}", base_rev):
            raise RuntimeErrorCode("weight_revision_invalid:MiniMax-H3", retryable=False)
        revisions["MiniMax-H3"] = base_rev
        base_snapshot = hub / "models--MiniMaxAI--MiniMax-H3" / "snapshots" / base_rev / "Ref2VA"
        for sub in ("video_vae", "audio_vae"):
            sub_dir = base_snapshot / sub
            sub_weights = list(sub_dir.rglob("*.safetensors")) if sub_dir.is_dir() else []
            for index in (sub_dir.rglob("*.safetensors.index.json") if sub_dir.is_dir() else ()):
                try:
                    shards = set(json.loads(index.read_text(encoding="utf8"))["weight_map"].values())
                    if not shards or any(index.parent / name not in sub_weights for name in shards):
                        raise ValueError
                except (OSError, KeyError, AttributeError, ValueError, TypeError):
                    raise RuntimeErrorCode(f"weight_index_invalid:MiniMax-H3-{sub}", retryable=False) from None
            if not sub_weights or any(not file.is_file() or file.stat().st_size == 0 for file in sub_weights):
                raise RuntimeErrorCode(f"weight_missing:MiniMax-H3-{sub}", retryable=False)

    version = os.environ.get("FASTH3_RUNTIME_VERSION", f"video-minimax-h3-fasth3-v{__version__}")
    return {
        "ready": True,
        "runtime_version": version,
        "architecture": "vllm-omni-subprocess",
        "weight_revisions": revisions,
        "readiness_scope": "offline_cache",
        "default_quality_profile": DEFAULT_QUALITY_PROFILE,
        "model": "FastVideo/FastH3-Omni-NVFP4-QAD",
        "nfe": FASTH3_NFE,
        "gpu_worker_active": bool(gpu_worker_active),
        "active_task_ids": list(active_task_ids or []),
        "capabilities": {
            "aspect_ratios": list(ASPECT_RATIOS),
            "quality_profiles": list(QUALITY_PROFILES),
            "audio_guidance_modes": ["reference", "timeline"],
            "image_guidance_modes": ["reference", "first_frame"],
            "image_guides": {"schema": "single-frame-v1", "maximum": 8, "index_base": 0},
            "first_frame_experimental": True,
            "first_frame_gpu_verified": False,
            "timeline_audio_experimental": True,
            "timeline_audio_gpu_verified": False,
            "duration_seconds": {"minimum": 4, "maximum": 15},
            "frame_grid": "17k+5",
            "fps": 24,
            "canvases": {ratio: resolve_geometry(ratio) for ratio in ASPECT_RATIOS if ratio != "adaptive"},
        },
    }
