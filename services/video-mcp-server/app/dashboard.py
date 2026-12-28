from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import contextvars
from contextlib import ExitStack
import hashlib
import json
import logging
import math
import os
import subprocess
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route
from starlette.concurrency import run_in_threadpool

from .artifacts import ArtifactError, ArtifactNotFound
from .channel_errors import ChannelError
from .content_rating import ContentRatingError, ContentRatingStore, include_nsfw_from_headers
from .delivery import CALLER, authorize as delivery_authorize
from .execution_fields import workflow_control
from .executor import ExecutionError
from .resources import Resources
from .tasks import TaskConflict, TaskNotFound, TaskRecord, TaskStore, is_generation_order_retained
from .collection import public_collection
from . import __version__, h3_history, muse, tela_history, titles
from .project_labels import project_options
from .native_orders import (NATIVE_CHANNELS, check_actor, film_receipt, order_adapter,
                            private_execution_cache, private_order_output, station_shot, uses_order_film)
from .film_archive import ShotPending

_PACKAGE_FRONTEND = Path(__file__).parent.parent / "frontend"
_WORKSPACE_FRONTEND = Path.cwd() / "services" / "video-mcp-server" / "frontend"
STATIC = _WORKSPACE_FRONTEND if (_WORKSPACE_FRONTEND / "dist").is_dir() else _PACKAGE_FRONTEND
DIST = STATIC / "dist"

_DASHBOARD_MEDIA_CHUNK_BYTES = 1536 * 1024
_WUJIE_ALLOWED_ASSET_MIMES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
}


def _canonical_json_bytes(payload: object) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _normalize_wujie_asset_bytes(rel_path: str, raw: bytes) -> bytes:
    data = raw.replace(b"\r\n", b"\n")
    if rel_path == "index.html":
        data = data.replace(b'"/dashboard/frontend/assets/', b'"./assets/')
        data = data.replace(b"'/dashboard/frontend/assets/", b"'./assets/")
    return data


def build_wujie_dashboard_bundle(
    app_version: str | None = None,
    dist_dir: Path | None = None,
) -> dict[str, Any]:
    version = (app_version or __version__).strip() or "0.17.140"
    target_dist = (dist_dir or DIST).resolve()
    asset_bytes: dict[str, bytes] = {}
    if (target_dist / "index.html").is_file():
        for file_path in sorted(target_dist.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in _WUJIE_ALLOWED_ASSET_MIMES:
                continue
            rel = file_path.relative_to(target_dist).as_posix()
            asset_bytes[rel] = _normalize_wujie_asset_bytes(rel, file_path.read_bytes())
    else:
        fallback_html = (STATIC / "dashboard.html").read_bytes().replace(b"\r\n", b"\n")
        asset_bytes["index.html"] = fallback_html

    files_digests = {
        rel: hashlib.sha256(content).hexdigest()
        for rel, content in sorted(asset_bytes.items())
    }
    index_obj = {
        "schemaVersion": 1,
        "files": files_digests,
    }
    index_bytes = _canonical_json_bytes(index_obj)
    artifact_digest = "sha256:" + hashlib.sha256(index_bytes).hexdigest()

    declaration_obj = {
        "schemaVersion": 1,
        "appId": "video-mcp",
        "appVersion": version,
        "dashboard": {
            "entryRef": "dashboard/index.html",
            "artifactDigest": artifact_digest,
            "adapter": "wujie",
            "sdkMajor": 1,
            "minimumSdkVersion": "1.1.0",
            "requiredCapabilities": [
                "app.request",
                "navigation.request",
            ],
            "optionalCapabilities": [
                "navigation.openApp",
                "video.creation",
                "artifact.read",
            ],
            "appApiPolicyRef": "video-mcp-dashboard-v1",
            "keepAlive": True,
        },
    }
    declaration_bytes = _canonical_json_bytes(declaration_obj)
    declaration_digest = "sha256:" + hashlib.sha256(declaration_bytes).hexdigest()
    return {
        "declaration": declaration_obj,
        "declaration_bytes": declaration_bytes,
        "declaration_digest": declaration_digest,
        "index": index_obj,
        "index_bytes": index_bytes,
        "artifact_digest": artifact_digest,
        "assets": asset_bytes,
    }


def _require_history_identity() -> None:
    """Only an entirely standalone dashboard may omit the Studio principal."""
    url = os.environ.get("VIDEO_PROJECT_SERVICE_URL", "").strip()
    token = os.environ.get("VIDEO_PROJECT_SERVICE_TOKEN", "").strip()
    if not url and not token:
        return
    if not url or not token:
        raise ExecutionError("project authorization is not configured")
    caller = CALLER.get() or {}
    if not all(str(caller.get(key) or "").strip() for key in ("user_id", "organization_id")):
        raise PermissionError("verified Studio identity required")


def _record_organization_id(record: TaskRecord) -> str:
    if isinstance(record.authority, dict):
        org = str(record.authority.get("organization_id") or "").strip()
        if org:
            return org
    if isinstance(record.request, dict):
        org = str(record.request.get("organization_id") or "").strip()
        if org:
            return org
        ch_auth = record.request.get("channel_authority")
        if isinstance(ch_auth, dict):
            org = str(ch_auth.get("organization_id") or "").strip()
            if org:
                return org
    if isinstance(record.provider_state, dict):
        org = str(record.provider_state.get("organization_id") or "").strip()
        if org:
            return org
    return ""


def _is_studio_proxied(request: Request | None) -> bool:
    if request is None:
        return False
    return any(
        bool(request.headers.get(h, "").strip())
        for h in ("X-Organization-Id", "X-Station-Id", "X-User-Id")
    )


def _error_response(
    request: Request | None,
    error_value: object,
    status_code: int,
    *,
    code: str,
    always_include_code: bool = False,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    payload: dict[str, object] = {"error": error_value}
    if always_include_code or _is_studio_proxied(request):
        payload["code"] = code
    return JSONResponse(payload, status_code=status_code, headers=headers)


class Reference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    artifact_id: str
    purpose: str = Field(min_length=1, max_length=256)


class References(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    images: list[Reference] = Field(default_factory=list, max_length=50)
    videos: list[Reference] = Field(default_factory=list, max_length=10)
    audios: list[Reference] = Field(default_factory=list, max_length=10)


class Submission(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    project_id: str = Field(min_length=1, max_length=64)
    idempotency_key: str = Field(min_length=1, max_length=128)
    title: object = None
    model: str | None = None
    route: str = Field(min_length=1, max_length=64)
    prompt: str = Field(min_length=1, max_length=16000)
    duration_seconds: int = Field(ge=1, le=45)
    aspect_ratio: str | None = None
    quality_profile: str | None = None
    mode: str | None = None
    resolution: str | None = None
    postprocess: dict[str, object] | None = None
    channel_account_id: str | None = Field(default=None, max_length=36)
    workflow_params: dict[str, object] | None = None
    references: References

    @model_validator(mode="after")
    def reference_counts(self):
        if (self.route, self.model) != ("higgsfield", "happy_wan"):
            refs = self.references
            if len(refs.images) > 9 or len(refs.videos) > 3 or len(refs.audios) > 3:
                raise ValueError("unsupported_references")
        return self


def bind_dashboard_references(executor, args):
    """Resolve management-page inputs with the same rules as the MCP tools."""
    from . import cloud_inputs, reference_inputs
    from .frame_inputs import bind_pair, frame_pair
    from .imports import UUID7

    refs = args["references"]
    for items in refs.values():
        for item in items:
            fixed = item["artifact_id"]
            if not fixed.startswith("vfa1_") or not UUID7.fullmatch(fixed[5:]):
                raise ValueError("invalid_reference")
    if args["route"] == "comfyui":
        # The workflow adapter resolves its own exposed slots.
        return args
    if (args["route"] == "h3-singularity" and args.get("mode") in (None, "reference_to_video")
            and len(refs["images"]) == 1 and refs["images"][0]["purpose"] == "first_frame"
            and not refs["videos"] and not refs["audios"]):
        args = dict(args, mode="reference_to_video", image_guidance="first_frame")
    frames = frame_pair(args)
    if frames:
        return bind_pair(executor, delivery_authorize, args, frames)
    if not any(refs.values()):
        return args
    cloud = cloud_inputs.select(executor, args)
    if cloud is None and not reference_inputs.applies(executor, args):
        raise ValueError("invalid_reference")
    bound, _ = reference_inputs.bind(executor, delivery_authorize, cloud or args, cloud=cloud is not None)
    return bound


class TitleUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    title: str
    expected_title_revision: int | None = Field(default=None, ge=0)


class ContentRatingUpdate(BaseModel):
    model_config = ConfigDict(extra="ignore")
    action: str
    reason: str | None = None
    note: str | None = None


_CLEANUP_TIMEOUT_SECONDS_DEFAULT = 3600.0
_CLEANUP_UNKNOWN_STAGES = frozenset({"submission_unknown", "collect_retry", "canceling"})
_CLEANUP_UNKNOWN_ERROR_CODES = frozenset({
    "submission_unknown",
    "cancel_requested",
    "higgsfield_recovery_pending",
    "channel_unavailable",
})


def _cleanup_timeout_seconds() -> float:
    raw = os.getenv("VIDEO_TASK_CLEANUP_TIMEOUT_SECONDS", "").strip()
    if not raw:
        return _CLEANUP_TIMEOUT_SECONDS_DEFAULT
    try:
        value = float(raw)
        return value if value > 0 else _CLEANUP_TIMEOUT_SECONDS_DEFAULT
    except ValueError:
        return _CLEANUP_TIMEOUT_SECONDS_DEFAULT


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    except ValueError:
        return None


def _is_cleanup_unknown_record(
    record: TaskRecord,
    *,
    now: datetime | None = None,
    timeout_seconds: float | None = None,
) -> bool:
    if record.status in {"succeeded", "failed", "cancelled"}:
        return False
    if muse.owns_task(record):
        return False
    if record.runtime_stage in _CLEANUP_UNKNOWN_STAGES:
        return True
    err_code = (record.error or {}).get("code") if isinstance(record.error, dict) else None
    if err_code in _CLEANUP_UNKNOWN_ERROR_CODES:
        return True
    if record.status in {"queued", "running"}:
        threshold = _cleanup_timeout_seconds() if timeout_seconds is None else timeout_seconds
        ref_dt = _parse_iso_datetime(record.updated_at) or _parse_iso_datetime(record.created_at)
        if ref_dt is not None:
            current = now or datetime.now(UTC)
            if (current - ref_dt).total_seconds() >= threshold:
                return True
    return False


def task_channel(record):
    route = record.request.get("route") or record.runtime_route or record.service
    local = {"tela", "h3", "h3-sol", "h3-vdn", "h3-fasth3", "h3-singularity", "minimax-h3-sol-ref2va",
             "h3-character-swap", "h3-regenerate-2k", "h3-latent-upscale", "sr", "interpolate", "regenerate_2k", "character_swap", "lipsync", "depth", "world_reconstruct", "route_a_worldmirror2", "comfyui", "local"}
    return "local" if route in local else route or "unknown"


def channel_label(channel):
    return {"local": "本地", "google-flow": "Google Flow", "higgsfield": "Higgsfield", "fal": "fal.ai",
            "grok": "xAI", "google": "Google", "apimart": "APIMart", "jimeng": "即梦", "unknown": "未记录渠道"}.get(channel, channel)


def task_presentation(record, catalog=None):
    """UI labels only: keep provider identifiers and stored requests unchanged."""
    if record.service == "tela":
        return {"is_generation": True, "channel_id": "local", "channel_label": "本地",
                "channel_icon": "local", "model_label": "MiniMax H3 · Tela",
                "generation_code": record.request.get("mode"), "generation_label": "Tela 视频"}
    if record.service == "world_reconstruct":
        return {"is_generation": True, "channel_id": "local", "channel_label": "本地",
                "channel_icon": "local", "model_label": "WorldMirror 2.0",
                "generation_code": "3D", "generation_label": "3D 场景重建（WorldMirror 2.0）"}
    if record.service == "lipsync":
        label = next((model.get("display_name") for channel in (catalog or {}).get("channels", [])
                      if channel.get("id") == "local" for model in channel.get("models", [])
                      if model.get("id") == "local-latentsync-1-6"), None)
        return {"is_generation": True, "channel_id": "local", "channel_label": "本地",
                "channel_icon": "local", "model_label": label or "LatentSync 1.6",
                "generation_code": "LipSync", "generation_label": "口型同步（LatentSync 1.6 · 512×512）"}
    if record.service == "character_swap":
        version = str(record.request.get("character_lora_version", "v1.5")).upper()
        label = next((model.get("display_name") for channel in (catalog or {}).get("channels", [])
                      if channel.get("id") == "local" for model in channel.get("models", [])
                      if model.get("id") == "local-h3-character-swap"), None)
        return {"is_generation": True, "channel_id": "local", "channel_label": "本地",
                "channel_icon": "local", "model_label": label or "H3-Character-Swap",
                "generation_code": "VED", "generation_label": f"角色替换（Character Swap {version} · 8步Turbo）"}
    if record.service == "regenerate_2k":
        label = None
        for entry_channel in (catalog or {}).get("channels", []):
            if entry_channel.get("id") != "local":
                continue
            for entry in entry_channel.get("models", []):
                if entry.get("model_id") == "open-h3-regenerate-2k-ic" or entry.get("id") == "local-h3-regenerate-2k-ic":
                    label = entry.get("display_name")
                    break
        return {
            "is_generation": True,
            "channel_id": "local",
            "model_label": label or "H3-Regenerate-2K",
            "channel_label": "本地",
            "channel_icon": "local",
            "generation_code": "VSR2VA",
            "generation_label": "超分音视频：潜空间超分与音视频同步重生成（Video Super-Resolution to Video-Audio）",
        }
    local = {"tela", "h3", "h3-sol", "h3-vdn", "h3-fasth3", "h3-singularity"}
    generating = record.service in local | {"comfyui", "fal", "grok", "google", "google-flow", "higgsfield", "apimart", "jimeng"}
    route = record.request.get("route") or record.runtime_route or record.service
    channel = task_channel(record)
    local_channel = channel == "local"
    model = record.request.get("model")
    if not model and record.service in local:
        model = "minimax-h3-ref2va"  # Historical H3 contract, never a provider fallback.
    label = None
    for entry_channel in (catalog or {}).get("channels", []):
        if entry_channel["id"] != channel:
            continue
        for entry in entry_channel["models"]:
            execution = (catalog or {}).get("execution", {}).get(channel, {}).get(entry["id"], {})
            if model and model in {entry.get("model_id"), entry.get("upstream_model_id"), execution.get("model")}:
                label = entry.get("display_name")
                break
    # Older Jimeng catalogs gave the draft and standard models the same name.
    if (channel == "jimeng" and model in ("kling_4_5_preview_draft", "dreamina_kling_45_preview_draft")
            and (not label or label == "Kling 4.5 Preview")):
        label = "Kling 4.5 Preview Draft"
    if not label and record.service == "comfyui":
        saved_label = (getattr(record, "provider_state", None) or {}).get("display_name")
        if isinstance(saved_label, str) and saved_label.strip():
            label = saved_label.strip()
    label = label or "未记录模型"
    modes = {"text_to_video": ("T2V", "文生视频"), "image_to_video": ("I2V", "图生视频"),
             "lip_sync": ("A2V", "音频驱动口型"),
             "first_last_frame_to_video": ("F2V", "首尾帧视频"),
             "reference_to_video": ("R2V", "参考生视频"), "ref2va": ("R2V", "参考生视频"),
             "video_editing": ("VED", "原片视频编辑")}
    nested_params = record.request.get("parameters") if isinstance(record.request.get("parameters"), dict) else {}
    mode = record.request.get("mode") or nested_params.get("mode")
    if not mode and (record.service in local or model == "minimax-h3-ref2va"):
        mode = "ref2va"
    code, explanation = modes.get(mode, (None, None)) if generating else (None, None)
    return {"is_generation": generating, "channel_id": channel,
            "model_label": label if generating else None,
            "channel_label": channel_label(channel) if (generating or local_channel) else None,
            "channel_icon": "local" if local_channel else (route if generating and route in {"higgsfield", "google-flow", "jimeng"} else None),
            "generation_code": code, "generation_label": explanation}


def public_gpu_queue(record):
    pstate = record.provider_state or {}
    if record.status == "queued" and any(
        pstate.get(k) is not None for k in ("lease_state", "waiting_reason", "queue_position", "blocking_reason")
    ):
        return {
            "lease_state": pstate.get("lease_state") or ("draining" if pstate.get("waiting_reason") == "draining_peer" else "queued"),
            "waiting_reason": pstate.get("waiting_reason"),
            "queue_position": pstate.get("queue_position"),
            "blocking_reason": pstate.get("blocking_reason"),
            "blocking_holder_id": pstate.get("blocking_holder_id") or None,
        }
    return None


def public_admission_reconciliation(record):
    pstate = record.provider_state or {}
    raw = pstate.get("admission_reconciliation")
    if not isinstance(raw, dict):
        return None
    allowed = ("outcome", "container_check", "runtime_task_found", "reason", "pending_reason", "reconciled_at", "last_checked_at")
    return {k: raw[k] for k in allowed if k in raw}


def _peer_order(record: TaskRecord) -> bool:
    caller = CALLER.get() or {}
    return bool(caller.get("user_id") and record.authority and uses_order_film(record)
                and record.authority.get("user_id") != caller["user_id"])


def _shared_result(record: TaskRecord | None) -> bool:
    if record and _peer_order(record):
        return True
    if record and record.service == "tela":
        return True
    return bool(record and record.video_task_id.startswith("vec-") and record.authority
                and record.authority.get("user_id") != (CALLER.get() or {}).get("user_id"))


def dashboard_order(payload):
    # Keep internal storage references and version IDs in the order journal.
    if not isinstance(payload, dict):
        return payload
    return {k: dashboard_order(v) if isinstance(v, dict) else
            [dashboard_order(item) for item in v] if isinstance(v, list) else v
            for k, v in payload.items() if k not in {
                "content_ref", "store_id", "version_id", "download_path", "artifact_upload_id"}}


def public_task(record, store=None, ratings_store=None, catalog=None, *, naming=None, ui_fields=None):
    record = TaskStore.with_timing(record)
    model = record.request.get("model")
    if not model:
        model = {
            "sr": "seedvr2",
            "interpolate": "rife",
            "regenerate_2k": "open-h3-regenerate-2k-ic",
            "character_swap": "h3-character-swap-lora",
            "lipsync": "latentsync-1.6",
            "depth": "video-depth-anything",
            "h3-latent-upscale": "h3-latent-upscaler",
            "world_reconstruct": "worldmirror-2.0",
        }.get(record.service)
    if naming is None:
        naming = titles.project(store, record) if store is not None else {'title': titles.fallback(record), 'title_source': 'fallback', 'title_revision': 0, 'title_updated_at': None}
    if ui_fields is None:
        ui_fields = store.record_ui_fields(record, ratings_store, can_write=True) if store is not None else {"content_rating": "unrated", "can_clear_rating": False, "can_mark_rating": True}
    processing = h3_history.processing_result(record)
    if processing or (_shared_result(record) and (record.authority or {}).get("user_id") != (CALLER.get() or {}).get("user_id")):
        ui_fields = {"content_rating": ui_fields.get("content_rating"), "can_clear_rating": False, "can_mark_rating": False}
    sanitized_delivery = (
        {k: v for k, v in record.delivery.items() if not str(k).startswith("_")}
        if isinstance(record.delivery, dict)
        else None
    )
    media = record.media
    if processing and media:
        media = {k: media[k] for k in ("width", "height", "frames", "duration_seconds", "fps", "sha256", "size")
                 if type(media.get(k)) in (int, float, str)}
    if record.service in ("sr", "h3-latent-upscale") and station_shot(record) and media:
        media = {k: v for k, v in media.items() if k != "preview_artifact_id"}
    if isinstance(sanitized_delivery, dict) and sanitized_delivery.get("status") == "succeeded":
        delivery_media = (sanitized_delivery.get("result") or {}).get("media")
        if isinstance(delivery_media, dict):
            media = {**(record.media or {}), **delivery_media}
            if "fps" not in media and isinstance(delivery_media.get("frame_rate"), str) and delivery_media["frame_rate"].isdigit():
                media["fps"] = int(delivery_media["frame_rate"])
    grid_mode = record.request.get("grid_mode") or (
        ((record.request.get("postprocess") or {}).get("regenerate_2k") or {}).get("grid_mode")
    )
    gpu_queue = public_gpu_queue(record)
    admission_reconciliation = public_admission_reconciliation(record)
    swap_fields = {}
    if record.service == "lipsync" and not processing:
        swap_fields = {key: record.request.get(key) for key in (
            "source_video_artifact_id", "source_video_sha256", "audio_artifact_id", "audio_sha256")}
        for key, default in (("inference_steps", 20), ("guidance_scale", 1.5),
                             ("seed", 1247), ("audio_mix_mode", "driver_wav")):
            swap_fields[key] = record.request.get(key, default)
    if record.service == "character_swap" and not processing:
        swap_fields = {key: record.request.get(key) for key in (
            "source_artifact_id", "source_sha256", "character_image_artifact_id", "character_image_sha256")}
        for key, default in (("character_lora_version", "v1.5"), ("lora_strength", 1.0),
                             ("turbo_variant", "fl2v_turbo_8step"), ("resolution_preset", "768p")):
            swap_fields[key] = record.request.get(key, default)
        swap_fields["resolution"] = record.request.get("resolution") or swap_fields["resolution_preset"]
    nested_params = record.request.get("parameters") if isinstance(record.request.get("parameters"), dict) else {}
    result = {**naming, "video_task_id": record.video_task_id, "project_id": record.project_id,
            "idempotency_key": record.idempotency_key, "service": record.service, "route": record.runtime_route or record.request.get("route"),
            "model": model, "presentation": task_presentation(record, catalog),
            "mode": record.request.get("mode") or nested_params.get("mode"),
            "resolution": record.request.get("resolution") or nested_params.get("resolution"),
            "quality_profile": record.request.get("quality_profile"), "grid_mode": grid_mode,
            "needs_attention": record.runtime_stage == "submission_unknown" or bool(record.error),
            "progress": (record.provider_state or {}).get("progress"),
            "gpu_queue": gpu_queue,
            **({"admission_reconciliation": admission_reconciliation} if admission_reconciliation is not None else {}),
            "prompt": record.request.get("prompt") or nested_params.get("prompt") or "",
            "duration_seconds": record.request.get("duration_seconds") if record.request.get("duration_seconds") is not None else nested_params.get("duration_seconds"),
            "aspect_ratio": record.request.get("aspect_ratio") or nested_params.get("aspect_ratio"),
            "seed": record.request.get("seed", None if record.service in {"fal", "grok", "google", "comfyui", "jimeng", "apimart"} else 7),
            "status": record.status, "created_at": record.created_at, "updated_at": record.updated_at,
            "completed_at": record.completed_at or (record.updated_at if record.status in {"succeeded", "failed", "cancelled"} else None),
            "order_film": uses_order_film(record),
            "artifact_id": None if uses_order_film(record) else (record.delivery or {}).get("final_artifact_id") or record.artifact_id,
            "media": media, "delivery": sanitized_delivery, "error": record.error, "collection": public_collection(record),
            "input_digest": record.input_digest, "execution_instance_id": record.execution_instance_id, "association_source": "runtime" if record.execution_instance_id else None, "runtime_stage": record.runtime_stage,
            "dispatched_at": record.dispatched_at, "timing": record.timing, "runtime_metrics": record.runtime_metrics,
            **swap_fields, **ui_fields}
    if _peer_order(record):
        for key in ("idempotency_key", "input_digest", "delivery", "error", "collection",
                    "admission_reconciliation", "execution_instance_id", "runtime_metrics"):
            result.pop(key, None)
    return result


def _is_valid_jpeg(path: Path) -> bool:
    try:
        st = path.stat()
        if st.st_size <= 4:
            return False
        with path.open("rb") as f:
            head = f.read(4)
        return len(head) == 4 and head.startswith(b"\xff\xd8")
    except OSError:
        return False


def _etag_matches(if_none_match: str | None, etag: str) -> bool:
    if not if_none_match:
        return False
    target = etag.strip()
    if target.startswith("W/"):
        target = target[2:].strip()
    for raw in if_none_match.split(","):
        candidate = raw.strip()
        if candidate == "*":
            return True
        if candidate.startswith("W/"):
            candidate = candidate[2:].strip()
        if candidate == target:
            return True
    return False


class Dashboard:
    def __init__(self, executor):
        self.executor = executor
        self.resources = Resources()
        self.result_lock = threading.Lock()
        self._thumb_locks_guard = threading.Lock()
        self._thumb_locks: dict[str, threading.Lock] = {}
        self._ffmpeg_sem = threading.Semaphore(2)
        self._records_cache_lock = threading.RLock()
        self._records_cache: dict[Path, tuple[int, int, TaskRecord]] = {}
        self._label_catalog_lock = threading.Lock()
        self._label_catalog: dict | None = None
        self._label_catalog_until: float = 0.0
        self._label_catalog_refreshing: bool = False
        self.services = {"h3": "unknown", "h3-sol": "not_connected", "fal": "not_connected", "mcp": "ready"}
        self.sync_errors = 0
        self.synced_at = None
        self._health_lock = threading.Lock()
        self._health_until: float = 0.0
        self._health_refreshing: bool = False
        probe_workers = max(4, min(32, int(os.getenv("VIDEO_PROBE_WORKERS", "16"))))
        media_workers = max(2, min(16, int(os.getenv("VIDEO_MEDIA_WORKERS", "8"))))
        self._probe_executor = ThreadPoolExecutor(max_workers=probe_workers, thread_name_prefix="vid-probe")
        self._media_executor = ThreadPoolExecutor(max_workers=media_workers, thread_name_prefix="vid-media")
        self._in_flight_collect_lock = threading.Lock()
        self._in_flight_collect: set[str] = set()
        self._low_freq_reconcile_seconds = max(
            5.0, min(60.0, float(os.getenv("VIDEO_LOW_FREQ_RECONCILE_SECONDS", "60")))
        )
        self._last_low_freq_reconcile_at: float = 0.0

    def _get_thumb_lock(self, digest: str) -> threading.Lock:
        with self._thumb_locks_guard:
            lock = self._thumb_locks.get(digest)
            if lock is None:
                lock = threading.Lock()
                self._thumb_locks[digest] = lock
            return lock

    def _refresh_label_catalog_bg(self) -> None:
        try:
            fresh = getattr(self.executor, "catalog_view", lambda: {})()
            with self._label_catalog_lock:
                self._label_catalog = fresh
                self._label_catalog_until = time.monotonic() + 60.0
        except Exception:
            with self._label_catalog_lock:
                self._label_catalog_until = time.monotonic() + 15.0
        finally:
            with self._label_catalog_lock:
                self._label_catalog_refreshing = False

    def _get_label_catalog(self) -> dict:
        # Labels use a non-blocking stale-while-revalidate display cache; submission never uses it.
        now = time.monotonic()
        should_refresh = False
        with self._label_catalog_lock:
            cached = self._label_catalog
            if cached is not None and now < self._label_catalog_until:
                return cached
            if cached is None:
                catalog_store = getattr(self.executor, "catalog", None)
                if catalog_store is not None and callable(getattr(catalog_store, "snapshot", None)):
                    try:
                        cached = catalog_store.snapshot()
                        self._label_catalog = cached
                    except Exception:
                        cached = {}
            if cached is not None:
                if not self._label_catalog_refreshing:
                    self._label_catalog_refreshing = True
                    should_refresh = True
        if should_refresh:
            threading.Thread(
                target=self._refresh_label_catalog_bg,
                name="video-label-catalog-refresh",
                daemon=True,
            ).start()
            return cached
        if cached is not None:
            return cached
        # Fallback for test doubles without a local catalog store.
        fresh = getattr(self.executor, "catalog_view", lambda: {})()
        with self._label_catalog_lock:
            self._label_catalog = fresh
            self._label_catalog_until = time.monotonic() + 60.0
        return fresh

    def _public_task(self, record, store=None, ratings_store=None, *, catalog=None, naming=None, ui_fields=None):
        resolved_catalog = self._get_label_catalog() if catalog is None else catalog
        return public_task(
            record,
            store,
            ratings_store,
            resolved_catalog,
            naming=naming,
            ui_fields=ui_fields,
        )

    @staticmethod
    def _format_record_ui_fields(ratings_store, matched_rec, *, can_write: bool = True) -> dict:
        ui = ratings_store.format_ui_fields(matched_rec, can_write=can_write)
        rating_obj = ui.get("content_rating")
        rating_str = (
            rating_obj.get("rating", "unrated")
            if isinstance(rating_obj, dict)
            else str(rating_obj or "unrated")
        )
        return {
            **ui,
            "content_rating": rating_str,
            "content_rating_detail": rating_obj,
        }

    @staticmethod
    def _match_record_rating(record, tasks_store, by_version, by_task):
        vids = tasks_store.task_version_ids(record)
        for vid in vids:
            rec = by_version.get(vid)
            if rec is not None and rec.get("rating") == "nsfw":
                return rec, True
        task_rec = by_task.get(record.video_task_id)
        if task_rec is not None and task_rec.get("rating") == "nsfw":
            return task_rec, True
        for vid in vids:
            rec = by_version.get(vid)
            if rec is not None and rec.get("rating") != "unrated":
                return rec, False
        if task_rec is not None and task_rec.get("rating") != "unrated":
            return task_rec, False
        return None, False

    def _authorize_record_for_caller(self, record: TaskRecord, *, require_write: bool = False) -> None:
        caller = CALLER.get() or {}
        caller_org = str(caller.get("organization_id") or "").strip() if isinstance(caller, dict) else ""
        caller_user = str(caller.get("user_id") or "").strip() if isinstance(caller, dict) else ""
        rec_org = _record_organization_id(record)
        if caller_org and rec_org and caller_org != rec_org:
            raise PermissionError("organization_mismatch")
        if muse.owns_task(record):
            if not muse.matches_owner(record, caller):
                raise PermissionError("submission_not_found")
            actor = delivery_authorize(self.executor.client, record.project_id, require_write=require_write)
            if not muse.matches_owner(record, actor):
                raise PermissionError("submission_not_found")
            return
        if record.service in {"higgsfield", "google-flow"}:
            self.member_adapter(record).authorize_record(record, require_write=require_write)
            return
        if record.service == "comfyui":
            if CALLER.get() is not None and (caller_org or os.getenv("VIDEO_PROJECT_SERVICE_URL", "").strip()):
                self.executor.comfyui.authorize_record(record, require_write=require_write)
            return
        if h3_history.processing_result(record):
            if require_write:
                raise PermissionError("operator_result_read_only")
            delivery_authorize(self.executor.client, record.project_id, require_write=False)
            return
        if uses_order_film(record) and not record.video_task_id.startswith(("vec-", "tela-")):
            check_actor(self.executor, record, write=require_write, dashboard_read=not require_write)
            if record.service == "fal":
                self.executor.fal.authorize_record(record)
            return
        if record.service == "fal":
            self.executor.fal.authorize_record(record)
            return
        if (
            caller_org
            and caller_user
            and os.environ.get("VIDEO_PROJECT_SERVICE_URL", "").strip()
            and os.environ.get("VIDEO_PROJECT_SERVICE_TOKEN", "").strip()
        ):
            delivery_authorize(self.executor.client, record.project_id, require_write=require_write)

    def _editable_record(self, store, task_id):
        record = tela_history.get(store, task_id, read_client=self.executor.client)
        if task_id.startswith(("vec-", "tela-")):
            actor = CALLER.get() or {}
            authority = record.authority or {}
            if not all(actor.get(k) and actor[k] == authority.get(k) for k in ("user_id", "organization_id")):
                raise PermissionError("shared_result_read_only")
            delivery_authorize(self.executor.client, record.project_id, require_write=True)
        else:
            self._authorize_record_for_caller(record, require_write=True)
        return record

    def _filter_authorized_records(self, records):
        caller = CALLER.get() or {}
        caller_org = str(caller.get("organization_id") or "").strip() if isinstance(caller, dict) else ""
        caller_user = str(caller.get("user_id") or "").strip() if isinstance(caller, dict) else ""
        project_auth_configured = bool(
            caller_org
            and caller_user
            and os.environ.get("VIDEO_PROJECT_SERVICE_URL", "").strip()
            and os.environ.get("VIDEO_PROJECT_SERVICE_TOKEN", "").strip()
        )
        # Deduplicate authorization checks by (service, project_id, org_id, gateway_flag)
        # so N records in the same project perform 1 RPC instead of N serial RPCs.
        auth_groups: dict[tuple, TaskRecord] = {}
        record_keys: list[tuple[TaskRecord, tuple | None]] = []
        for record in records:
            rec_org = _record_organization_id(record)
            if caller_org and rec_org and caller_org != rec_org:
                continue
            if muse.owns_task(record):
                # Verify every owner before grouping the project permission check.
                if not muse.matches_owner(record, caller):
                    continue
                key = ("muse_owner", record.project_id, caller_org, caller_user)
                auth_groups.setdefault(key, record)
                record_keys.append((record, key))
            elif record.service in {"higgsfield", "google-flow"}:
                org_id = (record.authority or {}).get("organization_id") if isinstance(record.authority, dict) else rec_org or None
                key = (record.service, record.project_id, org_id)
                auth_groups.setdefault(key, record)
                record_keys.append((record, key))
            elif h3_history.processing_result(record):
                key = ("operator_result", record.project_id, caller_org, caller_user)
                auth_groups.setdefault(key, record)
                record_keys.append((record, key))
            elif record.service != "comfyui" and uses_order_film(record) and not record.video_task_id.startswith(("vec-", "tela-")):
                owner = record.authority or {}
                if not caller_user or caller_org != owner.get("organization_id"):
                    continue
                fal_scope = (self.executor.fal._gateway_record(record), record.request.get("organization_id")) if record.service == "fal" else None
                key = ("order_film", record.service, record.project_id, caller_org,
                       caller_user == owner.get("user_id"), record.status, fal_scope)
                auth_groups.setdefault(key, record)
                record_keys.append((record, key))
            elif record.service == "fal":
                org_id = record.request.get("organization_id") or rec_org or None
                is_gw = bool(self.executor.fal._gateway_record(record))
                key = ("fal", record.project_id, org_id, is_gw)
                auth_groups.setdefault(key, record)
                record_keys.append((record, key))
            elif record.service == "comfyui" and caller_org:
                key = ("comfyui", record.project_id, rec_org or None)
                auth_groups.setdefault(key, record)
                record_keys.append((record, key))
            elif project_auth_configured:
                key = ("project", record.project_id, caller_org)
                auth_groups.setdefault(key, record)
                record_keys.append((record, key))
            else:
                record_keys.append((record, None))

        if not auth_groups:
            return [record for record, _ in record_keys]

        def _check_one(rep: TaskRecord) -> bool:
            try:
                self._authorize_record_for_caller(rep, require_write=False)
                return True
            except (PermissionError, ValueError):
                return False
            except (httpx.HTTPError, ExecutionError):
                if project_auth_configured:
                    raise
                return False

        results: dict[tuple, bool] = {}
        if len(auth_groups) == 1:
            only_key, only_rep = next(iter(auth_groups.items()))
            results[only_key] = _check_one(only_rep)
        else:
            max_workers = min(8, len(auth_groups))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {
                    key: pool.submit(contextvars.copy_context().run, _check_one, rep)
                    for key, rep in auth_groups.items()
                }
                for key, fut in futures.items():
                    # A failed authorization service must not produce a partial library.
                    results[key] = fut.result()

        return [record for record, key in record_keys if key is None or results.get(key, False)]

    def _stores(self, request: Request | None = None):
        tasks_store = getattr(request.app.state, "tasks", None) if request is not None else None
        if tasks_store is None:
            tasks_store = self.executor.tasks
        artifacts_store = getattr(request.app.state, "artifacts", None) if request is not None else None
        if artifacts_store is None:
            artifacts_store = self.executor.artifacts
        ratings_store = getattr(request.app.state, "ratings", None) if request is not None else None
        if ratings_store is None or ratings_store.db_path != tasks_store.db_path:
            ratings_store = ContentRatingStore(tasks_store.db_path, domain="video")
            if request is not None:
                request.app.state.ratings = ratings_store
        return tasks_store, artifacts_store, ratings_store

    def records(self, tasks_store=None):
        store = tasks_store or self.executor.tasks
        store.ensure_ready()
        records = []
        seen_paths = set()
        for path in store.root.glob("video_task_*.json"):
            seen_paths.add(path)
            try:
                st = path.stat()
                key = (st.st_mtime_ns, st.st_size)
                with self._records_cache_lock:
                    cached = self._records_cache.get(path)
                if cached is not None and (cached[0], cached[1]) == key:
                    records.append(cached[2])
                    continue
                parsed = TaskRecord.model_validate_json(path.read_text(encoding="utf-8"))
                with self._records_cache_lock:
                    self._records_cache[path] = (st.st_mtime_ns, st.st_size, parsed)
                records.append(parsed)
            except (OSError, ValueError):
                logging.getLogger(__name__).warning("Invalid task record omitted from dashboard")
        with self._records_cache_lock:
            stale = [p for p in self._records_cache if p not in seen_paths and p.parent == store.root]
            for p in stale:
                self._records_cache.pop(p, None)
        return sorted(records, key=lambda x: (x.created_at, x.video_task_id), reverse=True)

    def _refresh_runtime_health_bg(self) -> None:
        try:
            try:
                response = self.executor.client.get(f"{self.executor.runtime_url}/health", timeout=5)
                self.services["h3"] = "ready" if response.is_success else "unavailable"
            except httpx.HTTPError:
                self.services["h3"] = "unavailable"
            if self.executor.sol_url and self.executor.sol_token:
                try:
                    response = self.executor.client.get(f"{self.executor.sol_url}/health", timeout=5)
                    self.services["h3-sol"] = "ready" if response.is_success else "unavailable"
                except httpx.HTTPError:
                    self.services["h3-sol"] = "unavailable"
        finally:
            with self._health_lock:
                self._health_until = time.monotonic() + 15.0
                self._health_refreshing = False

    def _maybe_refresh_runtime_health(self) -> None:
        now = time.monotonic()
        should_spawn = False
        with self._health_lock:
            if now >= self._health_until and not self._health_refreshing:
                self._health_refreshing = True
                should_spawn = True
        if should_spawn:
            threading.Thread(
                target=self._refresh_runtime_health_bg,
                name="vid-health-probe",
                daemon=True,
            ).start()

    def _dispatch_collect(self, video_task_id: str) -> bool:
        with self._in_flight_collect_lock:
            if video_task_id in self._in_flight_collect:
                return False
            self._in_flight_collect.add(video_task_id)

        def _worker() -> None:
            try:
                self.executor.collect_media(video_task_id)
            except Exception:
                logging.getLogger(__name__).warning("Background media collect failed for %s", video_task_id)
            finally:
                with self._in_flight_collect_lock:
                    self._in_flight_collect.discard(video_task_id)

        self._media_executor.submit(_worker)
        return True

    @staticmethod
    def _is_low_freq_reconcile(record: TaskRecord, *, now_utc: datetime) -> bool:
        if record.runtime_stage in _CLEANUP_UNKNOWN_STAGES:
            return True
        if isinstance(record.error, dict) and record.error.get("code"):
            return True
        return _is_cleanup_unknown_record(record, now=now_utc)

    def sync(self):
        self.services["grok"] = "configured" if self.executor.grok.configured() and self.executor.grok.enabled else "not_connected"
        self.services["google"] = "configured" if self.executor.google.configured() and self.executor.google.enabled else "not_connected"
        self.services["fal"] = "configured" if self.executor.fal.connected() else "not_connected"
        self._maybe_refresh_runtime_health()

        now_mono = time.monotonic()
        now_utc = datetime.now(UTC)
        run_low_freq = (
            self._last_low_freq_reconcile_at == 0.0
            or (now_mono - self._last_low_freq_reconcile_at) >= self._low_freq_reconcile_seconds
        )
        if run_low_freq:
            self._last_low_freq_reconcile_at = now_mono

        probe_targets: list[str] = []
        for record in self.records():
            if muse.owns_task(record) or record.status not in {"queued", "running"}:
                continue
            channel_pending = record.service == 'fal' and self.executor.fal._channel_record(record)
            if not (record.runtime_task_id or channel_pending or record.service in {"depth", "sr", "interpolate", "regenerate_2k", "world_reconstruct", "h3-fasth3", "h3-singularity", "grok", "google", "google-flow", "higgsfield", "comfyui", "jimeng", "apimart"}):
                continue
            # M-02: Persisted `collecting` tasks bypass status polling and go straight to media_executor (also recovers after restart).
            if record.runtime_stage == "collecting" and record.service in {"higgsfield", "google-flow", "google", "grok"}:
                self._dispatch_collect(record.video_task_id)
                continue
            # Skip any task currently executing in media_executor.
            with self._in_flight_collect_lock:
                if record.video_task_id in self._in_flight_collect:
                    continue
            # M-07/M-08: Demote needs_attention / over-window zombies to <= 60s low-frequency reconcile.
            if self._is_low_freq_reconcile(record, now_utc=now_utc) and not run_low_freq:
                continue
            probe_targets.append(record.video_task_id)

        errors = 0
        if probe_targets:
            def _probe_one(tid: str) -> TaskRecord | None:
                return self.executor.status(tid, defer_collect=True)

            futures = [self._probe_executor.submit(_probe_one, tid) for tid in probe_targets]
            for fut in futures:
                try:
                    updated = fut.result()
                    if (
                        updated is not None
                        and updated.status in {"queued", "running"}
                        and updated.runtime_stage == "collecting"
                        and updated.service in {"higgsfield", "google-flow", "google", "grok"}
                    ):
                        self._dispatch_collect(updated.video_task_id)
                except (ExecutionError, OSError, ValueError):
                    errors += 1
        self.sync_errors = errors
        self.synced_at = datetime.now(UTC).isoformat()

    def recover_incomplete_submissions(self):
        for record in self.records():
            if muse.owns_task(record):
                continue  # Only the private ledger can decide submission state.
            if record.service == 'fal' and self.executor.fal._channel_record(record):
                continue  # The channel ledger resolves unknown acceptance by the original operation key.
            pstate = record.provider_state or {}
            if (record.error or {}).get("code") == "gpu_admission_reconciliation_required":
                continue
            if pstate.get("gpu_dispatched") is False and (
                isinstance(pstate.get("_gpu_lease"), dict) or bool(pstate.get("waiting_reason"))
            ):
                continue
            if record.status == "queued" and not record.runtime_task_id and record.service not in {"depth", "sr", "interpolate", "regenerate_2k", "world_reconstruct", "grok", "google", "google-flow", "higgsfield", "comfyui", "jimeng", "apimart"}:
                self.executor.tasks.update(record, status="queued" if record.service in {"h3-fasth3", "h3-singularity"} else "failed", error={
                    "code": "submission_unconfirmed",
                    "message": "Submission interrupted; do not resubmit automatically"})

    async def poll(self):
        while True:
            try:
                await run_in_threadpool(self.sync)
            except Exception:
                self.sync_errors += 1
                logging.getLogger(__name__).warning("Dashboard status synchronization failed")
            await asyncio.sleep(2)

    def snapshot(self, request, params_override: dict[str, Any] | None = None):
        tasks_store, _, ratings_store = self._stores(request)
        include_nsfw = include_nsfw_from_headers(request.headers)
        query = params_override if params_override is not None else request.query_params
        page = max(1, int(query.get("page", "1")))
        size = max(1, min(100, int(query.get("page_size", "24"))))
        scope = query.get("project_id")
        records = tela_history.merge(self.records(tasks_store), "" if scope == "all" else scope or "",
                                     read_client=self.executor.client, search=query.get("q"))

        # Single bulk SQLite read for all content ratings instead of N*K per-record queries.
        by_version, by_task = ratings_store.load_all_ratings()
        rating_by_task_id: dict[str, dict | None] = {}
        non_nsfw_records = []
        for record in records:
            matched_rec, is_nsfw = self._match_record_rating(record, tasks_store, by_version, by_task)
            if not include_nsfw and is_nsfw:
                continue
            rating_by_task_id[record.video_task_id] = matched_rec
            non_nsfw_records.append(record)

        records = self._filter_authorized_records(non_nsfw_records)
        projects = sorted({r.project_id for r in records})
        options = project_options(self.executor.client, projects)
        project_labels = {item["id"]: item["label"] for item in options}
        channels = [{"id": c, "label": channel_label(c)} for c in sorted({task_channel(r) for r in records})]

        channel_filter = str(query.get("channel", "all") or "all")
        project_filter = str(query.get("project_id", "all") or "all")
        service_filter = str(query.get("service", "all") or "all")
        search = str(query.get("q", "") or "").casefold()
        status_filter = str(query.get("status", "all") or "all")

        # Filter records before building full public payloads; only batch-load titles early when searching.
        filtered = records
        if channel_filter != "all":
            filtered = [r for r in filtered if task_channel(r) == channel_filter]
        if project_filter != "all":
            filtered = [r for r in filtered if r.project_id == project_filter]
        if service_filter != "all":
            filtered = [r for r in filtered if r.service == service_filter]

        all_titles = titles.project_batch(tasks_store, filtered) if (search and filtered) else None
        if search:
            matched = []
            for r in filtered:
                title_val = (all_titles.get(r.video_task_id) or {}).get("title", "") if all_titles else ""
                haystack = " ".join(str(v) for v in (
                    title_val,
                    r.request.get("prompt", ""),
                    r.project_id,
                    r.idempotency_key,
                    r.video_task_id,
                )).casefold()
                if search in haystack or search in project_labels.get(r.project_id, "").casefold():
                    matched.append(r)
            filtered = matched

        now = datetime.now(UTC)
        counts = {s: 0 for s in ("queued", "running", "succeeded", "failed", "cancelled", "unknown", "cleanable_failed")}
        failed_ids = []
        for r in filtered:
            if r.status in counts:
                counts[r.status] += 1
            if r.status == "failed" and not is_generation_order_retained(r):
                failed_ids.append(r.video_task_id)
                counts["cleanable_failed"] += 1
            if r.service != "tela" and _is_cleanup_unknown_record(r, now=now):
                counts["unknown"] += 1

        if status_filter == "unknown":
            filtered = [r for r in filtered if r.service != "tela" and _is_cleanup_unknown_record(r, now=now)]
        elif status_filter not in {"all", "orders", "order_failed", "order_mismatch"}:
            filtered = [r for r in filtered if r.status == status_filter]

        order_rows = {}
        if status_filter in {"orders", "order_failed", "order_mismatch"}:
            from .generation_orders import list_orders
            selection = {"order_failed": "collection_failed", "order_mismatch": "mismatch"}.get(status_filter)
            order_rows = {o["order_id"]: o for o in list_orders(filtered, selection)}
            representatives = {}
            for task in filtered:
                if task.order_id in order_rows:
                    representatives.setdefault(task.order_id, task)
            filtered = list(representatives.values())

        elapsed = []
        completion_times = []
        for r in filtered:
            if r.status == "succeeded":
                completion_times.append(r.completed_at or r.updated_at)
                timed = TaskStore.with_timing(r)
                t_val = (timed.timing or {}).get("processing_seconds" if r.service == "higgsfield" else "total_seconds")
                if t_val is not None:
                    elapsed.append(t_val)

        page_records = filtered[(page - 1) * size : page * size]
        page_titles = all_titles if all_titles is not None else titles.project_batch(tasks_store, page_records)
        label_catalog = self._get_label_catalog()
        page_rows = [
            {
                **self._public_task(
                    r,
                    tasks_store,
                    ratings_store,
                    catalog=label_catalog,
                    naming=page_titles.get(r.video_task_id),
                    ui_fields=self._format_record_ui_fields(ratings_store, rating_by_task_id.get(r.video_task_id), can_write=True),
                ),
                "task_id": r.video_task_id,
            }
            for r in page_records
        ]
        for item, record in zip(page_rows, page_records):
            if _peer_order(record):
                continue
            if record.order_id in order_rows:
                order = order_rows[record.order_id]
                item["order_summary"] = {k: order[k] for k in ("readable_count", "output_count", "mismatch_count", "recovery_count")}
                item["order"] = dashboard_order(next(o for o in order["outputs"] if o["task_id"] == record.video_task_id))
            else:
                order_payload = self._order_payload(record)
                if order_payload is not None:
                    item["order"] = order_payload
        return {"tasks": page_rows, "total": len(filtered), "page": page,
                "page_size": size, "projects": projects, "project_options": options, "channels": channels, "counts": counts,
                "cleanable_failed_ids": failed_ids, "completion_times": completion_times,
                "average_elapsed_seconds": round(sum(elapsed)/len(elapsed), 1) if elapsed else None,
                "services": dict(self.services), "grok_capability": self.executor.grok.capability(),
                "synced_at": self.synced_at, "sync_errors": self.sync_errors}

    def list_tasks_api(self, request, params_override: dict[str, Any] | None = None):
        tasks_store, _, ratings_store = self._stores(request)
        include_nsfw = include_nsfw_from_headers(request.headers)
        query = params_override if params_override is not None else request.query_params
        project_id = query.get("project_id")
        service = query.get("service")
        route = query.get("route")
        status = query.get("status")
        limit = max(1, min(200, int(query.get("limit", "50"))))
        offset = max(0, int(query.get("offset", "0")))
        caller = CALLER.get() or {}
        caller_org = str(caller.get("organization_id") or "").strip() if isinstance(caller, dict) else ""
        if caller_org:
            all_records = self._filter_authorized_records(
                tela_history.merge(self.records(tasks_store), project_id, read_client=self.executor.client))
            by_version, by_task = ratings_store.load_all_ratings()
            filtered_recs: list[TaskRecord] = []
            for rec in all_records:
                _, is_nsfw = self._match_record_rating(rec, tasks_store, by_version, by_task)
                if not include_nsfw and is_nsfw:
                    continue
                if project_id and rec.project_id != project_id:
                    continue
                if service and rec.service != service:
                    continue
                rec_route = rec.request.get("route") or rec.runtime_route or rec.service
                if route and rec_route != route:
                    continue
                if status and rec.status != status:
                    continue
                filtered_recs.append(rec)
            total = len(filtered_recs)
            records = filtered_recs[offset : offset + limit]
        else:
            records, total = tasks_store.list_tasks(
                project_id=project_id,
                service=service,
                route=route,
                status=status,
                limit=limit,
                offset=offset,
                include_nsfw=include_nsfw,
                ratings_store=ratings_store,
            )
            by_version, by_task = ratings_store.load_all_ratings()
        page_titles = titles.project_batch(tasks_store, records)
        label_catalog = self._get_label_catalog()
        items = [
            {
                **self._public_task(
                    r,
                    tasks_store,
                    ratings_store,
                    catalog=label_catalog,
                    naming=page_titles.get(r.video_task_id),
                    ui_fields=self._format_record_ui_fields(
                        ratings_store,
                        self._match_record_rating(r, tasks_store, by_version, by_task)[0],
                        can_write=True,
                    ),
                ),
                "task_id": r.video_task_id,
            }
            for r in records
        ]
        return {"tasks": items, "total": total, "limit": limit, "offset": offset}

    def task_stats_api(self, request):
        tasks_store, _, ratings_store = self._stores(request)
        include_nsfw = include_nsfw_from_headers(request.headers)
        project_id = request.query_params.get("project_id")
        caller = CALLER.get() or {}
        caller_org = str(caller.get("organization_id") or "").strip() if isinstance(caller, dict) else ""
        if caller_org:
            authorized = self._filter_authorized_records(
                tela_history.merge(self.records(tasks_store), project_id, read_client=self.executor.client))
            by_version, by_task = ratings_store.load_all_ratings()
            by_status: dict[str, int] = {}
            total_count = 0
            for rec in authorized:
                if project_id and rec.project_id != project_id:
                    continue
                _, is_nsfw = self._match_record_rating(rec, tasks_store, by_version, by_task)
                if not include_nsfw and is_nsfw:
                    continue
                total_count += 1
                by_status[rec.status] = by_status.get(rec.status, 0) + 1
            return {"total": total_count, "by_status": by_status}
        return tasks_store.get_stats(
            project_id=project_id,
            include_nsfw=include_nsfw,
            ratings_store=ratings_store,
        )

    @staticmethod
    def _order_payload(record: TaskRecord) -> dict[str, Any] | None:
        if not (record.order_id or record.service == "higgsfield"):
            return None
        from .generation_orders import snapshot as order_snapshot
        payload = dashboard_order(order_snapshot(record))
        payload["can_recover"] = bool(
            record.runtime_task_id and record.status == "failed"
            and payload["collection"] not in {"stored", "expired"}
            and ((record.order_id and record.runtime_stage == "collection_failed")
                 or (record.service == "higgsfield" and record.runtime_stage in {
                     "media_rejected", "original_only", "inspection_incomplete", "collecting"}))
        )
        return payload

    def _checked_film(self, record, ratings, include_nsfw):
        receipt = film_receipt(self.executor, record)
        fixed = receipt["artifact_id"]
        # A cold operator record may have only a native name until resolution.
        if not include_nsfw and (ratings.is_nsfw(fixed) or ratings.is_nsfw(fixed[5:])):
            raise TaskNotFound("not_found")
        return receipt

    def detail(self, task_id, request=None):
        tasks_store, artifacts_store, ratings_store = self._stores(request)
        include_nsfw = include_nsfw_from_headers(request.headers) if request is not None else False
        record = tela_history.read_task(tasks_store, task_id, read_client=self.executor.client)
        if not include_nsfw and tasks_store.is_record_nsfw(record, ratings_store):
            raise TaskNotFound(f"NOT_FOUND: {task_id}")
        self._authorize_record_for_caller(record, require_write=False)
        value = self._public_task(record, tasks_store)
        order_payload = None if _peer_order(record) else self._order_payload(record)
        if order_payload is not None:
            value["order"] = order_payload
        value["task_id"] = record.video_task_id
        if not _shared_result(record) and not h3_history.processing_result(record):
            value.update(tasks_store.record_ui_fields(record, ratings_store, can_write=True))
        value["runtime_version"] = record.runtime_version or self.executor.runtime_version
        value["references"] = []
        if uses_order_film(record) and record.status == "succeeded":
            try:
                film = self._checked_film(record, ratings_store, include_nsfw)
            except ShotPending:
                value.update(order_film=False, archive_pending=True)
            else:
                value.update(artifact_id=film["artifact_id"], runtime_route=record.service,
                             media=dict(value.get("media") or {}, size=film["size"], sha256=film["sha256"]))
                if not _peer_order(record):
                    value["quoted_credits"] = (record.provider_state or {}).get("quoted_credits")
        if _peer_order(record):
            return value
        references = record.request.get("references") or {}
        if record.service == "lipsync" and not h3_history.processing_result(record):
            references = {
                "videos": [{"artifact_id": record.request["source_video_artifact_id"], "purpose": "源视频"}],
                "audios": [{"artifact_id": record.request["audio_artifact_id"], "purpose": "驱动干声 WAV"}],
            }
            value["reference_limits"] = {"images": 0, "videos": 1, "audios": 1}
        if record.service == "character_swap" and not h3_history.processing_result(record):
            references = {"images": [{"artifact_id": record.request["character_image_artifact_id"],
                                      "purpose": "目标角色参考图 <Picture 1>"}],
                          "videos": [{"artifact_id": record.request["source_artifact_id"],
                                      "purpose": "源视频 <Video 1>"}]}
            value["reference_limits"] = {"images": 1, "videos": 1, "audios": 0}
        if (not isinstance(references, dict) or not any(references.values())) and isinstance(
            record.request.get("reference_mapping"), list
        ):
            mapped: dict[str, list[dict[str, str]]] = {}
            for entry in record.request["reference_mapping"]:
                if not isinstance(entry, dict) or not entry.get("artifact_id"):
                    continue
                role = str(entry.get("role") or entry.get("kind") or "images")
                kind = {"image": "images", "images": "images", "video": "videos", "videos": "videos",
                        "audio": "audios", "audios": "audios"}.get(role, role)
                mapped.setdefault(kind, []).append(
                    {"artifact_id": str(entry["artifact_id"]), "purpose": str(entry.get("purpose") or "")}
                )
            references = mapped
        for kind, items in references.items():
            for item in items:
                purpose = str(item.get("purpose") or "")
                try:
                    artifact = artifacts_store.get(item["artifact_id"], record.project_id)
                    value["references"].append({"kind": kind, "purpose": purpose, **artifact.model_dump()})
                except (ArtifactError, ValueError):
                    value["references"].append({"kind": kind, "purpose": purpose, "unavailable": True})
        artifact_id = (record.delivery or {}).get("final_artifact_id") or record.artifact_id
        if artifact_id and not uses_order_film(record):
            value["artifact"] = artifacts_store.get(artifact_id, record.project_id).model_dump()
        return value

    def member_adapter(self, record):
        return self.executor.google_flow if record.service == "google-flow" else self.executor.higgsfield

    def _resolve_thumbnail_file(
        self,
        task_id: str,
        request: Request | None = None,
        *,
        always_include_code: bool = False,
    ) -> tuple[Path | None, str, dict[str, str], JSONResponse | None]:
        tasks_store, artifacts_store, ratings_store = self._stores(request)
        include_nsfw = include_nsfw_from_headers(request.headers) if request is not None else False
        record = tela_history.read_task(tasks_store, task_id, read_client=self.executor.client)
        if not include_nsfw and tasks_store.is_record_nsfw(record, ratings_store):
            raise TaskNotFound(f"NOT_FOUND: {task_id}")
        self._authorize_record_for_caller(record, require_write=False)
        if record.status != "succeeded":
            return None, "", {}, _error_response(
                request, "preview_unavailable", 404, code="PREVIEW_UNAVAILABLE", always_include_code=always_include_code
            )
        native = uses_order_film(record)
        artifact_id = (record.delivery or {}).get("final_artifact_id") or record.artifact_id
        if native:
            digest = (record.media or {}).get("sha256")
            if not digest:
                return None, "", {}, _error_response(
                    request, "preview_unavailable", 404, code="PREVIEW_UNAVAILABLE", always_include_code=always_include_code
                )
            try:
                from .artifact_output import validate_media
                if station_shot(record):
                    shot = self._checked_film(record, ratings_store, include_nsfw)
                else:
                    validate_media(record.media)
                    order_adapter(self.executor, record).verified_version(record)
            except (ArtifactNotFound, FileNotFoundError):
                return None, "", {}, _error_response(
                    request, "preview_unavailable", 404, code="PREVIEW_UNAVAILABLE", always_include_code=always_include_code
                )
            except PermissionError:
                raise
            except (ExecutionError, ArtifactError, OSError, ValueError):
                return None, "", {}, _error_response(
                    request, "preview_extraction_failed", 422, code="PREVIEW_EXTRACTION_FAILED", always_include_code=always_include_code
                )
        else:
            if not artifact_id:
                return None, "", {}, _error_response(
                    request, "preview_unavailable", 404, code="PREVIEW_UNAVAILABLE", always_include_code=always_include_code
                )
            try:
                artifact = artifacts_store.get(artifact_id, record.project_id)
                if not (artifact.media_type or "").startswith("video/"):
                    return None, "", {}, _error_response(
                        request, "preview_unavailable", 404, code="PREVIEW_UNAVAILABLE", always_include_code=always_include_code
                    )
                source_path = artifacts_store.content_path(artifact)
                digest = artifact.sha256
            except (ArtifactNotFound, FileNotFoundError):
                return None, "", {}, _error_response(
                    request, "preview_unavailable", 404, code="PREVIEW_UNAVAILABLE", always_include_code=always_include_code
                )
            except (ArtifactError, OSError, ValueError):
                return None, "", {}, _error_response(
                    request, "preview_extraction_failed", 422, code="PREVIEW_EXTRACTION_FAILED", always_include_code=always_include_code
                )
        if not native and not Path(source_path).is_file():
            return None, "", {}, _error_response(
                request, "preview_unavailable", 404, code="PREVIEW_UNAVAILABLE", always_include_code=always_include_code
            )
        directory = artifacts_store.root / "previews"
        output = directory / f"{digest}.jpg"
        etag = f'"{digest}-v1"'
        cache_headers = {
            "Cache-Control": "private, no-store" if native or _shared_result(record) else "private, max-age=2592000, immutable",
            "ETag": etag,
        }
        if _is_valid_jpeg(output):
            return output, etag, cache_headers, None

        directory.mkdir(parents=True, exist_ok=True)
        with self._get_thumb_lock(digest):
            if not _is_valid_jpeg(output):
                temp_path = None
                try:
                    with self._ffmpeg_sem, ExitStack() as stack:
                        if native and station_shot(record):
                            from .order_delivery import _fetch_original
                            directory_name = stack.enter_context(tempfile.TemporaryDirectory(dir=directory))
                            source_path = Path(directory_name) / "verified.mp4"
                            sized = record.model_copy(update={"media": dict(record.media, size=shot["size"])})
                            _fetch_original(sized, shot["artifact_id"], source_path, CALLER.get())
                            if self._checked_film(record, ratings_store, include_nsfw) != shot:
                                raise PermissionError("version_changed")
                        elif native:
                            from .order_delivery import verified_input
                            source_path = stack.enter_context(verified_input(order_adapter(self.executor, record), record, original=False))
                        with tempfile.NamedTemporaryFile(suffix=".jpg", dir=directory, delete=False) as temporary:
                            temp_path = Path(temporary.name)
                        subprocess.run(
                            [
                                "ffmpeg", "-v", "error", "-nostdin", "-y", "-i",
                                str(source_path),
                                "-frames:v", "1", "-vf", "scale=480:320:force_original_aspect_ratio=decrease",
                                str(temp_path),
                            ],
                            check=True,
                            capture_output=True,
                            timeout=30,
                        )
                        if not _is_valid_jpeg(temp_path):
                            raise ValueError("Invalid JPEG preview")
                        temp_path.replace(output)
                        temp_path = None
                except PermissionError:
                    raise
                except (subprocess.SubprocessError, OSError, ValueError):
                    output.unlink(missing_ok=True)
                    return None, "", {}, _error_response(
                        request, "preview_extraction_failed", 422, code="PREVIEW_EXTRACTION_FAILED", always_include_code=always_include_code
                    )
                finally:
                    if temp_path is not None:
                        temp_path.unlink(missing_ok=True)
        return output, etag, cache_headers, None

    def thumbnail(self, task_id, request=None):
        output, etag, cache_headers, err = self._resolve_thumbnail_file(
            task_id, request, always_include_code=False
        )
        if err is not None:
            return err
        assert output is not None
        if request is not None and _etag_matches(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers=cache_headers)
        return FileResponse(output, media_type="image/jpeg", headers=cache_headers)

    def thumbnail_json(self, task_id: str, request: Request) -> JSONResponse:
        output, etag, cache_headers, err = self._resolve_thumbnail_file(
            task_id, request, always_include_code=True
        )
        if err is not None:
            return err
        assert output is not None
        raw = output.read_bytes()
        return JSONResponse(
            {
                "video_task_id": task_id,
                "media_type": "image/jpeg",
                "etag": etag,
                "size": len(raw),
                "data_b64": base64.b64encode(raw).decode("ascii"),
            },
            headers={"Cache-Control": "private, no-store" if "no-store" in cache_headers["Cache-Control"] else "private, max-age=300"},
        )

    @staticmethod
    def _read_media_chunk(path: Path, chunk_index: int) -> tuple[bytes, int, int] | None:
        total_size = path.stat().st_size
        total_chunks = max(1, math.ceil(total_size / _DASHBOARD_MEDIA_CHUNK_BYTES))
        if chunk_index < 0 or chunk_index >= total_chunks:
            return None
        offset = chunk_index * _DASHBOARD_MEDIA_CHUNK_BYTES
        with path.open("rb") as handle:
            handle.seek(offset)
            chunk = handle.read(_DASHBOARD_MEDIA_CHUNK_BYTES)
        return chunk, total_size, total_chunks

    def video_chunk_json(self, task_id: str, chunk_index: int, request: Request) -> JSONResponse:
        tasks_store, artifacts_store, ratings_store = self._stores(request)
        include_nsfw = include_nsfw_from_headers(request.headers)
        record = tela_history.read_task(tasks_store, task_id, read_client=self.executor.client)
        if not include_nsfw and tasks_store.is_record_nsfw(record, ratings_store):
            raise TaskNotFound(f"NOT_FOUND: {task_id}")
        self._authorize_record_for_caller(record, require_write=False)
        if record.status != "succeeded":
            return _error_response(
                request, "media_unavailable", 404, code="MEDIA_UNAVAILABLE", always_include_code=True
            )
        if uses_order_film(record):
            return JSONResponse({"error": "artifact_id_required"}, status_code=410,
                                headers={"Cache-Control": "no-store"})
        artifact_id = (record.delivery or {}).get("final_artifact_id") or record.artifact_id
        if artifact_id:
            artifact = artifacts_store.get(artifact_id, record.project_id)
            source_path = Path(artifacts_store.content_path(artifact))
            media_type = artifact.media_type or "video/mp4"
            digest = artifact.sha256
        else:
            return _error_response(
                request, "media_unavailable", 404, code="MEDIA_UNAVAILABLE", always_include_code=True
            )
        if not source_path.is_file():
            return _error_response(
                request, "media_unavailable", 404, code="MEDIA_UNAVAILABLE", always_include_code=True
            )
        sliced = self._read_media_chunk(source_path, chunk_index)
        if sliced is None:
            return _error_response(
                request, "chunk_out_of_range", 400, code="CHUNK_OUT_OF_RANGE", always_include_code=True
            )
        chunk_bytes, total_size, total_chunks = sliced
        return JSONResponse(
            {
                "video_task_id": task_id,
                "media_type": media_type,
                "sha256": digest,
                "size": total_size,
                "chunk_index": chunk_index,
                "total_chunks": total_chunks,
                "data_b64": base64.b64encode(chunk_bytes).decode("ascii"),
            },
            headers={"Cache-Control": "private, no-store" if _shared_result(record) else "private, max-age=300"},
        )

    def _find_owning_task_for_artifact(self, tasks_store: TaskStore, artifact_id: str) -> TaskRecord | None:
        direct = tasks_store.find_by_artifact_or_task(artifact_id)
        if direct is not None:
            return direct
        for rec in h3_history.merge(self.records(tasks_store), best_effort=True,
                                    read_client=self.executor.client, output_id=artifact_id):
            if artifact_id == rec.artifact_id:
                return rec
            req = rec.request or {}
            if artifact_id in {
                req.get("source_video_artifact_id"),
                req.get("audio_artifact_id"),
                req.get("character_image_artifact_id"),
                req.get("source_artifact_id"),
            }:
                return rec
            refs = req.get("references")
            if isinstance(refs, dict):
                for items in refs.values():
                    if isinstance(items, list) and any(
                        isinstance(it, dict) and it.get("artifact_id") == artifact_id for it in items
                    ):
                        return rec
            ref_mapping = req.get("reference_mapping")
            if isinstance(ref_mapping, list) and any(
                isinstance(it, dict) and it.get("artifact_id") == artifact_id for it in ref_mapping
            ):
                return rec
        return None

    def artifact_chunk_json(self, artifact_id: str, chunk_index: int, request: Request) -> JSONResponse:
        tasks_store, artifacts_store, ratings_store = self._stores(request)
        include_nsfw = include_nsfw_from_headers(request.headers)
        artifact = artifacts_store.get(artifact_id)
        if private_execution_cache(artifact.operation):
            raise ArtifactNotFound("private execution cache")
        if artifact.operation.startswith("videoh3."):
            try:
                owner = h3_history.output_owner(artifact, read_client=self.executor.client)
            except RuntimeError:
                return _error_response(request, "history_unavailable", 503, code="HISTORY_UNAVAILABLE",
                                       always_include_code=True)
            if owner is None:
                raise ArtifactNotFound("shot_not_found")
        else:
            owner = self._find_owning_task_for_artifact(tasks_store, artifact_id)
        caller = CALLER.get() or {}
        caller_org = str(caller.get("organization_id") or "").strip() if isinstance(caller, dict) else ""
        if owner is not None:
            if not include_nsfw and tasks_store.is_record_nsfw(owner, ratings_store):
                raise ArtifactNotFound(f"NOT_FOUND: {artifact_id}")
            self._authorize_record_for_caller(owner, require_write=False)
            if private_order_output(owner, artifact_id):
                return JSONResponse({"error": "artifact_id_required"}, status_code=410,
                                    headers={"Cache-Control": "no-store"})
            if artifact.project_id != owner.project_id:
                raise ArtifactNotFound("artifact_project_mismatch")
        else:
            if caller_org:
                raise ArtifactNotFound(f"NOT_FOUND: {artifact_id}")
            if not include_nsfw and ratings_store.is_nsfw(artifact_id):
                raise ArtifactNotFound(f"NOT_FOUND: {artifact_id}")
        source_path = Path(artifacts_store.content_path(artifact))
        if not source_path.is_file():
            raise ArtifactNotFound(f"NOT_FOUND: {artifact_id}")
        sliced = self._read_media_chunk(source_path, chunk_index)
        if sliced is None:
            return _error_response(
                request, "chunk_out_of_range", 400, code="CHUNK_OUT_OF_RANGE", always_include_code=True
            )
        chunk_bytes, total_size, total_chunks = sliced
        return JSONResponse(
            {
                "artifact_id": artifact.artifact_id,
                "media_type": artifact.media_type or "application/octet-stream",
                "sha256": artifact.sha256,
                "size": total_size,
                "chunk_index": chunk_index,
                "total_chunks": total_chunks,
                "data_b64": base64.b64encode(chunk_bytes).decode("ascii"),
            },
            headers={"Cache-Control": "private, no-store" if _shared_result(owner) else "private, max-age=300"},
        )

    def prewarm_thumbnail(self, task_id: str, request: Request | None = None) -> None:
        try:
            self.thumbnail(task_id, request)
        except Exception:
            pass

    def cleanup_tasks(
        self,
        request: Request,
        *,
        clean_unknown: bool = True,
        clean_failed: bool = False,
        clean_cancelled: bool = False,
        failed_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        from . import operator_forward

        tasks_store, _, _ = self._stores(request)
        authorized_records = self._filter_authorized_records(
            h3_history.merge(self.records(tasks_store), best_effort=True)
        )
        now = datetime.now(UTC)
        recovered_ids: list[str] = []
        cleaned_unknown_ids: list[str] = []
        cleaned_failed_ids: list[str] = []
        cleaned_cancelled_ids: list[str] = []
        retained_order_ids: list[str] = []
        skipped_ids: list[str] = []

        if clean_unknown:
            unknown_records = [r for r in authorized_records if _is_cleanup_unknown_record(r, now=now)]
            still_unknown_local: list[TaskRecord] = []
            remote_unknown_items: list[tuple[str, str]] = []
            for rec in unknown_records:
                if rec.video_task_id.startswith("vec-"):
                    effective_status = rec.status
                    try:
                        checked = operator_forward.status(rec.video_task_id, project_id=rec.project_id)
                        if isinstance(checked, dict) and checked.get("status"):
                            effective_status = str(checked["status"])
                    except Exception:
                        pass
                    if effective_status == "succeeded":
                        recovered_ids.append(rec.video_task_id)
                        continue
                    if effective_status in {"queued", "running"}:
                        try:
                            canceled = operator_forward.status(
                                rec.video_task_id, project_id=rec.project_id, action="cancel"
                            )
                            if isinstance(canceled, dict) and canceled.get("status"):
                                effective_status = str(canceled["status"])
                        except Exception:
                            pass
                    if effective_status == "succeeded":
                        recovered_ids.append(rec.video_task_id)
                    else:
                        remote_unknown_items.append((rec.video_task_id, effective_status))
                    continue

                current = rec
                if tasks_store is self.executor.tasks and rec.runtime_stage != "canceling":
                    try:
                        self.executor.status(rec.video_task_id)
                    except Exception:
                        pass
                    try:
                        current = tasks_store.get(rec.video_task_id)
                    except TaskNotFound:
                        continue
                if current.status == "succeeded":
                    recovered_ids.append(current.video_task_id)
                else:
                    still_unknown_local.append(current)

            for rec in still_unknown_local:
                if rec.service == "comfyui" and rec.status not in {"succeeded", "failed", "cancelled"}:
                    settled = self.executor.comfyui.cancel(rec) if tasks_store is self.executor.tasks else rec
                    if settled.status not in {"succeeded", "failed", "cancelled"}:
                        skipped_ids.append(rec.video_task_id)
                        continue
                try:
                    tasks_store.delete_task(rec.video_task_id, allow_cleanup_unknown=True)
                    cleaned_unknown_ids.append(rec.video_task_id)
                except TaskNotFound:
                    pass
                except TaskConflict as exc:
                    if str(exc) == "generation_order_retained":
                        retained_order_ids.append(rec.video_task_id)
                    skipped_ids.append(rec.video_task_id)
                except Exception:
                    skipped_ids.append(rec.video_task_id)

            if remote_unknown_items:
                removed_remote = h3_history.remove(remote_unknown_items)
                for tid, _ in remote_unknown_items:
                    if tid in removed_remote:
                        cleaned_unknown_ids.append(tid)
                    else:
                        skipped_ids.append(tid)

        if clean_failed:
            # Older clients do not confirm Tela IDs. Never expand their cleanup scope.
            tela_ids = {tid for tid in failed_ids or () if tid.startswith("tela-")}
            if tela_ids:
                removed = tela_history.remove_selected(tela_ids, read_client=self.executor.client)
                cleaned_failed_ids.extend(sorted(removed))
                skipped_ids.extend(sorted(tela_ids - removed))

            remote_failed_items: list[tuple[str, str]] = []
            for rec in authorized_records:
                if rec.status != "failed" or rec.video_task_id.startswith("tela-"):
                    continue
                if failed_ids is not None and rec.video_task_id not in failed_ids:
                    continue
                if rec.video_task_id.startswith("vec-"):
                    remote_failed_items.append((rec.video_task_id, rec.status))
                    continue
                try:
                    tasks_store.delete_task(rec.video_task_id)
                    cleaned_failed_ids.append(rec.video_task_id)
                except TaskNotFound:
                    pass
                except TaskConflict as exc:
                    if str(exc) == "generation_order_retained":
                        retained_order_ids.append(rec.video_task_id)
                    skipped_ids.append(rec.video_task_id)
                except Exception:
                    skipped_ids.append(rec.video_task_id)
            if remote_failed_items:
                removed_remote = h3_history.remove(remote_failed_items)
                for tid, _ in remote_failed_items:
                    if tid in removed_remote:
                        cleaned_failed_ids.append(tid)
                    else:
                        skipped_ids.append(tid)

        if clean_cancelled:
            remote_cancelled_items: list[tuple[str, str]] = []
            for rec in authorized_records:
                if rec.status != "cancelled":
                    continue
                if rec.video_task_id.startswith("vec-"):
                    remote_cancelled_items.append((rec.video_task_id, rec.status))
                    continue
                try:
                    tasks_store.delete_task(rec.video_task_id)
                    cleaned_cancelled_ids.append(rec.video_task_id)
                except TaskNotFound:
                    pass
                except TaskConflict as exc:
                    if str(exc) == "generation_order_retained":
                        retained_order_ids.append(rec.video_task_id)
                    skipped_ids.append(rec.video_task_id)
                except Exception:
                    skipped_ids.append(rec.video_task_id)
            if remote_cancelled_items:
                removed_remote = h3_history.remove(remote_cancelled_items)
                for tid, _ in remote_cancelled_items:
                    if tid in removed_remote:
                        cleaned_cancelled_ids.append(tid)
                    else:
                        skipped_ids.append(tid)

        return {
            "ok": True,
            "recovered_count": len(recovered_ids),
            "cleaned_unknown_count": len(cleaned_unknown_ids),
            "cleaned_failed_count": len(cleaned_failed_ids),
            "cleaned_cancelled_count": len(cleaned_cancelled_ids),
            "retained_order_count": len(retained_order_ids),
            "skipped_count": len(skipped_ids),
            "recovered_task_ids": recovered_ids,
            "cleaned_unknown_task_ids": cleaned_unknown_ids,
            "cleaned_failed_task_ids": cleaned_failed_ids,
            "cleaned_cancelled_task_ids": cleaned_cancelled_ids,
            "retained_order_task_ids": retained_order_ids,
            "skipped_task_ids": skipped_ids,
        }

    async def _handle_cleanup(self, request: Request) -> Response:
        raw = await request.body()
        if raw:
            try:
                body = json.loads(raw)
            except Exception:
                return _error_response(request, "invalid_json", 400, code="INVALID_JSON")
            if not isinstance(body, dict):
                return _error_response(request, "invalid_json", 400, code="INVALID_JSON")
        else:
            body = {}
        clean_unknown = bool(body.get("clean_unknown", True))
        clean_failed = bool(body.get("clean_failed", False))
        clean_cancelled = bool(body.get("clean_cancelled", False))
        if not clean_unknown and not clean_failed and not clean_cancelled:
            return _error_response(request, "empty_cleanup_selection", 400, code="EMPTY_CLEANUP_SELECTION")
        ids = body.get("failed_ids")
        if "failed_ids" in body and (not isinstance(ids, list) or not all(isinstance(t, str) for t in ids)):
            return _error_response(request, "invalid_failed_ids", 400, code="INVALID_ARGUMENT")
        result = await run_in_threadpool(
            lambda: self.cleanup_tasks(
                request,
                clean_unknown=clean_unknown,
                clean_failed=clean_failed,
                clean_cancelled=clean_cancelled,
                failed_ids=set(ids) if ids is not None else None,
            )
        )
        return JSONResponse(result)

    async def endpoint(self, request: Request):
        wujie_json_route = False
        try:
            action = request.url.path
            if action.startswith("/video/"):
                action = action[len("/video"):]
            wujie_json_route = (
                action in {"/api/dashboard/query", "/api/tasks/query"}
                or action.endswith("/thumbnail-json")
                or "/video-chunk/" in action
                or ("/api/artifacts/" in action and "/chunk/" in action)
            )
            if action.startswith(("/api/dashboard", "/api/tasks", "/api/artifacts/", "/api/orders/")):
                _require_history_identity()
            if action == "/api/artifacts/import":
                return _error_response(request, "artifact_id_required", 410, code="ARTIFACT_ID_REQUIRED", always_include_code=True)
            if action == "/api/model-catalog":
                value = self.executor.catalog_view()
            elif action == "/api/capabilities":
                value = self.executor.capabilities()
            elif action == "/api/dashboard" and request.method == "GET":
                value = await run_in_threadpool(self.snapshot, request)
            elif action == "/api/dashboard/query" and request.method == "POST":
                raw = await request.body()
                if len(raw) > 65536:
                    return _error_response(request, "request_too_large", 413, code="REQUEST_TOO_LARGE", always_include_code=True)
                params_body = json.loads(raw) if raw else {}
                if not isinstance(params_body, dict):
                    raise ValueError("invalid query payload")
                value = await run_in_threadpool(self.snapshot, request, params_body)
            elif action == "/api/tasks/stats":
                value = await run_in_threadpool(self.task_stats_api, request)
            elif action == "/api/tasks" and request.method == "GET":
                value = await run_in_threadpool(self.list_tasks_api, request)
            elif action == "/api/tasks/query" and request.method == "POST":
                raw = await request.body()
                if len(raw) > 65536:
                    return _error_response(request, "request_too_large", 413, code="REQUEST_TOO_LARGE", always_include_code=True)
                params_body = json.loads(raw) if raw else {}
                if not isinstance(params_body, dict):
                    raise ValueError("invalid query payload")
                value = await run_in_threadpool(self.list_tasks_api, request, params_body)
            elif action.endswith("/thumbnail-json"):
                return await run_in_threadpool(self.thumbnail_json, request.path_params["task_id"], request)
            elif action.endswith("/thumbnail"):
                return await run_in_threadpool(self.thumbnail, request.path_params["task_id"], request)
            elif "/video-chunk/" in action and request.method == "GET":
                chunk_idx = int(request.path_params["chunk_index"])
                return await run_in_threadpool(
                    self.video_chunk_json, request.path_params["task_id"], chunk_idx, request
                )
            elif "/api/artifacts/" in action and "/chunk/" in action and request.method == "GET":
                chunk_idx = int(request.path_params["chunk_index"])
                return await run_in_threadpool(
                    self.artifact_chunk_json, request.path_params["artifact_id"], chunk_idx, request
                )
            elif action.endswith(("/order/recover", "/order/revalidate", "/order/original", "/order/corrected", "/order/read", "/order/correct")):
                tasks_store, _, ratings_store = self._stores(request)
                record = tasks_store.get(request.path_params["task_id"])
                if (tasks_store is not self.executor.tasks or record.service not in NATIVE_CHANNELS | {"higgsfield", "google-flow"} or
                        (not include_nsfw_from_headers(request.headers) and
                         tasks_store.is_record_nsfw(record, ratings_store))):
                    raise TaskNotFound("order_not_found")
                await run_in_threadpool(self._authorize_record_for_caller, record, require_write=request.method == "POST" and not action.endswith("/read"))
                adapter = order_adapter(self.executor, record)
                from .order_delivery import order_receipt
                if action.endswith(("/original", "/corrected")):
                    result = await run_in_threadpool(order_receipt, adapter, record, action.rsplit("/", 1)[1])
                    return JSONResponse(result, headers={"Cache-Control": "private, no-store"})
                from .generation_orders import action as order_action
                body = await request.json()
                if not isinstance(body, dict):
                    raise ValueError("invalid_order_action")
                if action.endswith(("/correct", "/read")):
                    from .order_delivery import correct, read_legacy_correction
                    if action.endswith("/correct"):
                        result = await run_in_threadpool(correct, adapter, record.video_task_id, body)
                    else:
                        if set(body) == {"version", "sha256"}:
                            result = await run_in_threadpool(order_receipt, adapter, record, body["version"])
                            if result["sha256"] != body["sha256"]:
                                raise TaskConflict("version_changed")
                        elif body.get("version") == "corrected":
                            result = await run_in_threadpool(read_legacy_correction, adapter, record, body, self._read_media_chunk)
                        else:
                            return JSONResponse({"error":"artifact_id_required"}, status_code=410,
                                                headers={"Cache-Control":"no-store"})
                    return JSONResponse(dashboard_order(result), headers={"Cache-Control": "private, no-store"})
                if not isinstance(body, dict) or set(body) != {"operation_id"}:
                    raise ValueError("invalid_order_action")
                value = await run_in_threadpool(order_action, adapter, record.video_task_id,
                                                action.rsplit("/", 1)[1], body["operation_id"])
                value = dashboard_order(value)
            elif action.endswith(("/content", "/receipt")):
                tasks_store, _, ratings_store = self._stores(request)
                record = await run_in_threadpool(tela_history.read_task, tasks_store, request.path_params["task_id"],
                                                 read_client=self.executor.client)
                include_nsfw = include_nsfw_from_headers(request.headers)
                if (not uses_order_film(record) or
                        (not include_nsfw and
                         tasks_store.is_record_nsfw(record, ratings_store))):
                    raise TaskNotFound("order_not_found")
                await run_in_threadpool(self._authorize_record_for_caller, record, require_write=False)
                if action.endswith("/content"):
                    return JSONResponse({"error": "artifact_id_required"}, status_code=410,
                                        headers={"Cache-Control": "no-store"})
                try:
                    if record.status != "succeeded" or (not station_shot(record) and not (record.provider_state or {}).get("content_ref")):
                        raise ShotPending("result_not_ready")
                    value = await run_in_threadpool(self._checked_film, record, ratings_store, include_nsfw)
                except ShotPending:
                    return JSONResponse({"error": "result_not_ready"}, status_code=409,
                                        headers={"Cache-Control": "no-store"})
                return JSONResponse(value, headers={"Cache-Control": "no-store"})
            elif request.method == "GET":
                value = await run_in_threadpool(self.detail, request.path_params["task_id"], request)
            elif action == "/api/tasks/cleanup" and request.method == "POST":
                return await self._handle_cleanup(request)
            elif request.method == "DELETE" or action.endswith("/delete"):
                task_id = request.path_params["task_id"]
                if task_id == "_cleanup":
                    return await self._handle_cleanup(request)
                def _delete():
                    tasks_store, _, _ = self._stores(request)
                    if task_id.startswith("tela-"):
                        rec = tela_history.get(tasks_store, task_id, read_client=self.executor.client)
                        self._authorize_record_for_caller(rec, require_write=True)
                        if task_id not in tela_history.remove_one(rec, read_client=self.executor.client):
                            raise TaskConflict("task_remove_rejected")
                        return {"status": "deleted", "video_task_id": task_id}
                    if task_id.startswith("vec-"):
                        rec = h3_history.get(tasks_store, task_id)
                        self._authorize_record_for_caller(rec, require_write=True)
                        removed = h3_history.remove([(rec.video_task_id, rec.status)], rec.project_id)
                        if rec.video_task_id not in removed:
                            raise TaskConflict("task_remove_rejected")
                        return {"status": "deleted", "video_task_id": rec.video_task_id}
                    rec = tasks_store.get(task_id)
                    self._authorize_record_for_caller(rec, require_write=True)
                    if rec.service == "comfyui" and rec.status not in {"succeeded", "failed", "cancelled"}:
                        settled = self.executor.comfyui.cancel(rec) if tasks_store is self.executor.tasks else rec
                        if settled.status not in {"succeeded", "failed", "cancelled"}:
                            return {
                                "_conflict_pending": True,
                                "code": "TASK_CANCEL_PENDING",
                                "error": "task_cancel_pending",
                                "status": settled.status,
                                "stage": settled.runtime_stage,
                                "video_task_id": task_id,
                            }
                    return tasks_store.delete_task(task_id)
                value = await run_in_threadpool(_delete)
                if isinstance(value, dict) and value.pop("_conflict_pending", False):
                    if not _is_studio_proxied(request):
                        value.pop("code", None)
                    return JSONResponse(value, status_code=409)
            elif action.endswith("/result"):
                def result():
                    tasks_store, _, ratings_store = self._stores(request)
                    include_nsfw = include_nsfw_from_headers(request.headers)
                    record = tasks_store.get(request.path_params["task_id"])
                    if not include_nsfw and tasks_store.is_record_nsfw(record, ratings_store):
                        raise TaskNotFound(f"NOT_FOUND: {request.path_params['task_id']}")
                    self._authorize_record_for_caller(record, require_write=False)
                    self.executor.result(request.path_params["task_id"])
                    self.prewarm_thumbnail(request.path_params["task_id"], request)
                    return self.detail(request.path_params["task_id"], request)
                value = await run_in_threadpool(result)
            else:
                body = bytearray()
                async for chunk in request.stream():
                    body.extend(chunk)
                    if len(body) > 65536:
                        return _error_response(request, "request_too_large", 413, code="REQUEST_TOO_LARGE")
                if action.endswith('/title'):
                    inputs = TitleUpdate.model_validate_json(body)
                    task_id = request.path_params['task_id']
                    def _authorize_title():
                        tasks_store, _, _ = self._stores(request)
                        record = self._editable_record(tasks_store, task_id)
                        return tasks_store, record
                    if inputs.expected_title_revision is not None and not task_id.startswith(("vec-", "tela-")):
                        await run_in_threadpool(_authorize_title)
                        naming = await run_in_threadpool(
                            titles.rename,
                            self.executor,
                            task_id,
                            title=inputs.title,
                            expected_title_revision=inputs.expected_title_revision,
                        )
                    else:
                        def _rename_simple():
                            tasks_store, record = _authorize_title()
                            revision = inputs.expected_title_revision
                            if revision is None:
                                revision = titles.project(tasks_store, record)["title_revision"]
                            return titles.update(tasks_store, record, inputs.title, revision)
                        naming = await run_in_threadpool(_rename_simple)
                    value = {'video_task_id': task_id, **naming}
                elif action.endswith('/content-rating'):
                    inputs = ContentRatingUpdate.model_validate_json(body or b"{}")
                    act = inputs.action.strip().lower()
                    if act not in {"mark", "clear"}:
                        raise ValueError("action must be 'mark' or 'clear'")
                    task_id = request.path_params["task_id"]
                    actor_user_id = (
                        request.headers.get("X-User-Id")
                        or request.headers.get("X-VF-User-Id")
                        or "dashboard_user"
                    ).strip() or "dashboard_user"
                    reason_text = (inputs.reason or inputs.note or ("manual_mark_nsfw" if act == "mark" else "manual_clear")).strip()
                    def _update_rating():
                        tasks_store, _, ratings_store = self._stores(request)
                        record = self._editable_record(tasks_store, task_id)
                        vids = tasks_store.task_version_ids(record)
                        target_vids = vids if vids else [record.video_task_id]
                        for vid in target_vids:
                            if act == "mark":
                                ratings_store.mark_rating(
                                    version_id=vid,
                                    project_id=record.project_id,
                                    task_id=record.video_task_id,
                                    actor_user_id=actor_user_id,
                                    reason=reason_text,
                                )
                            else:
                                ratings_store.clear_rating(
                                    version_id=vid,
                                    project_id=record.project_id,
                                    task_id=record.video_task_id,
                                    actor_user_id=actor_user_id,
                                    note=reason_text,
                                )
                        new_rating = "nsfw" if act == "mark" else "general"
                        return {
                            "status": "ok",
                            "video_task_id": record.video_task_id,
                            "content_rating": new_rating,
                        }
                    value = await run_in_threadpool(_update_rating)
                else:
                    inputs = Submission.model_validate_json(body)
                    if workflow_control(inputs.workflow_params):
                        return _error_response(request, "unsupported_parameter", 400, code="UNSUPPORTED_PARAMETER",
                                               always_include_code=wujie_json_route)
                    effective_route = (
                        "comfyui"
                        if inputs.route == "local" and isinstance(inputs.model, str) and inputs.model.strip().startswith("comfyui:")
                        else self.executor.runtime_route
                        if inputs.route == "h3"
                        and "h3" not in self.executor.runtime_routes
                        and self.executor.runtime_route in {"h3-fasth3", "h3-singularity"}
                        else inputs.route
                    )
                    service = ("comfyui" if effective_route == "comfyui" else
                               effective_route if effective_route in {"higgsfield", "google-flow", "apimart", "jimeng"} else "google" if effective_route == "google" else "grok" if effective_route == "grok" else "fal" if effective_route == "fal" else
                               "h3-sol" if effective_route.startswith("h3-sol") else
                               "h3-fasth3" if effective_route == "h3-fasth3" else
                               "h3-singularity" if effective_route == "h3-singularity" else "h3")
                    if service not in {"comfyui", "h3", "h3-sol", "h3-fasth3", "h3-singularity", "fal", "grok", "google", "google-flow", "higgsfield", "apimart", "jimeng"}:
                        return _error_response(request, "service_not_connected", 409, code="SERVICE_NOT_CONNECTED")
                    if service == "comfyui" and not self.executor.comfyui.configured():
                        return _error_response(request, "service_not_connected", 409, code="SERVICE_NOT_CONNECTED")
                    if service == "fal" and not self.executor.fal.connected():
                        return _error_response(request, "service_not_connected", 409, code="SERVICE_NOT_CONNECTED")
                    if service == "h3-sol":
                        selected_route = effective_route
                        route_config = self.executor.runtime_routes.get(selected_route)
                        route_requires_token = route_config is not None and route_config["requires_token"]
                        if (route_config is None and not (self.executor.sol_url and self.executor.sol_token)) or (route_requires_token and not self.executor.sol_token):
                            return _error_response(request, "service_not_connected", 409, code="SERVICE_NOT_CONNECTED")
                    if service == "h3-fasth3":
                        if (effective_route not in self.executor.runtime_routes and effective_route != self.executor.runtime_route) or not self.executor.fasth3_token:
                            return _error_response(request, "service_not_connected", 409, code="SERVICE_NOT_CONNECTED")
                    if service == "h3-singularity":
                        if (effective_route not in self.executor.runtime_routes and effective_route != self.executor.runtime_route) or not self.executor.singularity_token:
                            return _error_response(request, "service_not_connected", 409, code="SERVICE_NOT_CONNECTED")
                    kwargs = inputs.model_dump()
                    kwargs["route"] = effective_route
                    kwargs = await run_in_threadpool(bind_dashboard_references, self.executor, kwargs)
                    record, naming = await run_in_threadpool(titles.create, self.executor, **kwargs)
                    caller = CALLER.get() or {}
                    caller_org = str(caller.get("organization_id") or "").strip() if isinstance(caller, dict) else ""
                    caller_user = str(caller.get("user_id") or "").strip() if isinstance(caller, dict) else ""
                    if caller_org and not record.authority:
                        record = await run_in_threadpool(
                            self.executor.tasks.update,
                            record,
                            authority={"organization_id": caller_org, **({"user_id": caller_user} if caller_user else {})},
                        )
                    value = {**self._public_task(record, self.executor.tasks), **naming}
            return JSONResponse(value, headers={"Cache-Control": "no-store"})
        except ChannelError as error:
            status = error.http_status if type(error.http_status) is int and 400 <= error.http_status <= 599 else 400
            return _error_response(
                request,
                error.public(),
                status,
                code="CHANNEL_ERROR",
                always_include_code=wujie_json_route,
                headers={"Cache-Control": "no-store"},
            )
        except (TaskNotFound, ArtifactNotFound):
            return _error_response(request, "not_found", 404, code="NOT_FOUND", always_include_code=wujie_json_route)
        except PermissionError:
            return _error_response(request, "permission_denied", 403, code="PERMISSION_DENIED", always_include_code=wujie_json_route)
        except titles.TitleConflict:
            return _error_response(request, "title_conflict", 409, code="TITLE_CONFLICT", always_include_code=wujie_json_route)
        except TaskConflict:
            return _error_response(request, "idempotency_conflict", 409, code="IDEMPOTENCY_CONFLICT", always_include_code=wujie_json_route)
        except (ValidationError, ValueError, KeyError, TypeError, ContentRatingError):
            return _error_response(request, "invalid_request", 400, code="INVALID_REQUEST", always_include_code=wujie_json_route)
        except (ExecutionError, ArtifactError, httpx.HTTPError):
            return _error_response(request, "upstream_operation_failed", 502, code="UPSTREAM_OPERATION_FAILED", always_include_code=wujie_json_route)
        except Exception:
            logging.getLogger(__name__).warning("Dashboard operation failed")
            return _error_response(request, "operation_failed", 500, code="OPERATION_FAILED", always_include_code=wujie_json_route)

    async def internal_dashboard_declaration(self, request: Request) -> Response:
        bundle = await run_in_threadpool(build_wujie_dashboard_bundle)
        return Response(
            content=bundle["declaration_bytes"],
            media_type="application/json",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )

    async def internal_dashboard_index(self, request: Request) -> Response:
        bundle = await run_in_threadpool(build_wujie_dashboard_bundle)
        return Response(
            content=bundle["index_bytes"],
            media_type="application/json",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )

    async def internal_dashboard_asset(self, request: Request) -> Response:
        raw_rel = str(request.path_params.get("asset_path") or "").strip().lstrip("/")
        if not raw_rel or "\\" in raw_rel or ".." in raw_rel.split("/"):
            return JSONResponse(
                {"code": "ASSET_NOT_FOUND", "error": "asset_not_found"},
                status_code=404,
                headers={"Cache-Control": "no-store"},
            )
        bundle = await run_in_threadpool(build_wujie_dashboard_bundle)
        content = bundle["assets"].get(raw_rel)
        if content is None:
            return JSONResponse(
                {"code": "ASSET_NOT_FOUND", "error": "asset_not_found"},
                status_code=404,
                headers={"Cache-Control": "no-store"},
            )
        ext = Path(raw_rel).suffix.lower()
        media_type = _WUJIE_ALLOWED_ASSET_MIMES.get(ext, "application/octet-stream")
        return Response(
            content=content,
            media_type=media_type,
            headers={
                "Cache-Control": "private, max-age=300",
                "X-Content-Type-Options": "nosniff",
            },
        )

    def routes(self):
        from .member_dashboard import MemberDashboard
        members = MemberDashboard(self)
        async def shell(request):
            if request.url.path.endswith("/"):
                return RedirectResponse("../dashboard")
            if request.query_params.get("embed") == "1":
                return FileResponse(STATIC / "dashboard.html", headers={"Cache-Control": "no-store"})
            entry = DIST / "index.html" if (DIST / "index.html").is_file() else STATIC / "dashboard.html"
            return FileResponse(entry, headers={"Cache-Control": "no-store"})

        async def task_shell(request):
            return FileResponse(STATIC / "task-detail.html", headers={"Cache-Control": "no-store"})

        async def asset(request):
            name = request.path_params["name"]
            for directory in (DIST, STATIC):
                if not directory.is_dir():
                    continue
                root = directory.resolve()
                candidate = (root / name).resolve()
                if (candidate == root or root in candidate.parents) and candidate.is_file():
                    return FileResponse(candidate, headers={"Cache-Control": "no-cache"})
            return JSONResponse({"error": "not_found"}, status_code=404)

        return [*self.resources.routes(), *members.routes(),
                Route("/internal/dashboard/declaration", self.internal_dashboard_declaration, methods=["GET"]),
                Route("/video/internal/dashboard/declaration", self.internal_dashboard_declaration, methods=["GET"]),
                Route("/internal/dashboard/index", self.internal_dashboard_index, methods=["GET"]),
                Route("/video/internal/dashboard/index", self.internal_dashboard_index, methods=["GET"]),
                Route("/internal/dashboard/assets/{asset_path:path}", self.internal_dashboard_asset, methods=["GET"]),
                Route("/video/internal/dashboard/assets/{asset_path:path}", self.internal_dashboard_asset, methods=["GET"]),
                Route("/dashboard", shell), Route("/dashboard/", shell),
                Route("/dashboard/frontend/{name:path}", asset),
                Route("/dashboard/static/{name:path}", asset),
                Route("/dashboard/tasks/{task_id:str}", task_shell),
                Route("/api/dashboard", self.endpoint), Route("/video/api/dashboard", self.endpoint),
                Route("/api/dashboard/query", self.endpoint, methods=["POST"]),
                Route("/video/api/dashboard/query", self.endpoint, methods=["POST"]),
                Route("/api/capabilities", self.endpoint), Route("/video/api/capabilities", self.endpoint),
                Route("/api/model-catalog", self.endpoint), Route("/video/api/model-catalog", self.endpoint),
                Route("/api/tasks", self.endpoint, methods=["GET", "POST"]),
                Route("/video/api/tasks", self.endpoint, methods=["GET", "POST"]),
                Route("/api/tasks/query", self.endpoint, methods=["POST"]),
                Route("/video/api/tasks/query", self.endpoint, methods=["POST"]),
                Route("/api/tasks/stats", self.endpoint, methods=["GET"]),
                Route("/video/api/tasks/stats", self.endpoint, methods=["GET"]),
                Route("/api/tasks/cleanup", self.endpoint, methods=["POST"]),
                Route("/video/api/tasks/cleanup", self.endpoint, methods=["POST"]),
                Route("/api/tasks/{task_id:str}", self.endpoint, methods=["GET", "DELETE"]),
                Route("/video/api/tasks/{task_id:str}", self.endpoint, methods=["GET", "DELETE"]),
                Route("/api/tasks/{task_id:str}/delete", self.endpoint, methods=["POST"]),
                Route("/video/api/tasks/{task_id:str}/delete", self.endpoint, methods=["POST"]),
                Route("/api/tasks/{task_id:str}/content-rating", self.endpoint, methods=["POST"]),
                Route("/video/api/tasks/{task_id:str}/content-rating", self.endpoint, methods=["POST"]),
                Route("/api/tasks/{task_id:str}/thumbnail", self.endpoint),
                Route("/video/api/tasks/{task_id:str}/thumbnail", self.endpoint),
                Route("/api/tasks/{task_id:str}/thumbnail-json", self.endpoint, methods=["GET"]),
                Route("/video/api/tasks/{task_id:str}/thumbnail-json", self.endpoint, methods=["GET"]),
                Route("/api/tasks/{task_id:str}/video-chunk/{chunk_index:str}", self.endpoint, methods=["GET"]),
                Route("/video/api/tasks/{task_id:str}/video-chunk/{chunk_index:str}", self.endpoint, methods=["GET"]),
                *[Route(prefix + "/tasks/{task_id:str}/order/" + kind, self.endpoint,
                        methods=["GET" if kind in ("original","corrected") else "POST"])
                  for prefix in ("/api", "/video/api") for kind in ("recover", "revalidate", "original", "corrected", "correct", "read")],
                Route("/api/tasks/{task_id:str}/receipt", self.endpoint),
                Route("/video/api/tasks/{task_id:str}/receipt", self.endpoint),
                Route("/api/tasks/{task_id:str}/content", self.endpoint),
                Route("/video/api/tasks/{task_id:str}/content", self.endpoint),
                Route("/api/tasks/{task_id:str}/result", self.endpoint, methods=["POST"]),
                Route("/video/api/tasks/{task_id:str}/result", self.endpoint, methods=["POST"]),
                Route("/api/tasks/{task_id:str}/title", self.endpoint, methods=["POST"]),
                Route("/video/api/tasks/{task_id:str}/title", self.endpoint, methods=["POST"]),
                Route("/api/artifacts/{artifact_id:str}/chunk/{chunk_index:str}", self.endpoint, methods=["GET"]),
                Route("/video/api/artifacts/{artifact_id:str}/chunk/{chunk_index:str}", self.endpoint, methods=["GET"]),
                Route("/api/artifacts/import", self.endpoint, methods=["POST"]),
                Route("/video/api/artifacts/import", self.endpoint, methods=["POST"])]
