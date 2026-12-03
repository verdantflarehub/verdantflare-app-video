from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import contextvars
import json
import logging
import os
import subprocess
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route
from starlette.concurrency import run_in_threadpool

from .artifacts import ArtifactError, ArtifactNotFound
from .channel_errors import ChannelError
from .content_rating import ContentRatingError, ContentRatingStore, include_nsfw_from_headers
from .executor import ExecutionError
from .resources import Resources
from .tasks import TaskConflict, TaskNotFound, TaskRecord, TaskStore
from .collection import public_collection
from . import titles
from .project_labels import project_options

_PACKAGE_FRONTEND = Path(__file__).parent.parent / "frontend"
_WORKSPACE_FRONTEND = Path.cwd() / "services" / "video-mcp-server" / "frontend"
STATIC = _WORKSPACE_FRONTEND if (_WORKSPACE_FRONTEND / "dist").is_dir() else _PACKAGE_FRONTEND
DIST = STATIC / "dist"


class Reference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    artifact_id: str
    purpose: str = Field(min_length=1, max_length=256)


class References(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    images: list[Reference] = Field(default_factory=list, max_length=9)
    videos: list[Reference] = Field(default_factory=list, max_length=3)
    audios: list[Reference] = Field(default_factory=list, max_length=3)


class Submission(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    project_id: str = Field(min_length=1, max_length=64)
    idempotency_key: str = Field(min_length=1, max_length=128)
    title: object = None
    model: str | None = None
    route: str = Field(min_length=1, max_length=64)
    prompt: str = Field(min_length=1, max_length=16000)
    duration_seconds: int = Field(ge=1, le=15)
    aspect_ratio: str | None = None
    quality_profile: str | None = None
    mode: str | None = None
    resolution: str | None = None
    postprocess: dict[str, object] | None = None
    channel_account_id: str | None = Field(default=None, max_length=36)
    budget_limit: str | None = Field(default=None, max_length=32)
    workflow_params: dict[str, object] | None = None
    references: References


class ImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    project_id: str
    source_url: str = Field(max_length=4096)
    filename: str = Field(max_length=128)
    expected_sha256: str = Field(min_length=64, max_length=64)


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
    local = {"h3", "h3-sol", "h3-vdn", "h3-fasth3", "h3-singularity", "minimax-h3-sol-ref2va",
             "h3-character-swap", "h3-regenerate-2k", "h3-latent-upscale", "sr", "interpolate", "regenerate_2k", "character_swap", "lipsync", "depth", "world_reconstruct", "route_a_worldmirror2", "comfyui", "local"}
    return "local" if route in local else route or "unknown"


def channel_label(channel):
    return {"local": "本地", "google-flow": "Google Flow", "higgsfield": "Higgsfield", "fal": "fal.ai",
            "grok": "xAI", "google": "Google", "unknown": "未记录渠道"}.get(channel, channel)


def task_presentation(record, catalog=None):
    """UI labels only: keep provider identifiers and stored requests unchanged."""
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
    local = {"h3", "h3-sol", "h3-vdn", "h3-fasth3", "h3-singularity"}
    generating = record.service in local | {"comfyui", "fal", "grok", "google", "google-flow", "higgsfield"}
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
    mode = record.request.get("mode")
    if not mode and (record.service in local or model == "minimax-h3-ref2va"):
        mode = "ref2va"
    code, explanation = modes.get(mode, (None, None)) if generating else (None, None)
    return {"is_generation": generating, "channel_id": channel,
            "model_label": label if generating else None,
            "channel_label": channel_label(channel) if (generating or local_channel) else None,
            "channel_icon": "local" if local_channel else (route if generating and route in {"higgsfield", "google-flow"} else None),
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
    sanitized_delivery = (
        {k: v for k, v in record.delivery.items() if not str(k).startswith("_")}
        if isinstance(record.delivery, dict)
        else None
    )
    media = record.media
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
    if record.service == "lipsync":
        swap_fields = {key: record.request.get(key) for key in (
            "source_video_artifact_id", "source_video_sha256", "audio_artifact_id", "audio_sha256")}
        for key, default in (("inference_steps", 20), ("guidance_scale", 1.5),
                             ("seed", 1247), ("audio_mix_mode", "driver_wav")):
            swap_fields[key] = record.request.get(key, default)
    if record.service == "character_swap":
        swap_fields = {key: record.request.get(key) for key in (
            "source_artifact_id", "source_sha256", "character_image_artifact_id", "character_image_sha256")}
        for key, default in (("character_lora_version", "v1.5"), ("lora_strength", 1.0),
                             ("turbo_variant", "fl2v_turbo_8step"), ("resolution_preset", "768p")):
            swap_fields[key] = record.request.get(key, default)
        swap_fields["resolution"] = record.request.get("resolution") or swap_fields["resolution_preset"]
    return {**naming, "video_task_id": record.video_task_id, "project_id": record.project_id,
            "idempotency_key": record.idempotency_key, "service": record.service, "route": record.runtime_route or record.request.get("route"),
            "model": model, "presentation": task_presentation(record, catalog),
            "mode": record.request.get("mode"), "resolution": record.request.get("resolution"),
            "quality_profile": record.request.get("quality_profile"), "grid_mode": grid_mode,
            "needs_attention": record.runtime_stage == "submission_unknown" or bool(record.error),
            "progress": (record.provider_state or {}).get("progress"),
            "gpu_queue": gpu_queue,
            **({"admission_reconciliation": admission_reconciliation} if admission_reconciliation is not None else {}),
            "prompt": record.request.get("prompt", ""),
            "duration_seconds": record.request.get("duration_seconds"),
            "aspect_ratio": record.request.get("aspect_ratio"),
            "seed": record.request.get("seed", None if record.service in {"fal", "grok", "google", "comfyui"} else 7),
            "status": record.status, "created_at": record.created_at, "updated_at": record.updated_at,
            "completed_at": record.completed_at or (record.updated_at if record.status in {"succeeded", "failed", "cancelled"} else None),
            "artifact_id": (record.delivery or {}).get("final_artifact_id") or record.artifact_id,
            "media": media, "delivery": sanitized_delivery, "error": record.error, "collection": public_collection(record),
            "input_digest": record.input_digest, "execution_instance_id": record.execution_instance_id, "association_source": "runtime" if record.execution_instance_id else None, "runtime_stage": record.runtime_stage,
            "dispatched_at": record.dispatched_at, "timing": record.timing, "runtime_metrics": record.runtime_metrics,
            **swap_fields, **ui_fields}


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

    def _filter_authorized_records(self, records):
        # Deduplicate authorization checks by (service, project_id, org_id, gateway_flag)
        # so N records in the same project perform 1 RPC instead of N serial RPCs.
        auth_groups: dict[tuple, TaskRecord] = {}
        record_keys: list[tuple[TaskRecord, tuple | None]] = []
        for record in records:
            if record.service in {"higgsfield", "google-flow"}:
                org_id = (record.authority or {}).get("organization_id") if isinstance(record.authority, dict) else None
                key = (record.service, record.project_id, org_id)
                auth_groups.setdefault(key, record)
                record_keys.append((record, key))
            elif record.service == "fal":
                org_id = record.request.get("organization_id")
                is_gw = bool(self.executor.fal._gateway_record(record))
                key = ("fal", record.project_id, org_id, is_gw)
                auth_groups.setdefault(key, record)
                record_keys.append((record, key))
            else:
                record_keys.append((record, None))

        if not auth_groups:
            return records

        def _check_one(rep: TaskRecord) -> bool:
            try:
                if rep.service in {"higgsfield", "google-flow"}:
                    self.member_adapter(rep).authorize_record(rep)
                elif rep.service == "fal":
                    self.executor.fal.authorize_record(rep)
                return True
            except (PermissionError, ValueError, httpx.HTTPError, ExecutionError):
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
                    try:
                        results[key] = fut.result()
                    except Exception:
                        results[key] = False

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
                parsed = TaskRecord.model_validate_json(path.read_text())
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
            if record.status not in {"queued", "running"}:
                continue
            channel_pending = record.service == 'fal' and self.executor.fal._channel_record(record)
            if not (record.runtime_task_id or channel_pending or record.service in {"depth", "sr", "interpolate", "regenerate_2k", "world_reconstruct", "h3-fasth3", "h3-singularity", "grok", "google", "google-flow", "higgsfield", "comfyui"}):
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
            if record.service == 'fal' and self.executor.fal._channel_record(record):
                continue  # The channel ledger resolves unknown acceptance by the original operation key.
            pstate = record.provider_state or {}
            if (record.error or {}).get("code") == "gpu_admission_reconciliation_required":
                continue
            if pstate.get("gpu_dispatched") is False and (
                isinstance(pstate.get("_gpu_lease"), dict) or bool(pstate.get("waiting_reason"))
            ):
                continue
            if record.status == "queued" and not record.runtime_task_id and record.service not in {"depth", "sr", "interpolate", "regenerate_2k", "world_reconstruct", "grok", "google", "google-flow", "higgsfield", "comfyui"}:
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

    def snapshot(self, request):
        tasks_store, _, ratings_store = self._stores(request)
        include_nsfw = include_nsfw_from_headers(request.headers)
        query = request.query_params
        page = max(1, int(query.get("page", "1")))
        size = max(1, min(100, int(query.get("page_size", "24"))))
        records = self.records(tasks_store)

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

        channel_filter = query.get("channel", "all")
        project_filter = query.get("project_id", "all")
        service_filter = query.get("service", "all")
        search = query.get("q", "").casefold()
        status_filter = query.get("status", "all")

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
        counts = {s: 0 for s in ("queued", "running", "succeeded", "failed", "cancelled", "unknown")}
        for r in filtered:
            if r.status in counts:
                counts[r.status] += 1
            if _is_cleanup_unknown_record(r, now=now):
                counts["unknown"] += 1

        if status_filter == "unknown":
            filtered = [r for r in filtered if _is_cleanup_unknown_record(r, now=now)]
        elif status_filter != "all":
            filtered = [r for r in filtered if r.status == status_filter]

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
        return {"tasks": page_rows, "total": len(filtered), "page": page,
                "page_size": size, "projects": projects, "project_options": options, "channels": channels, "counts": counts,
                "completion_times": completion_times,
                "average_elapsed_seconds": round(sum(elapsed)/len(elapsed), 1) if elapsed else None,
                "services": dict(self.services), "grok_capability": self.executor.grok.capability(),
                "synced_at": self.synced_at, "sync_errors": self.sync_errors}

    def list_tasks_api(self, request):
        tasks_store, _, ratings_store = self._stores(request)
        include_nsfw = include_nsfw_from_headers(request.headers)
        query = request.query_params
        project_id = query.get("project_id")
        service = query.get("service")
        route = query.get("route")
        status = query.get("status")
        limit = max(1, min(200, int(query.get("limit", "50"))))
        offset = max(0, int(query.get("offset", "0")))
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
        return tasks_store.get_stats(
            project_id=project_id,
            include_nsfw=include_nsfw,
            ratings_store=ratings_store,
        )

    def detail(self, task_id, request=None):
        tasks_store, artifacts_store, ratings_store = self._stores(request)
        include_nsfw = include_nsfw_from_headers(request.headers) if request is not None else False
        record = tasks_store.get(task_id)
        if not include_nsfw and tasks_store.is_record_nsfw(record, ratings_store):
            raise TaskNotFound(f"NOT_FOUND: {task_id}")
        if record.service in {"higgsfield", "google-flow"}:
            self.member_adapter(record).authorize_record(record)
        if record.service == "fal":
            self.executor.fal.authorize_record(record)
        value = self._public_task(record, tasks_store)
        value["task_id"] = record.video_task_id
        value.update(tasks_store.record_ui_fields(record, ratings_store, can_write=True))
        value["runtime_version"] = record.runtime_version or self.executor.runtime_version
        value["references"] = []
        references = record.request.get("references", {})
        if record.service == "lipsync":
            references = {
                "videos": [{"artifact_id": record.request["source_video_artifact_id"], "purpose": "源视频"}],
                "audios": [{"artifact_id": record.request["audio_artifact_id"], "purpose": "驱动干声 WAV"}],
            }
            value["reference_limits"] = {"images": 0, "videos": 1, "audios": 1}
        if record.service == "character_swap":
            references = {"images": [{"artifact_id": record.request["character_image_artifact_id"],
                                      "purpose": "目标角色参考图 <Picture 1>"}],
                          "videos": [{"artifact_id": record.request["source_artifact_id"],
                                      "purpose": "源视频 <Video 1>"}]}
            value["reference_limits"] = {"images": 1, "videos": 1, "audios": 0}
        for kind, items in references.items():
            for item in items:
                try:
                    artifact = artifacts_store.get(item["artifact_id"], record.project_id)
                    value["references"].append({"kind": kind, "purpose": item["purpose"], **artifact.model_dump()})
                except (ArtifactError, ValueError):
                    value["references"].append({"kind": kind, "purpose": item["purpose"], "unavailable": True})
        artifact_id = (record.delivery or {}).get("final_artifact_id") or record.artifact_id
        if artifact_id:
            value["artifact"] = artifacts_store.get(artifact_id, record.project_id).model_dump()
        if record.service in {"higgsfield", "google-flow"} and record.status == "succeeded":
            value.update(self.member_adapter(record).public_result(record))
        return value

    def member_adapter(self, record):
        return self.executor.google_flow if record.service == "google-flow" else self.executor.higgsfield

    def thumbnail(self, task_id, request=None):
        tasks_store, artifacts_store, ratings_store = self._stores(request)
        include_nsfw = include_nsfw_from_headers(request.headers) if request is not None else False
        record = tasks_store.get(task_id)
        if not include_nsfw and tasks_store.is_record_nsfw(record, ratings_store):
            raise TaskNotFound(f"NOT_FOUND: {task_id}")
        if record.service in {"higgsfield", "google-flow"}:
            self.member_adapter(record).authorize_record(record)
        if record.service == "fal":
            self.executor.fal.authorize_record(record)
        if record.status != "succeeded":
            return JSONResponse({"error": "preview_unavailable"}, status_code=404)
        native = record.service in {"higgsfield", "google-flow"}
        artifact_id = (record.delivery or {}).get("final_artifact_id") or record.artifact_id
        if native:
            digest = (record.media or {}).get("sha256")
            if not digest:
                return JSONResponse({"error": "preview_unavailable"}, status_code=404)
            try:
                source_path = self.member_adapter(record).content_path(record)
            except (ArtifactNotFound, FileNotFoundError):
                return JSONResponse({"error": "preview_unavailable"}, status_code=404)
            except (ExecutionError, ArtifactError, OSError, ValueError):
                return JSONResponse({"error": "preview_extraction_failed"}, status_code=422)
        else:
            if not artifact_id:
                return JSONResponse({"error": "preview_unavailable"}, status_code=404)
            try:
                artifact = artifacts_store.get(artifact_id, record.project_id)
                if not (artifact.media_type or "").startswith("video/"):
                    return JSONResponse({"error": "preview_unavailable"}, status_code=404)
                source_path = artifacts_store.content_path(artifact)
                digest = artifact.sha256
            except (ArtifactNotFound, FileNotFoundError):
                return JSONResponse({"error": "preview_unavailable"}, status_code=404)
            except (ArtifactError, OSError, ValueError):
                return JSONResponse({"error": "preview_extraction_failed"}, status_code=422)
        if not Path(source_path).is_file():
            return JSONResponse({"error": "preview_unavailable"}, status_code=404)
        directory = artifacts_store.root / "previews"
        output = directory / f"{digest}.jpg"
        etag = f'"{digest}-v1"'
        cache_headers = {
            "Cache-Control": "private, max-age=2592000, immutable",
            "ETag": etag,
        }
        # Lock-free fast path on disk cache hit.
        if _is_valid_jpeg(output):
            if request is not None and _etag_matches(request.headers.get("if-none-match"), etag):
                return Response(status_code=304, headers=cache_headers)
            return FileResponse(output, media_type="image/jpeg", headers=cache_headers)

        directory.mkdir(parents=True, exist_ok=True)
        with self._get_thumb_lock(digest):
            if not _is_valid_jpeg(output):
                temp_path = None
                try:
                    with self._ffmpeg_sem:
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
                except (subprocess.SubprocessError, OSError, ValueError):
                    output.unlink(missing_ok=True)
                    return JSONResponse({"error": "preview_extraction_failed"}, status_code=422)
                finally:
                    if temp_path is not None:
                        temp_path.unlink(missing_ok=True)
        if request is not None and _etag_matches(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers=cache_headers)
        return FileResponse(output, media_type="image/jpeg", headers=cache_headers)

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
    ) -> dict[str, Any]:
        tasks_store, _, _ = self._stores(request)
        authorized_records = self._filter_authorized_records(self.records(tasks_store))
        now = datetime.now(UTC)
        recovered_ids: list[str] = []
        cleaned_unknown_ids: list[str] = []
        cleaned_failed_ids: list[str] = []
        cleaned_cancelled_ids: list[str] = []
        skipped_ids: list[str] = []

        if clean_unknown:
            unknown_records = [r for r in authorized_records if _is_cleanup_unknown_record(r, now=now)]
            still_unknown: list[TaskRecord] = []
            for rec in unknown_records:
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
                    still_unknown.append(current)

            for rec in still_unknown:
                if rec.service == "comfyui" and rec.status not in {"succeeded", "failed", "cancelled"}:
                    settled = self.executor.comfyui.cancel(rec) if tasks_store is self.executor.tasks else rec
                    if settled.status not in {"succeeded", "failed", "cancelled"}:
                        skipped_ids.append(rec.video_task_id)
                        continue
                try:
                    tasks_store.delete_task(rec.video_task_id)
                    cleaned_unknown_ids.append(rec.video_task_id)
                except TaskNotFound:
                    pass
                except Exception:
                    skipped_ids.append(rec.video_task_id)

        if clean_failed:
            for rec in authorized_records:
                if rec.status != "failed":
                    continue
                try:
                    tasks_store.delete_task(rec.video_task_id)
                    cleaned_failed_ids.append(rec.video_task_id)
                except TaskNotFound:
                    pass
                except Exception:
                    skipped_ids.append(rec.video_task_id)

        if clean_cancelled:
            for rec in authorized_records:
                if rec.status != "cancelled":
                    continue
                try:
                    tasks_store.delete_task(rec.video_task_id)
                    cleaned_cancelled_ids.append(rec.video_task_id)
                except TaskNotFound:
                    pass
                except Exception:
                    skipped_ids.append(rec.video_task_id)

        return {
            "ok": True,
            "recovered_count": len(recovered_ids),
            "cleaned_unknown_count": len(cleaned_unknown_ids),
            "cleaned_failed_count": len(cleaned_failed_ids),
            "cleaned_cancelled_count": len(cleaned_cancelled_ids),
            "skipped_count": len(skipped_ids),
            "recovered_task_ids": recovered_ids,
            "cleaned_unknown_task_ids": cleaned_unknown_ids,
            "cleaned_failed_task_ids": cleaned_failed_ids,
            "cleaned_cancelled_task_ids": cleaned_cancelled_ids,
            "skipped_task_ids": skipped_ids,
        }

    async def _handle_cleanup(self, request: Request) -> Response:
        raw = await request.body()
        if raw:
            try:
                body = json.loads(raw)
            except Exception:
                return JSONResponse({"error": "invalid_json"}, status_code=400)
            if not isinstance(body, dict):
                return JSONResponse({"error": "invalid_json"}, status_code=400)
        else:
            body = {}
        clean_unknown = bool(body.get("clean_unknown", True))
        clean_failed = bool(body.get("clean_failed", False))
        clean_cancelled = bool(body.get("clean_cancelled", False))
        if not clean_unknown and not clean_failed and not clean_cancelled:
            return JSONResponse({"error": "empty_cleanup_selection"}, status_code=400)
        result = await run_in_threadpool(
            lambda: self.cleanup_tasks(
                request,
                clean_unknown=clean_unknown,
                clean_failed=clean_failed,
                clean_cancelled=clean_cancelled,
            )
        )
        return JSONResponse(result)

    async def endpoint(self, request: Request):
        try:
            action = request.url.path
            if action.startswith("/video/"):
                action = action[len("/video"):]
            if action == "/api/model-catalog":
                value = self.executor.catalog_view()
            elif action == "/api/capabilities":
                value = self.executor.capabilities()
            elif action == "/api/dashboard":
                value = await run_in_threadpool(self.snapshot, request)
            elif action == "/api/tasks/stats":
                value = await run_in_threadpool(self.task_stats_api, request)
            elif action == "/api/tasks" and request.method == "GET":
                value = await run_in_threadpool(self.list_tasks_api, request)
            elif action.endswith("/thumbnail"):
                return await run_in_threadpool(self.thumbnail, request.path_params["task_id"], request)
            elif action.endswith("/content"):
                tasks_store, _, ratings_store = self._stores(request)
                include_nsfw = include_nsfw_from_headers(request.headers)
                record = tasks_store.get(request.path_params["task_id"])
                if not include_nsfw and tasks_store.is_record_nsfw(record, ratings_store):
                    return JSONResponse({"error": "not_found"}, status_code=404)
                if record.service not in {"higgsfield", "google-flow"}:
                    return JSONResponse({"error": "not_found"}, status_code=404)
                path = await run_in_threadpool(self.member_adapter(record).content_path, record)
                digest = (record.media or {}).get("sha256") or record.video_task_id
                etag = f'"{digest}"'
                cache_headers = {
                    "Cache-Control": "private, max-age=2592000, immutable",
                    "ETag": etag,
                }
                if _etag_matches(request.headers.get("if-none-match"), etag):
                    return Response(status_code=304, headers=cache_headers)
                return FileResponse(path, media_type="video/mp4", filename=record.video_task_id + ".mp4",
                                    headers=cache_headers)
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
                    rec = tasks_store.get(task_id)
                    if rec.service == "comfyui" and rec.status not in {"succeeded", "failed", "cancelled"}:
                        settled = self.executor.comfyui.cancel(rec) if tasks_store is self.executor.tasks else rec
                        if settled.status not in {"succeeded", "failed", "cancelled"}:
                            return {
                                "_conflict_pending": True,
                                "error": "task_cancel_pending",
                                "status": settled.status,
                                "stage": settled.runtime_stage,
                                "video_task_id": task_id,
                            }
                    return tasks_store.delete_task(task_id)
                value = await run_in_threadpool(_delete)
                if isinstance(value, dict) and value.pop("_conflict_pending", False):
                    return JSONResponse(value, status_code=409)
            elif action.endswith("/result"):
                def result():
                    tasks_store, _, ratings_store = self._stores(request)
                    include_nsfw = include_nsfw_from_headers(request.headers)
                    record = tasks_store.get(request.path_params["task_id"])
                    if not include_nsfw and tasks_store.is_record_nsfw(record, ratings_store):
                        raise TaskNotFound(f"NOT_FOUND: {request.path_params['task_id']}")
                    if record.service == "comfyui":
                        import os
                        from .delivery import CALLER
                        if CALLER.get() is not None or os.getenv("VIDEO_PROJECT_SERVICE_URL", "").strip():
                            self.executor.comfyui.authorize_record(record, require_write=False)
                    if record.service in {"higgsfield", "google-flow"}:
                        self.member_adapter(record).authorize_record(record)
                    if record.service == "fal":
                        self.executor.fal.authorize_record(record)
                    self.executor.result(request.path_params["task_id"])
                    self.prewarm_thumbnail(request.path_params["task_id"], request)
                    return self.detail(request.path_params["task_id"], request)
                value = await run_in_threadpool(result)
            else:
                body = bytearray()
                async for chunk in request.stream():
                    body.extend(chunk)
                    if len(body) > 65536:
                        return JSONResponse({"error": "request_too_large"}, status_code=413)
                if action.endswith('/title'):
                    inputs = TitleUpdate.model_validate_json(body)
                    task_id = request.path_params['task_id']
                    if inputs.expected_title_revision is not None:
                        naming = await run_in_threadpool(
                            titles.rename,
                            self.executor,
                            task_id,
                            title=inputs.title,
                            expected_title_revision=inputs.expected_title_revision,
                        )
                    else:
                        def _rename_simple():
                            tasks_store, _, _ = self._stores(request)
                            record = tasks_store.get(task_id)
                            current = titles.project(tasks_store, record)
                            return titles.update(tasks_store, record, inputs.title, current["title_revision"])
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
                        record = tasks_store.get(task_id)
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
                elif action == "/api/artifacts/import":
                    inputs = ImportRequest.model_validate_json(body)
                    artifact = await run_in_threadpool(self.executor.import_asset, **inputs.model_dump())
                    value = artifact.model_dump()
                else:
                    inputs = Submission.model_validate_json(body)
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
                               effective_route if effective_route in {"higgsfield", "google-flow"} else "google" if effective_route == "google" else "grok" if effective_route == "grok" else "fal" if effective_route == "fal" else
                               "h3-sol" if effective_route.startswith("h3-sol") else
                               "h3-fasth3" if effective_route == "h3-fasth3" else
                               "h3-singularity" if effective_route == "h3-singularity" else "h3")
                    if service not in {"comfyui", "h3", "h3-sol", "h3-fasth3", "h3-singularity", "fal", "grok", "google", "google-flow", "higgsfield"}:
                        return JSONResponse({"error": "service_not_connected"}, status_code=409)
                    if service == "comfyui" and not self.executor.comfyui.configured():
                        return JSONResponse({"error": "service_not_connected"}, status_code=409)
                    if service == "fal" and not self.executor.fal.connected():
                        return JSONResponse({"error": "service_not_connected"}, status_code=409)
                    if service == "h3-sol":
                        selected_route = effective_route
                        route_config = self.executor.runtime_routes.get(selected_route)
                        route_requires_token = route_config is not None and route_config["requires_token"]
                        if (route_config is None and not (self.executor.sol_url and self.executor.sol_token)) or (route_requires_token and not self.executor.sol_token):
                            return JSONResponse({"error": "service_not_connected"}, status_code=409)
                    if service == "h3-fasth3":
                        if (effective_route not in self.executor.runtime_routes and effective_route != self.executor.runtime_route) or not self.executor.fasth3_token:
                            return JSONResponse({"error": "service_not_connected"}, status_code=409)
                    if service == "h3-singularity":
                        if (effective_route not in self.executor.runtime_routes and effective_route != self.executor.runtime_route) or not self.executor.singularity_token:
                            return JSONResponse({"error": "service_not_connected"}, status_code=409)
                    kwargs = inputs.model_dump(exclude={"model"})
                    kwargs["route"] = effective_route
                    record, naming = await run_in_threadpool(titles.create, self.executor, model=inputs.model, **kwargs)
                    value = {**self._public_task(record, self.executor.tasks), **naming}
            return JSONResponse(value, headers={"Cache-Control": "no-store"})
        except ChannelError as error:
            status = error.http_status if type(error.http_status) is int and 400 <= error.http_status <= 599 else 400
            return JSONResponse({"error": error.public()}, status_code=status, headers={"Cache-Control": "no-store"})
        except (TaskNotFound, ArtifactNotFound):
            return JSONResponse({"error": "not_found"}, status_code=404)
        except PermissionError:
            return JSONResponse({"error": "permission_denied"}, status_code=403)
        except titles.TitleConflict:
            return JSONResponse({"error": "title_conflict"}, status_code=409)
        except TaskConflict:
            return JSONResponse({"error": "idempotency_conflict"}, status_code=409)
        except (ValidationError, ValueError, KeyError, TypeError, ContentRatingError):
            return JSONResponse({"error": "invalid_request"}, status_code=400)
        except (ExecutionError, ArtifactError, httpx.HTTPError):
            return JSONResponse({"error": "upstream_operation_failed"}, status_code=502)
        except Exception:
            logging.getLogger(__name__).warning("Dashboard operation failed")
            return JSONResponse({"error": "operation_failed"}, status_code=500)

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

        return [*self.resources.routes(), *members.routes(), Route("/dashboard", shell), Route("/dashboard/", shell),
                Route("/dashboard/frontend/{name:path}", asset),
                Route("/dashboard/static/{name:path}", asset),
                Route("/dashboard/tasks/{task_id:str}", task_shell),
                Route("/api/dashboard", self.endpoint), Route("/video/api/dashboard", self.endpoint),
                Route("/api/capabilities", self.endpoint), Route("/video/api/capabilities", self.endpoint),
                Route("/api/model-catalog", self.endpoint), Route("/video/api/model-catalog", self.endpoint),
                Route("/api/tasks", self.endpoint, methods=["GET", "POST"]),
                Route("/video/api/tasks", self.endpoint, methods=["GET", "POST"]),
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
                Route("/api/tasks/{task_id:str}/content", self.endpoint),
                Route("/video/api/tasks/{task_id:str}/content", self.endpoint),
                Route("/api/tasks/{task_id:str}/result", self.endpoint, methods=["POST"]),
                Route("/video/api/tasks/{task_id:str}/result", self.endpoint, methods=["POST"]),
                Route("/api/tasks/{task_id:str}/title", self.endpoint, methods=["POST"]),
                Route("/video/api/tasks/{task_id:str}/title", self.endpoint, methods=["POST"]),
                Route("/api/artifacts/import", self.endpoint, methods=["POST"])]
