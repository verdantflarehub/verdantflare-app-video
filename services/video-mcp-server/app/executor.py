from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import mimetypes
import os
import re
import subprocess
import tempfile
import threading
import time
import uuid
import ssl
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from urllib.parse import unquote, urlsplit

import httpx

from .artifacts import MAX_ARTIFACT_BYTES, ArtifactRecord, ArtifactStore, require_filename, require_project_id
from .channel_errors import MESSAGES
from .gpu_lease import (
    SCHEDULER_CONSUMER_SPECS,
    EngineConcurrencyGate,
    GpuCoordinator,
    LeaseBusy,
    LocalGpuStageSlot,
    SchedulerError,
    SchedulerLeaseClient,
    is_lease_granted,
)
from .regenerate import (
    H3_PROFILE_NFE,
    ROUTE_QUALITY_PROFILE,
    route_quality_profile,
)
from .tasks import TaskConflict, TaskRecord, TaskStore

SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
MEDIA_TYPES = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
    ".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4",
    ".mp4": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm",
}
H3_DURATION_TOLERANCE_MS = 1000
MAX_INLINE_IMAGE_BYTES = 3 * 1024 * 1024
MODERN_H3_SERVICES = {"h3-fasth3", "h3-singularity"}
LOCAL_H3_SERVICES = {"h3", "h3-vdn", "h3-sol", *MODERN_H3_SERVICES}
LOCAL_GPU_SERVICES = LOCAL_H3_SERVICES | {"regenerate_2k", "character_swap", "lipsync", "interpolate", "sr", "depth", "h3-latent-upscale", "world_reconstruct"}
TERMINAL_TASK_STATUS = {"succeeded", "failed", "cancelled", "canceled"}
SAFE_H3_RUNTIME_ERROR_CODES = {
    "gpu_memory_occupancy_changed",
    "interrupted",
    "runtime_not_ready",
    "timeline_audio_latent_length_mismatch",
    "timeline_audio_duration_mismatch",
    "invalid_timeline_audio",
    "timeline_requires_one_audio_and_no_video",
    "timeline_requires_one_standalone_audio",
    "conflicting_timeline_audio",
    "invalid_timeline_conditioning",
    "first_frame_image_required",
    "first_frame_size_mismatch",
}
SAFE_RUNTIME_REJECT_CODES = SAFE_H3_RUNTIME_ERROR_CODES | {
    "stale_or_revoked_fencing_token",
    "lease_fence_conflict",
    "consumed_fencing_token",
    "invalid_fencing_token",
    "unknown_task_fence",
    "invalid_request_fields",
    "unsupported_model_or_task",
    "unsupported_aspect_ratio",
    "unsupported_audio_guidance",
    "unsupported_image_guidance",
    "quality_profile_not_available",
    "seconds_must_be_integer_4_to_15",
}


def _cancel_backoff_ready(provider_state: dict | None, now_epoch: float) -> bool:
    if not provider_state:
        return True
    next_at = provider_state.get("_next_cancel_retry_at")
    if not isinstance(next_at, (int, float)):
        return True
    return now_epoch >= float(next_at)


def _next_cancel_backoff_epoch(attempts: int, now_epoch: float) -> float:
    if attempts <= 1:
        return 0.0
    delay = min(10.0, 0.5 * (2 ** min(attempts - 2, 5)))
    return now_epoch + delay


class ExecutionError(RuntimeError):
    pass


def _check_media(command, **kwargs):
    try:
        return subprocess.run(command, check=True, capture_output=True, **kwargs)
    except (subprocess.SubprocessError, OSError) as error:
        raise ExecutionError("Generated video could not be probed or fully decoded") from error


def serialized(method):
    @wraps(method)
    def invoke(self, *args, **kwargs):
        with self._lock, self.tasks.exclusive():
            return method(self, *args, **kwargs)
    return invoke


def task_serialized(method):
    @wraps(method)
    def invoke(self, video_task_id, *args, **kwargs):
        # Submission still owns the global identity lock. A newly written task
        # must not be polled before its dispatch receipt has been persisted,
        # while already-running peers remain pollable so stage slots can settle.
        if method.__name__ == "status":
            root_executor = getattr(self, "executor", self)
            defer_fn = getattr(root_executor, "_should_defer_status", None)
            if defer_fn is not None:
                if defer_fn(video_task_id):
                    return self.tasks.get(video_task_id)
            else:
                if not self._lock.acquire(blocking=False):
                    return self.tasks.get(video_task_id)
                self._lock.release()
        # Status reads remain responsive while this task's result is downloading.
        with self.tasks.task_lock(video_task_id, blocking=method.__name__ != "status") as acquired:
            if not acquired:
                return self.tasks.get(video_task_id)
            return method(self, video_task_id, *args, **kwargs)
    return invoke


class VideoExecutor:
    def __init__(self, artifacts: ArtifactStore, tasks: TaskStore, client: httpx.Client | None = None) -> None:
        from .catalog import ModelCatalog
        self.catalog = ModelCatalog()
        self._lock = threading.RLock()
        self._state_guard = threading.Lock()
        self._reserving_count = 0
        self._submitting_tasks: set[str] = set()
        self.artifacts = artifacts
        self.tasks = tasks
        self.runtime_url = os.environ.get("H3_RUNTIME_URL", "http://video-minimax-h3:8000").rstrip("/")
        self.runtime_route = os.environ.get("H3_RUNTIME_ROUTE", "h3")
        self.runtime_routes = self._load_routes()
        self.runtime_artifact_url = os.environ.get("VIDEO_MCP_RUNTIME_BASE_URL", "http://video-mcp-server:8000").rstrip("/")
        self.sol_url = os.environ.get("H3_SOL_RUNTIME_URL", "").rstrip("/")
        self.sol_version = os.environ.get("H3_SOL_RUNTIME_VERSION", "video-minimax-h3-sol-v0.2.1")
        self.sol_route = os.environ.get("H3_SOL_RUNTIME_ROUTE", "minimax-h3-sol-ref2va")
        self.sol_token = os.environ.get("H3_SOL_RUNTIME_TOKEN", "")
        self.vdn_token = os.environ.get("H3_VDN_RUNTIME_TOKEN", "")
        self.fasth3_token = os.environ.get("H3_FASTH3_RUNTIME_TOKEN", "")
        self.singularity_token = os.environ.get("H3_SINGULARITY_RUNTIME_TOKEN", "")
        self.runtime_version = os.environ.get("H3_RUNTIME_VERSION", "video-minimax-h3-v0.3.4")
        self.allowed_origins = frozenset(x.strip() for x in os.environ.get("VIDEO_ASSET_IMPORT_ORIGINS", "").split(",") if x.strip())
        self.import_rewrites = json.loads(os.environ.get("VIDEO_ASSET_IMPORT_REWRITES", "{}"))
        if not isinstance(self.import_rewrites, dict):
            raise ValueError("VIDEO_ASSET_IMPORT_REWRITES must be an object")
        for source, target in self.import_rewrites.items():
            if not isinstance(source, str) or not isinstance(target, str) or not source.endswith("/") or not target.endswith("/"):
                raise ValueError("import rewrite prefixes must end with a slash")
            for value in (source, target):
                parsed = urlsplit(value)
                if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
                    raise ValueError("invalid import rewrite prefix")
        trust = ssl.create_default_context()
        if os.environ.get('VIDEO_PROJECT_CA_FILE'):
            trust.load_verify_locations(os.environ['VIDEO_PROJECT_CA_FILE'])
        self.client = client or httpx.Client(timeout=httpx.Timeout(connect=10, read=3600, write=600, pool=10), follow_redirects=False, verify=trust)
        from .character_swap import EngineJournal
        self.engine_journal = EngineJournal(self.tasks.db_path)
        self._engine_idle_observations = {}
        self._dispatch_wakeup = threading.Event()
        journal_dir = getattr(self.tasks, "root", None) or (
            Path(self.tasks.db_path).parent if getattr(self.tasks, "db_path", None) else None
        )
        self.scheduler = SchedulerLeaseClient.from_environment(
            holder_app_id="video-mcp",
            pending_releases_path=(Path(journal_dir) / "gpu_pending_releases.json") if journal_dir is not None else None,
        )
        self.gpu = GpuCoordinator.from_environment(scheduler_enabled=self.scheduler.enabled)
        self.stage_slot = LocalGpuStageSlot.from_environment(
            self.tasks,
            scheduler_enabled=self.scheduler.enabled,
        )
        self.engine_gate = EngineConcurrencyGate.from_environment(
            self.tasks,
            enabled=self.scheduler.enabled,
        )
        from .depth import DepthExecutor
        self.depth = DepthExecutor(self)
        from .world_reconstruct import WorldReconstructExecutor
        self.world_reconstruct = WorldReconstructExecutor(self)
        from .processing import ProcessingExecutor
        self.processing = {name: ProcessingExecutor(self, name) for name in ("sr", "interpolate", "regenerate_2k", "character_swap", "lipsync")}
        from .h3_latent import H3LatentExecutor
        self.processing["h3-latent-upscale"] = H3LatentExecutor(self)
        from .providers.fal import FalAdapter
        self.fal = FalAdapter(self)
        from .providers.grok import GrokVideoAdapter
        self.grok = GrokVideoAdapter(self)
        from .providers.google import GoogleVideoAdapter
        self.google = GoogleVideoAdapter(self)
        from .providers.higgsfield import HiggsfieldAdapter
        self.higgsfield = HiggsfieldAdapter(self)
        from .providers.google_flow import GoogleFlowAdapter
        self.google_flow = GoogleFlowAdapter(self)
        from .providers.comfyui import ComfyUIVideoAdapter
        self.comfyui = ComfyUIVideoAdapter(self)
        from .delivery import Delivery
        self.delivery = Delivery(self)
        from .collection import ResultCollector
        self.collector = ResultCollector(self)

    def _begin_reservation(self) -> None:
        with self._state_guard:
            self._reserving_count += 1

    def _end_reservation(self) -> None:
        with self._state_guard:
            self._reserving_count = max(0, self._reserving_count - 1)

    def _should_defer_status(self, video_task_id: str) -> bool:
        with self._state_guard:
            if self._reserving_count > 0 or video_task_id in self._submitting_tasks:
                return True
        if self._lock.acquire(blocking=False):
            self._lock.release()
            return False
        with self._state_guard:
            if self._submitting_tasks and self._reserving_count == 0:
                return False
        return True

    def _reconcile_slot_holder(self, holder_task_id: str, holder_service: str) -> None:
        try:
            if holder_service in self.processing:
                self.processing[holder_service].status(holder_task_id)
            elif holder_service == "depth":
                self.depth.status(holder_task_id)
            else:
                self.status(holder_task_id)
        except Exception:
            pass

    def probe_runtime_identity(self, runtime_url: str, headers: dict[str, str] | None = None) -> dict:
        if not runtime_url:
            return {}
        try:
            resp = self.client.get(f"{runtime_url.rstrip('/')}/health", headers=headers or {}, timeout=5)
            if resp.status_code == 200:
                body = resp.json()
                if isinstance(body, dict) and isinstance(body.get("runtime_identity"), dict):
                    return dict(body["runtime_identity"])
        except Exception:
            pass
        return {}

    @staticmethod
    def _has_concrete_runtime_identity(ident: dict | None) -> bool:
        if not isinstance(ident, dict):
            return False
        visible = ident.get("visible_gpu_uuids")
        if not isinstance(visible, list) or not any(str(u).strip() for u in visible):
            return False
        return (
            SchedulerLeaseClient._is_concrete_identity_value(ident.get("pod_uid"))
            and SchedulerLeaseClient._is_concrete_identity_value(ident.get("container_id"))
            and SchedulerLeaseClient._is_concrete_identity_value(ident.get("boot_id"))
        )

    @staticmethod
    def _is_lease_identity_bound(lease_doc: dict | None) -> bool:
        if not isinstance(lease_doc, dict):
            return False
        return (
            SchedulerLeaseClient._is_concrete_identity_value(lease_doc.get("pod_uid"))
            and SchedulerLeaseClient._is_concrete_identity_value(lease_doc.get("container_id"))
            and SchedulerLeaseClient._is_concrete_identity_value(lease_doc.get("boot_id"))
        )

    @staticmethod
    def _bound_lease_identity(lease_doc: dict | None) -> dict[str, str]:
        if not isinstance(lease_doc, dict):
            return {}
        return {
            key: str(lease_doc.get(key) or "").strip()
            for key in ("pod_uid", "container_id", "boot_id")
            if SchedulerLeaseClient._is_concrete_identity_value(lease_doc.get(key))
        }

    @staticmethod
    def _norm_pod_uid(value: object) -> str:
        return str(value or "").strip().lower().replace("_", "-")

    @staticmethod
    def _norm_container_id(value: object) -> str:
        clean = str(value or "").strip().lower()
        for prefix in ("containerd://", "docker://", "cri-o://"):
            if clean.startswith(prefix):
                clean = clean[len(prefix):].strip()
        return clean

    @classmethod
    def _is_bound_container_replaced(
        cls,
        bound_ident: dict[str, str],
        live_ident: dict[str, object],
    ) -> bool:
        if not bound_ident:
            return False
        if "pod_uid" in bound_ident and cls._norm_pod_uid(bound_ident["pod_uid"]) != cls._norm_pod_uid(live_ident.get("pod_uid")):
            return True
        if "container_id" in bound_ident and cls._norm_container_id(bound_ident["container_id"]) != cls._norm_container_id(live_ident.get("container_id")):
            return True
        if "boot_id" in bound_ident and bound_ident["boot_id"].strip() != str(live_ident.get("boot_id") or "").strip():
            return True
        return False

    @staticmethod
    def _is_authoritative_reclaim_proof(
        proof: dict | None,
        *,
        reclaim_mode: str,
        lease_id: str,
        fencing_token: int,
    ) -> bool:
        if not isinstance(proof, dict) or proof.get("reclaimed") is not True:
            return False
        if str(proof.get("revoked_lease_id") or "") != lease_id:
            return False
        try:
            consumed = int(proof.get("consumed_fencing_token") or 0)
            sup_pid = int(proof.get("supervisor_pid") or 0)
            sup_ticks = int(proof.get("supervisor_starttime_ticks") or 0)
        except (TypeError, ValueError):
            return False
        if fencing_token > 0 and consumed < fencing_token:
            return False
        if sup_pid <= 0 or sup_ticks <= 0:
            return False
        for id_key in ("sealed_pod_uid", "sealed_container_id", "sealed_boot_id"):
            if not SchedulerLeaseClient._is_concrete_identity_value(proof.get(id_key)):
                return False
        if reclaim_mode == "warm_idle_settled":
            try:
                active = int(proof.get("active_tasks", -1))
            except (TypeError, ValueError):
                return False
            return (
                proof.get("proof_source") == "receiver_guard"
                and proof.get("token_sealed") is True
                and active == 0
            )
        if reclaim_mode == "epoch_unload":
            try:
                epoch = int(proof.get("sealed_gpu_epoch") or 0)
            except (TypeError, ValueError):
                return False
            return epoch > 0
        return False

    def _resolve_service_runtime_target(
        self,
        service: str,
        record: TaskRecord | None = None,
    ) -> tuple[str, dict[str, str]]:
        if service == "h3-latent-upscale":
            latent = self.processing["h3-latent-upscale"]
            hdrs = {"Authorization": f"Bearer {latent.token}"} if getattr(latent, "token", "") else {}
            return latent.url, hdrs
        if service in self.processing:
            url, hdrs, _ = self.processing[service]._runtime_target(record)
            return url, dict(hdrs)
        if service == "depth":
            tok = os.environ.get("VIDEO_DEPTH_RUNTIME_TOKEN", "").strip()
            hdrs = {"Authorization": f"Bearer {tok}"} if tok else {}
            return self.depth.url, hdrs
        if service == "world_reconstruct":
            return self.world_reconstruct.url, {}
        route = self._record_route(record) if record is not None else None
        url, hdrs, _, _ = self.runtime(route)
        if record is not None and record.runtime_endpoint:
            url = record.runtime_endpoint
        return url, dict(hdrs)

    def fetch_receiver_reclaim_proof(
        self,
        service: str,
        record: TaskRecord | None,
        lease_doc: dict,
    ) -> tuple[dict | None, int | None]:
        lease_id = str(lease_doc.get("lease_id") or "")
        token = int(lease_doc.get("fencing_token") or 0)
        if not lease_id:
            return None, None
        spec = SCHEDULER_CONSUMER_SPECS.get(service, SCHEDULER_CONSUMER_SPECS["h3"])
        reclaim_mode = str(spec["reclaim_mode"])
        try:
            runtime_url, runtime_headers = self._resolve_service_runtime_target(service, record)
        except Exception:
            return None, None
        if not runtime_url:
            return None, None
        req_headers = dict(runtime_headers)
        if "Authorization" not in req_headers and self.scheduler.token:
            req_headers["Authorization"] = f"Bearer {self.scheduler.token}"
        try:
            resp = self.client.post(
                f"{runtime_url.rstrip('/')}/internal/v1/gpu-guard/reclaim",
                headers=req_headers,
                json={"lease_id": lease_id, "fencing_token": token,
                      "pod_uid": str(lease_doc.get("pod_uid") or ""),
                      "container_id": str(lease_doc.get("container_id") or ""),
                      "boot_id": str(lease_doc.get("boot_id") or "")},
                timeout=10,
            )
            if resp.status_code != 200:
                return None, None
            body = resp.json()
            if not isinstance(body, dict):
                return None, None
            proof = body.get("reclaim_proof") if isinstance(body.get("reclaim_proof"), dict) else body
            if not self._is_authoritative_reclaim_proof(
                proof,
                reclaim_mode=reclaim_mode,
                lease_id=lease_id,
                fencing_token=token,
            ):
                return None, None
            epoch_val = body.get("gpu_epoch") or proof.get("sealed_gpu_epoch")
            epoch_int = int(epoch_val) if isinstance(epoch_val, int) and epoch_val > 0 else None
            return dict(proof), epoch_int
        except Exception:
            return None, None

    @staticmethod
    def _extract_safe_runtime_reject_code(response: httpx.Response | None) -> str | None:
        if response is None:
            return None
        try:
            body = response.json()
        except Exception:
            return None
        if not isinstance(body, dict):
            return None
        candidates = [
            body.get("code"),
            body.get("detail"),
            (body.get("error") or {}).get("code") if isinstance(body.get("error"), dict) else None,
            (body.get("detail") or {}).get("code") if isinstance(body.get("detail"), dict) else None,
        ]
        for candidate in candidates:
            if isinstance(candidate, str) and candidate in SAFE_RUNTIME_REJECT_CODES:
                return candidate
        return None

    def _expired_scheduler_admission(self, record: TaskRecord, lease: dict) -> TaskRecord:
        """Stop admission without assuming an expired lease proves worker exit."""
        pstate = dict(record.provider_state or {})
        unstarted = (
            pstate.get("gpu_dispatched") is False
            and not record.runtime_task_id
            and not record.dispatched_at
            and pstate.get("worker_settled") is not False
            and pstate.get("_gpu_lease_owned") is not False
            and (lease.get("never_granted") is True or not any(
                SchedulerLeaseClient._is_concrete_identity_value(lease.get(key))
                for key in ("pod_uid", "container_id", "boot_id")
            ))
            and (record.error or {}).get("code") != "submission_unconfirmed"
            and ((record.error or {}).get("code") != "gpu_admission_reconciliation_required"
                 or lease.get("never_granted") is True)
        )
        pstate["_gpu_lease"] = dict(lease)
        pstate["lease_state"] = "expired"
        pstate["blocking_reason"] = lease.get("blocking_reason") or "lease_expired"
        pstate.pop("queue_position", None)
        pstate.pop("waiting_reason", None)
        error = {
            "code": "gpu_admission_expired" if unstarted else "gpu_admission_reconciliation_required",
            "message": (
                "GPU admission lease expired before dispatch; retry explicitly after capacity is available"
                if unstarted else
                "GPU admission lease expired; reconcile the original task before retrying"
            ),
            "retryable": unstarted,
            "stage": "gpu_admission",
            "reason": pstate["blocking_reason"],
        }
        updates = {"provider_state": pstate, "error": error}
        if unstarted:
            now_iso = datetime.now(UTC).isoformat()
            pstate["worker_settled"] = True
            pstate["admission_reconciliation"] = {
                "outcome": "never_granted_expired" if lease.get("never_granted") is True else "unstarted_unbound",
                "container_check": "never_granted" if lease.get("never_granted") is True else "not_bound",
                "runtime_task_found": False,
                "reason": pstate["blocking_reason"],
                "reconciled_at": now_iso,
            }
            updates["status"] = "failed"
            if record.delivery is not None:
                updates["delivery"] = {
                    **record.delivery, "status": "failed", "stage": "generation",
                    "error": error, "completed_at": now_iso,
                }
        # Do not release, renew, or recreate a terminal lease here. In particular,
        # bound/unknown work must keep its reconciliation and cancellation identity.
        return self.tasks.update(record, **updates)

    def _seal_expired_lease_on_runtime(
        self,
        runtime_url: str,
        runtime_headers: dict[str, str] | None,
        *,
        lease_id: str,
        fencing_token: int,
        expected_pod_uid: str,
        expected_container_id: str = "",
        expected_boot_id: str = "",
        require_worker_idle: bool = False,
    ) -> tuple[str, dict | None]:
        req_headers = dict(runtime_headers or {})
        if "Authorization" not in req_headers and self.scheduler.token:
            req_headers["Authorization"] = f"Bearer {self.scheduler.token}"
        try:
            resp = self.client.post(
                f"{runtime_url.rstrip('/')}/internal/v1/gpu-guard/reclaim",
                headers=req_headers,
                json={"lease_id": lease_id, "fencing_token": int(fencing_token),
                      "pod_uid": expected_pod_uid, "container_id": expected_container_id,
                      "boot_id": expected_boot_id},
                timeout=10,
            )
            if resp.status_code not in {200, 409}:
                return "fence_seal_unavailable", None
            if require_worker_idle and resp.status_code == 409:
                return "worker_active", None
            body = resp.json()
            if not isinstance(body, dict):
                return "fence_seal_unavailable", None
            container = body.get("detail") if resp.status_code == 409 and isinstance(body.get("detail"), dict) else body
            proof = container.get("reclaim_proof") if isinstance(container.get("reclaim_proof"), dict) else container
            if not isinstance(proof, dict):
                return "fence_seal_unavailable", None
            if proof.get("proof_source") != "receiver_guard" or proof.get("token_sealed") is not True:
                return "fence_seal_unavailable", None
            if lease_id and str(proof.get("revoked_lease_id") or "").strip() != lease_id:
                return "fence_seal_unavailable", None
            consumed = int(proof.get("consumed_fencing_token") or 0)
            if fencing_token > 0 and consumed < fencing_token:
                return "fence_seal_unavailable", None
            if expected_pod_uid and self._norm_pod_uid(proof.get("sealed_pod_uid")) != self._norm_pod_uid(expected_pod_uid):
                return "fence_seal_unavailable", None
            return "sealed", dict(proof)
        except Exception:
            return "fence_seal_unavailable", None

    def _probe_runtime_task_acceptance(
        self,
        record: TaskRecord,
        runtime_url: str,
        runtime_headers: dict[str, str],
    ) -> tuple[str, str, dict | None]:
        base = runtime_url.rstrip("/")
        if record.service in MODERN_H3_SERVICES:
            expected_prefix = "fasth3" if record.service == "h3-fasth3" else "singularity"
            try:
                if record.runtime_task_id:
                    resp = self.client.get(
                        f"{base}/v1/videos/{record.runtime_task_id}",
                        headers=runtime_headers,
                        timeout=10,
                    )
                    if resp.status_code == 404:
                        return "runtime_task_missing", "", None
                    if resp.status_code != 200:
                        return "runtime_unreachable", "", None
                    body = resp.json()
                    if not isinstance(body, dict):
                        return "invalid_runtime_response", "", None
                    return "accepted", record.runtime_task_id, body
                resp = self.client.get(
                    f"{base}/v1/videos/by-idempotency/{record.video_task_id}",
                    headers=runtime_headers,
                    timeout=10,
                )
                if resp.status_code == 404:
                    return "not_found", "", None
                if resp.status_code != 200:
                    return "runtime_unreachable", "", None
                body = resp.json()
                identity = body.get("id") if isinstance(body, dict) else None
                if not isinstance(identity, str) or not re.fullmatch(rf"{expected_prefix}_[0-9a-f]{{32}}", identity):
                    return "invalid_runtime_response", "", None
                return "accepted", identity, body
            except (httpx.HTTPError, ValueError, TypeError, AttributeError):
                return "runtime_unreachable", "", None

        endpoint_map = {
            "regenerate_2k": "regenerate-2k",
                "character_swap": "character-swap",
            "lipsync": "lipsync",
            "interpolate": "interpolate",
            "sr": "sr",
            "depth": "depth",
            "h3-latent-upscale": "upscales",
        }
        if record.service in endpoint_map:
            ep = endpoint_map[record.service]
            try:
                resp = self.client.get(
                    f"{base}/v1/{ep}/{record.video_task_id}",
                    headers=runtime_headers,
                    timeout=10,
                )
                if resp.status_code == 404:
                    if record.dispatched_at:
                        return "runtime_task_missing", "", None
                    return "not_found", "", None
                if resp.status_code != 200:
                    return "runtime_unreachable", "", None
                body = resp.json()
                if not isinstance(body, dict) or body.get("video_task_id") != record.video_task_id:
                    return "invalid_runtime_response", "", None
                return "accepted", record.video_task_id, body
            except (httpx.HTTPError, ValueError, TypeError, AttributeError):
                return "runtime_unreachable", "", None

        if record.service == "world_reconstruct":
            # world-reconstruct runs synchronously on /v1/reconstruct and exposes
            # active work via /health; delegate acceptance/replacement checks there.
            return "not_found", "", None

        if record.runtime_task_id:
            try:
                resp = self.client.get(
                    f"{base}/v1/videos/{record.runtime_task_id}",
                    headers=runtime_headers,
                    timeout=10,
                )
                if resp.status_code == 404:
                    return "runtime_task_missing", "", None
                if resp.status_code != 200:
                    return "runtime_unreachable", "", None
                body = resp.json()
                if not isinstance(body, dict):
                    return "invalid_runtime_response", "", None
                return "accepted", record.runtime_task_id, body
            except (httpx.HTTPError, ValueError, TypeError, AttributeError):
                return "runtime_unreachable", "", None

        pstate = record.provider_state or {}
        if (
            pstate.get("gpu_dispatched") is False
            and not record.dispatched_at
            and (record.error or {}).get("code") != "submission_unconfirmed"
        ):
            return "not_found", "", None
        return "legacy_runtime_unverifiable", "", None

    def _hold_admission_reconciliation(
        self,
        record: TaskRecord,
        pending_reason: str,
        *,
        container_check: str = "unavailable",
    ) -> TaskRecord:
        now_iso = datetime.now(UTC).isoformat()
        pstate = dict(record.provider_state or {})
        lease = pstate.get("_gpu_lease") if isinstance(pstate.get("_gpu_lease"), dict) else {}
        reason = str(lease.get("blocking_reason") or pstate.get("blocking_reason") or "lease_expired")
        pstate["blocking_reason"] = reason
        pstate["waiting_reason"] = "runtime_reconciliation_pending"
        pstate.pop("queue_position", None)
        pstate["admission_reconciliation"] = {
            "outcome": "reconciliation_pending",
            "container_check": container_check,
            "runtime_task_found": None,
            "reason": reason,
            "pending_reason": pending_reason,
            "last_checked_at": now_iso,
        }
        error = {
            "code": "gpu_admission_reconciliation_required",
            "message": "GPU admission lease expired and runtime execution state remains unconfirmed; retain original task and retry video.status",
            "retryable": False,
            "stage": "gpu_admission",
            "reason": reason,
            "reconciliation_state": pending_reason,
        }
        return self.tasks.update(record, provider_state=pstate, error=error)

    def _recover_accepted_runtime_task(
        self,
        record: TaskRecord,
        runtime_task_id: str,
        runtime_payload: dict | None,
    ) -> TaskRecord:
        now_iso = datetime.now(UTC).isoformat()
        pstate = dict(record.provider_state or {})
        lease = pstate.get("_gpu_lease") if isinstance(pstate.get("_gpu_lease"), dict) else {}
        reason = str(lease.get("blocking_reason") or pstate.get("blocking_reason") or "lease_expired")
        pstate["gpu_dispatched"] = True
        pstate.pop("waiting_reason", None)
        pstate.pop("queue_position", None)
        pstate["admission_reconciliation"] = {
            "outcome": "recovered_accepted",
            "container_check": "runtime_accepted",
            "runtime_task_found": True,
            "reason": reason,
            "reconciled_at": now_iso,
        }
        record = self.tasks.update(
            record,
            runtime_task_id=runtime_task_id,
            status="queued" if record.status not in TERMINAL_TASK_STATUS else record.status,
            error=None,
            dispatched_at=record.dispatched_at or now_iso,
            provider_state=pstate,
        )
        if isinstance(runtime_payload, dict):
            if record.service == "h3-latent-upscale":
                return self.processing["h3-latent-upscale"].update(record, runtime_payload)
            if record.service in self.processing:
                return self.processing[record.service]._update(record, runtime_payload)
            if record.service == "depth":
                return self.depth._update(record, runtime_payload)
        return record

    def _settle_unstarted_expired_admission(
        self,
        record: TaskRecord,
        *,
        outcome: str,
        container_check: str,
        seal_proof: dict | None = None,
    ) -> TaskRecord:
        now_iso = datetime.now(UTC).isoformat()
        pstate = dict(record.provider_state or {})
        lease = pstate.get("_gpu_lease") if isinstance(pstate.get("_gpu_lease"), dict) else {}
        reason = str(lease.get("blocking_reason") or pstate.get("blocking_reason") or "lease_expired")
        pstate["lease_state"] = str(lease.get("state") or "expired")
        pstate["blocking_reason"] = reason
        pstate["worker_settled"] = True
        pstate.pop("waiting_reason", None)
        pstate.pop("queue_position", None)
        if isinstance(seal_proof, dict):
            pstate["reclaim_proof"] = dict(seal_proof)
        pstate["admission_reconciliation"] = {
            "outcome": outcome,
            "container_check": container_check,
            "runtime_task_found": False,
            "reason": reason,
            "reconciled_at": now_iso,
        }
        error = {
            "code": "gpu_admission_expired",
            "message": (
                "GPU admission lease expired and bound runtime container was replaced before execution; retry explicitly after capacity is available"
                if outcome == "bound_container_replaced_unstarted"
                else "GPU admission lease expired before runtime execution; reconciled unstarted and safe to retry explicitly"
            ),
            "retryable": True,
            "stage": "gpu_admission",
            "reason": reason,
            "reconciliation_state": outcome,
        }
        updates: dict[str, object] = {
            "status": "failed",
            "error": error,
            "provider_state": pstate,
        }
        if record.delivery is not None and record.delivery.get("status") not in {"succeeded", "failed"}:
            default_stage = "regenerate_2k" if record.service == "regenerate_2k" else "generation"
            updates["delivery"] = {
                **record.delivery,
                "status": "failed",
                "stage": record.delivery.get("stage") or default_stage,
                "error": error,
                "completed_at": now_iso,
            }
        updated = self.tasks.update(record, **updates)
        self.release_local_slots(updated.video_task_id, force=True)
        return updated

    def reconcile_expired_scheduler_admission(self, record: TaskRecord) -> TaskRecord:
        """Reconcile an expired/revoked admission lease against Runtime acceptance, container identity, and fence seal."""
        pstate = dict(record.provider_state or {})
        lease = pstate.get("_gpu_lease") if isinstance(pstate.get("_gpu_lease"), dict) else {}
        lease_id = str(lease.get("lease_id") or "").strip()
        if self.scheduler.enabled and lease_id and lease.get("never_granted") is None:
            try:
                refreshed = self.scheduler.get_lease(lease_id)
                if isinstance(refreshed, dict) and refreshed.get("lease_id") == lease_id:
                    lease = refreshed
                    pstate["_gpu_lease"] = dict(refreshed)
                    record = self.tasks.update(record, provider_state=pstate)
                    if refreshed.get("never_granted") is True and refreshed.get("state") == "expired":
                        record = self._expired_scheduler_admission(record, refreshed)
                        if record.status in TERMINAL_TASK_STATUS:
                            return record
            except Exception:
                pass

        try:
            runtime_url, runtime_headers = self._resolve_service_runtime_target(record.service, record)
        except ExecutionError as exc:
            if str(exc) == "route_unavailable":
                return self._fail_route_unavailable(record)
            return self._hold_admission_reconciliation(record, "runtime_target_unavailable")
        except Exception:
            return self._hold_admission_reconciliation(record, "runtime_target_unavailable")
        if not runtime_url:
            return self._hold_admission_reconciliation(record, "runtime_target_unavailable")

        probe_state, runtime_tid, runtime_payload = self._probe_runtime_task_acceptance(
            record, runtime_url, runtime_headers
        )
        if probe_state == "accepted":
            return self._recover_accepted_runtime_task(record, runtime_tid, runtime_payload)
        if probe_state != "not_found":
            return self._hold_admission_reconciliation(record, probe_state)

        if pstate.get("_gpu_lease_owned") is False:
            return self._hold_admission_reconciliation(record, "inherited_lease_expired", container_check="inherited")

        try:
            health_resp = self.client.get(
                f"{runtime_url.rstrip('/')}/health",
                headers=runtime_headers,
                timeout=10,
            )
            if health_resp.status_code != 200:
                return self._hold_admission_reconciliation(record, "runtime_health_unreachable")
            health_body = health_resp.json()
        except Exception:
            return self._hold_admission_reconciliation(record, "runtime_health_unreachable")
        if not isinstance(health_body, dict):
            return self._hold_admission_reconciliation(record, "runtime_health_unreachable")

        active_ids = health_body.get("active_task_ids")
        if isinstance(active_ids, list) and record.video_task_id in active_ids:
            return self._hold_admission_reconciliation(
                record, "runtime_worker_active_for_task", container_check="matched_active"
            )

        live_ident = health_body.get("runtime_identity")
        if not self._has_concrete_runtime_identity(live_ident):
            return self._hold_admission_reconciliation(record, "runtime_identity_unavailable")

        bound_ident = self._bound_lease_identity(lease)
        container_replaced = self._is_bound_container_replaced(bound_ident, live_ident)
        if container_replaced:
            if (
                record.service != "world_reconstruct"
                and pstate.get("worker_settled") is False
                and str(lease.get("blocking_reason") or "") != "reconciled_terminated"
            ):
                return self._hold_admission_reconciliation(
                    record, "previous_worker_unsettled", container_check="replaced"
                )
            return self._settle_unstarted_expired_admission(
                record,
                outcome="bound_container_replaced_unstarted",
                container_check="replaced",
            )

        fencing_token = int(lease.get("fencing_token") or 0)
        seal_proof: dict | None = None
        if lease_id or fencing_token > 0:
            seal_state, seal_proof = self._seal_expired_lease_on_runtime(
                runtime_url,
                runtime_headers,
                lease_id=lease_id,
                fencing_token=fencing_token,
                expected_pod_uid=str(bound_ident.get("pod_uid") or ""),
                expected_container_id=str(bound_ident.get("container_id") or ""),
                expected_boot_id=str(bound_ident.get("boot_id") or ""),
                require_worker_idle=(pstate.get("worker_settled") is False),
            )
            if seal_state != "sealed":
                return self._hold_admission_reconciliation(
                    record,
                    seal_state,
                    container_check="matched_unsealed",
                )
            post_state, post_tid, post_payload = self._probe_runtime_task_acceptance(
                record, runtime_url, runtime_headers
            )
            if post_state == "accepted":
                return self._recover_accepted_runtime_task(record, post_tid, post_payload)
            if post_state != "not_found":
                return self._hold_admission_reconciliation(
                    record, f"post_seal_{post_state}", container_check="matched_and_sealed"
                )
        elif pstate.get("gpu_dispatched") is not False or record.dispatched_at or (record.error or {}).get("code") == "submission_unconfirmed":
            return self._hold_admission_reconciliation(record, "missing_lease_fence_identity")

        return self._settle_unstarted_expired_admission(
            record,
            outcome="unstarted_fence_sealed",
            container_check="matched_and_sealed",
            seal_proof=seal_proof,
        )

    def _int8_scaling_enabled(self) -> bool:
        return bool(self.scheduler.enabled and (self.gpu.enabled or getattr(self.gpu, "scale_enabled", False)))

    def wake_int8(self, service, url, headers):
        if not self._int8_scaling_enabled():
            return None
        self.engine_journal.wake(self.gpu, service, time.time())
        deadline = time.monotonic() + int(os.getenv("VIDEO_ENGINE_READY_TIMEOUT_SECONDS", "180"))
        while time.monotonic() < deadline:
            try:
                response = self.client.get(f"{url}/health", headers=headers, timeout=5)
                data = response.json() if response.status_code == 200 else {}
                identity = data.get("runtime_identity")
                caps = data.get("capabilities") if isinstance(data.get("capabilities"), dict) else {}
                profiles = caps.get(service + "_profiles", [])
                backend = self.processing[service].backend
                if (data.get("ready") is True and (backend in profiles or caps.get("backend") == backend)
                        and self._has_concrete_runtime_identity(identity)):
                    state = self.engine_journal.generation(service)
                    if state is None or (state.get("woken_pod_uid") and state["woken_pod_uid"] != identity["pod_uid"]):
                        self.recover_ready_engine(service, identity["pod_uid"])
                    self.engine_journal.observed(service, "woken_pod_uid", identity["pod_uid"])
                    return identity
            except (httpx.HTTPError, TypeError, ValueError):
                pass
            time.sleep(1)
        raise ExecutionError("runtime_not_ready")

    def reconcile_pending_grant(self, record, attempt_id, service, target_identity, leases, *, resume):
        matches = sorted((item for item in leases
            if item.get("holder_task_id") == record.video_task_id and item.get("stage_id") == service
            and item.get("attempt_id") == attempt_id and item.get("state") not in {"expired", "released"}),
            key=lambda item: (int(item.get("fencing_token") or 0), int(item.get("version") or 0)))
        retained = None
        for lease in matches:
            if (resume and lease is matches[-1] and record.status == "queued"
                    and not (record.provider_state or {}).get("gpu_dispatched")
                    and target_identity and lease.get("pod_uid") == target_identity.get("pod_uid")):
                retained = lease
                continue
            if (record.provider_state or {}).get("gpu_dispatched") and record.status not in TERMINAL_TASK_STATUS:
                raise ExecutionError("gpu_admission_reconciliation_required")
            options = dict(worker_settled=False, reclaim_mode="abort_unstarted")
            if self._is_lease_identity_bound(lease):
                proof, epoch = self.fetch_receiver_reclaim_proof(service, record, lease)
                if not proof or any(proof.get("sealed_" + k) != lease.get(k)
                                    for k in ("pod_uid", "container_id", "boot_id")):
                    raise ExecutionError("gpu_admission_reconciliation_required")
                options.update(worker_settled=True, reclaim_mode="epoch_unload", reclaim_proof=proof,
                               current_identity=lease, gpu_epoch=epoch or 0)
            receipt = self.scheduler.release(lease["lease_id"], fencing_token=lease["fencing_token"],
                                             expected_version=lease.get("version", 0), **options)
            if not SchedulerLeaseClient._is_confirmed_release_receipt(lease["lease_id"], receipt):
                raise ExecutionError("gpu_admission_reconciliation_required")
        return retained

    def acquire_scheduler_grant(
        self,
        record: TaskRecord,
        service: str,
        *,
        runtime_url: str,
        runtime_headers: dict[str, str] | None = None,
        inherited_lease: dict | None = None,
        bind_immediately: bool = True,
    ) -> tuple[bool, TaskRecord, dict[str, str]]:
        if not self.scheduler.enabled or service not in LOCAL_GPU_SERVICES:
            return True, record, {}
        from .delivery import _to_epoch

        pstate = dict(record.provider_state or {})
        admission_lease = inherited_lease if inherited_lease is not None else pstate.get("_gpu_lease")
        if isinstance(admission_lease, dict) and (
            str(admission_lease.get("state") or "").strip().lower() in {"expired", "revoked"}
            or (
                str(admission_lease.get("state") or "").strip().lower() == "released"
                and not pstate.get("_gpu_lease_released")
            )
        ):
            if inherited_lease is not None:
                record = self.tasks.update(record, provider_state={**pstate, "_gpu_lease_owned": False})
            return False, self._expired_scheduler_admission(record, admission_lease), {}
        target_ident = self.probe_runtime_identity(runtime_url, runtime_headers)
        if inherited_lease is not None:
            pstate["_gpu_lease"] = dict(inherited_lease)
            pstate["_gpu_lease_owned"] = False
            pstate["_gpu_active_service"] = service
            pstate["_gpu_target_identity"] = target_ident
            for qk in ("lease_state", "queue_position", "blocking_reason", "blocking_holder_id", "waiting_reason"):
                pstate.pop(qk, None)
            record = self.tasks.update(record, provider_state=pstate)
            grant_hdrs = SchedulerLeaseClient.build_grant_headers(
                inherited_lease,
                parent_task_id=str(inherited_lease.get("holder_task_id") or record.video_task_id),
                stage_id=str(inherited_lease.get("stage_id") or ""),
                target_identity=target_ident,
            )
            return True, record, grant_hdrs

        existing_lease = pstate.get("_gpu_lease")
        if (
            is_lease_granted(existing_lease)
            and not pstate.get("_gpu_lease_released")
        ):
            if bind_immediately and not self._is_lease_identity_bound(existing_lease):
                record, grant_hdrs = self.ensure_scheduler_target_bound(
                    record,
                    runtime_url=runtime_url,
                    runtime_headers=runtime_headers,
                )
                return True, record, grant_hdrs
            grant_hdrs = SchedulerLeaseClient.build_grant_headers(
                existing_lease,
                parent_task_id=record.video_task_id,
                target_identity=target_ident or pstate.get("_gpu_target_identity"),
            )
            return True, record, grant_hdrs

        queue_seconds = self.gpu.queue_seconds if self.gpu.enabled else self.stage_slot.queue_seconds
        now_wall = time.time()
        q_started_iso = pstate.get("queue_started_at") or record.created_at
        q_wall = _to_epoch(q_started_iso)
        elapsed = max(0.0, now_wall - q_wall) if q_wall is not None else 0.0

        attempt_id = str(pstate.get("_gpu_attempt_id") or f"att-{record.video_task_id[-12:]}")
        journaled = service in {"regenerate_2k", "character_swap", "lipsync"} and self._int8_scaling_enabled()
        try:
            if (
                isinstance(existing_lease, dict)
                and existing_lease.get("lease_id")
                and str(existing_lease.get("state") or "") in {"queued", "draining"}
                and not pstate.get("_gpu_lease_released")
            ):
                dec = self.scheduler.get_lease(str(existing_lease["lease_id"]))
            else:
                options = dict(attempt_id=attempt_id, runtime_identity=target_ident, bind_identity=bind_immediately)
                if journaled:
                    options, fresh = self.engine_journal.stage_acquire(record.video_task_id, attempt_id, service, options)
                    recovered = None if fresh else self.reconcile_pending_grant(
                        record, attempt_id, service, target_ident, self.scheduler.list_leases(), resume=True)
                    if not recovered and options.get("runtime_identity") != target_ident:
                        raise ExecutionError("gpu_admission_reconciliation_required")
                    dec = recovered or self.scheduler.acquire(record.video_task_id, service, **options)
                else:
                    dec = self.scheduler.acquire(record.video_task_id, service, **options)
        except SchedulerError as exc:
            raise ExecutionError(f"GPU scheduler acquire failed ({exc.code})") from exc

        pstate["_gpu_attempt_id"] = attempt_id
        pstate["_gpu_lease"] = dec
        pstate["_gpu_lease_owned"] = True
        pstate["_gpu_active_service"] = service
        pstate["_gpu_target_identity"] = target_ident
        pstate.pop("_gpu_lease_released", None)

        if journaled:
            record = self.tasks.update(record, provider_state=pstate)
            self.engine_journal.confirm_acquire(record.video_task_id, attempt_id, service)
        if str(dec.get("state") or "").strip().lower() in {"expired", "revoked", "released"}:
            record = self.tasks.update(record, provider_state=pstate)
            return False, self._expired_scheduler_admission(record, dec), {}

        if not is_lease_granted(dec):
            lease_state = str(dec.get("state") or "queued")
            pstate["lease_state"] = lease_state
            pstate["queue_position"] = dec.get("queue_position")
            pstate["blocking_reason"] = dec.get("blocking_reason") or "gpu_scheduler_queue"
            pstate["blocking_holder_id"] = dec.get("blocking_holder_id") or ""
            if queue_seconds <= 0 or elapsed >= queue_seconds:
                try:
                    if dec.get("lease_id"):
                        self.scheduler.release(
                            str(dec["lease_id"]),
                            fencing_token=int(dec.get("fencing_token") or 0),
                            worker_settled=True,
                            expected_version=int(dec.get("version") or 0),
                        )
                        pstate["_gpu_lease_released"] = True
                except Exception:
                    pass
                record = self.tasks.update(record, provider_state=pstate)
                raise LeaseBusy(str(dec.get("blocking_holder_id") or dec.get("blocking_reason") or "gpu_scheduler"))
            record = self.tasks.update(record, provider_state=pstate)
            waiting_reason = (
                "draining_peer"
                if lease_state == "draining"
                else str(dec.get("blocking_reason") or "gpu_scheduler_queue")
            )
            deferred = self.defer_local_gpu_queue(
                record,
                waiting_reason=waiting_reason,
            )
            return False, deferred, {}

        for qk in ("lease_state", "queue_position", "blocking_reason", "blocking_holder_id", "waiting_reason"):
            pstate.pop(qk, None)
        record = self.tasks.update(record, provider_state=pstate)
        if bind_immediately and not self._is_lease_identity_bound(dec):
            record, grant_hdrs = self.ensure_scheduler_target_bound(
                record,
                runtime_url=runtime_url,
                runtime_headers=runtime_headers,
            )
            return True, record, grant_hdrs
        grant_hdrs = SchedulerLeaseClient.build_grant_headers(
            dec,
            parent_task_id=record.video_task_id,
            target_identity=target_ident,
        )
        return True, record, grant_hdrs

    def ensure_scheduler_target_bound(
        self,
        record: TaskRecord,
        *,
        runtime_url: str,
        runtime_headers: dict[str, str] | None = None,
    ) -> tuple[TaskRecord, dict[str, str]]:
        if not self.scheduler.enabled:
            return record, {}
        pstate = dict(record.provider_state or {})
        lease_doc = pstate.get("_gpu_lease")
        if not is_lease_granted(lease_doc) or pstate.get("_gpu_lease_released"):
            return record, {}
        target_ident = self.probe_runtime_identity(runtime_url, runtime_headers)
        if not self._has_concrete_runtime_identity(target_ident):
            prev_ident = pstate.get("_gpu_target_identity")
            if self._has_concrete_runtime_identity(prev_ident):
                target_ident = dict(prev_ident)
        if pstate.get("_gpu_lease_owned") is not False and not self._is_lease_identity_bound(lease_doc):
            if not self._has_concrete_runtime_identity(target_ident):
                raise ExecutionError("GPU target runtime identity unavailable; refusing unbound dispatch")
            try:
                lease_doc = self.scheduler.bind_target(
                    str(lease_doc["lease_id"]),
                    fencing_token=int(lease_doc.get("fencing_token") or 0),
                    target_identity=target_ident,
                    expected_version=int(lease_doc.get("version") or 0),
                )
            except SchedulerError as exc:
                raise ExecutionError(f"GPU scheduler bind-target failed ({exc.code})") from exc
            pstate["_gpu_lease"] = lease_doc
            pstate["_gpu_target_identity"] = target_ident
            record = self.tasks.update(record, provider_state=pstate)
        elif self._has_concrete_runtime_identity(target_ident) and pstate.get("_gpu_target_identity") != target_ident:
            pstate["_gpu_target_identity"] = target_ident
            record = self.tasks.update(record, provider_state=pstate)

        parent_tid = (
            str(lease_doc.get("holder_task_id") or record.video_task_id)
            if pstate.get("_gpu_lease_owned") is False
            else record.video_task_id
        )
        grant_hdrs = SchedulerLeaseClient.build_grant_headers(
            lease_doc,
            parent_task_id=parent_tid,
            stage_id=str(lease_doc.get("stage_id") or ""),
            target_identity=target_ident,
        )
        return record, grant_hdrs

    def rollback_unstarted_scheduler_grant(self, record: TaskRecord) -> TaskRecord:
        if not self.scheduler.enabled:
            return record
        pstate = dict(record.provider_state or {})
        lease_doc = pstate.get("_gpu_lease")
        if (
            not isinstance(lease_doc, dict)
            or pstate.get("_gpu_lease_released")
            or pstate.get("_gpu_lease_owned") is False
            or pstate.get("gpu_dispatched") is True
            or self._is_lease_identity_bound(lease_doc)
        ):
            return record
        lease_id = str(lease_doc.get("lease_id") or "")
        token = int(lease_doc.get("fencing_token") or 0)
        if not lease_id:
            return record
        if str(lease_doc.get("state") or "").strip().lower() in {"expired", "released"}:
            return record
        try:
            self.scheduler.release(
                lease_id,
                fencing_token=token,
                worker_settled=False,
                reclaim_mode="abort_unstarted",
                expected_version=int(lease_doc.get("version") or 0),
                idempotency_key=f"abort-unstarted:{lease_id}:{token}",
            )
            pstate.pop("_gpu_lease", None)
            pstate.pop("_gpu_lease_released", None)
            # Station keys an acquire by attempt. A confirmed rollback ends that attempt.
            pstate["_gpu_attempt_id"] = f"att-{uuid.uuid4().hex}"
            failures = int(pstate.get("_gpu_retry_failures") or 0) + 1
            pstate["_gpu_retry_failures"] = failures
            pstate["_gpu_retry_after_epoch"] = time.time() + min(30.0, float(2 ** min(failures - 1, 5)))
            record = self.tasks.update(record, provider_state=pstate)
        except Exception:
            logging.getLogger(__name__).warning("Rollback of unstarted scheduler grant deferred for %s", record.video_task_id)
        return record

    def maybe_release_scheduler_lease(
        self,
        record: TaskRecord,
        *,
        force_release_owned: bool = False,
    ) -> TaskRecord:
        if not self.scheduler.enabled:
            return record
        pstate = dict(record.provider_state or {})
        lease_doc = pstate.get("_gpu_lease")
        if not isinstance(lease_doc, dict) or pstate.get("_gpu_lease_released"):
            return record
        if pstate.get("_gpu_lease_owned") is False and not force_release_owned:
            return record
        if not self.stage_slot.is_task_settled(record):
            return record
        if (
            record.request.get("postprocess")
            and record.status == "succeeded"
            and (record.delivery or {}).get("status") not in {"succeeded", "failed"}
            and not force_release_owned
        ):
            return record
        lease_id = str(lease_doc.get("lease_id") or "")
        token = int(lease_doc.get("fencing_token") or 0)
        if not lease_id:
            return record
        if str(lease_doc.get("state") or "").strip().lower() in {"expired", "released"}:
            return record

        if str(lease_doc.get("state") or "") in {"queued", "draining"}:
            try:
                self.scheduler.release(
                    lease_id,
                    fencing_token=token,
                    worker_settled=True,
                    expected_version=int(lease_doc.get("version") or 0),
                )
                pstate["_gpu_lease_released"] = True
                for qk in ("queue_position", "blocking_reason", "blocking_holder_id", "waiting_reason"):
                    pstate.pop(qk, None)
                record = self.tasks.update(record, provider_state=pstate)
            except Exception:
                logging.getLogger(__name__).warning("Queued scheduler lease release deferred for %s", record.video_task_id)
            return record

        if pstate.get("gpu_dispatched") is not True and not self._is_lease_identity_bound(lease_doc):
            try:
                self.scheduler.release(
                    lease_id,
                    fencing_token=token,
                    worker_settled=False,
                    reclaim_mode="abort_unstarted",
                    expected_version=int(lease_doc.get("version") or 0),
                )
                pstate["_gpu_lease_released"] = True
                for qk in ("queue_position", "blocking_reason", "blocking_holder_id", "waiting_reason"):
                    pstate.pop(qk, None)
                record = self.tasks.update(record, provider_state=pstate)
            except Exception:
                logging.getLogger(__name__).warning("Unstarted scheduler lease abort deferred for %s", record.video_task_id)
            return record

        active_service = str(pstate.get("_gpu_active_service") or record.service)
        spec = SCHEDULER_CONSUMER_SPECS.get(active_service, SCHEDULER_CONSUMER_SPECS["h3"])
        reclaim_mode = str(spec["reclaim_mode"])
        reclaim_proof = pstate.get("reclaim_proof") if isinstance(pstate.get("reclaim_proof"), dict) else None
        cur_ident = pstate.get("_gpu_target_identity") if isinstance(pstate.get("_gpu_target_identity"), dict) else None
        gpu_epoch = int(pstate.get("gpu_epoch") or 0)

        if not self._is_authoritative_reclaim_proof(
            reclaim_proof,
            reclaim_mode=reclaim_mode,
            lease_id=lease_id,
            fencing_token=token,
        ):
            fetched_proof, fetched_epoch = self.fetch_receiver_reclaim_proof(active_service, record, lease_doc)
            if fetched_proof is None:
                logging.getLogger(__name__).warning(
                    "Receiver reclaim proof unavailable for %s (%s); keeping scheduler lease unreleased",
                    record.video_task_id,
                    lease_id,
                )
                return record
            reclaim_proof = fetched_proof
            pstate["reclaim_proof"] = fetched_proof
            if fetched_epoch is not None and fetched_epoch > 0:
                gpu_epoch = fetched_epoch
                pstate["gpu_epoch"] = fetched_epoch
            record = self.tasks.update(record, provider_state=pstate)

        if gpu_epoch <= 0 and isinstance(reclaim_proof.get("sealed_gpu_epoch"), int):
            gpu_epoch = int(reclaim_proof["sealed_gpu_epoch"])

        try:
            self.scheduler.release(
                lease_id,
                fencing_token=token,
                worker_settled=True,
                reclaim_mode=reclaim_mode,
                reclaim_proof=reclaim_proof,
                current_identity=cur_ident,
                gpu_epoch=gpu_epoch,
                expected_version=int(lease_doc.get("version") or 0),
            )
            pstate["_gpu_lease_released"] = True
            for qk in ("lease_state", "queue_position", "blocking_reason", "blocking_holder_id", "waiting_reason"):
                pstate.pop(qk, None)
            record = self.tasks.update(record, provider_state=pstate)
            self._dispatch_wakeup.set()
        except Exception:
            logging.getLogger(__name__).warning("Scheduler lease release deferred for %s", record.video_task_id)
        return record

    def acquire_engine_slot(
        self,
        task_id: str,
        service: str,
        *,
        runtime_identity: dict | None = None,
        record: TaskRecord | None = None,
    ) -> bool:
        """Non-blocking per-engine-instance concurrency gate (never cross-card)."""
        if service not in LOCAL_GPU_SERVICES or not self.engine_gate.enabled:
            return True
        from .delivery import _to_epoch

        rec = record or self.tasks.get(task_id)
        pstate = dict(rec.provider_state or {})
        now_mono = self.engine_gate._monotonic()
        now_wall = time.time()
        q_started_iso = pstate.get("queue_started_at") or rec.created_at
        q_wall = _to_epoch(q_started_iso)
        elapsed = max(0.0, now_wall - q_wall) if q_wall is not None else 0.0
        q_mono = pstate.get("_queue_started_mono")
        if isinstance(q_mono, (int, float)):
            elapsed = max(elapsed, max(0.0, now_mono - float(q_mono)))
        queue_seconds = self.engine_gate.queue_seconds

        if self.engine_gate.try_acquire(task_id, service, runtime_identity=runtime_identity):
            return True
        holders = self.engine_gate.current_holders(service, runtime_identity=runtime_identity)
        for holder_tid, holder_svc in holders:
            if holder_tid != task_id:
                self._reconcile_slot_holder(holder_tid, holder_svc)
        if self.engine_gate.try_acquire(task_id, service, runtime_identity=runtime_identity):
            return True
        if queue_seconds <= 0 or elapsed >= queue_seconds:
            holder_name = holders[0][0] if holders else f"engine_slot:{service}"
            raise LeaseBusy(holder_name)
        return False

    def release_local_slots(self, task_id: str, *, force: bool = False) -> None:
        self.stage_slot.release(task_id, force=force)
        self.engine_gate.release(task_id, force=force)
        self._dispatch_wakeup.set()

    def acquire_local_gpu(self, task_id: str, service: str, *, record: TaskRecord | None = None) -> bool:
        """Non-blocking local GPU slot + K8s lease admission.

        Returns True when immediately admitted (or when local GPU gating is disabled),
        False when busy and still within GPU_QUEUE_SECONDS (caller keeps task queued asynchronously),
        or raises LeaseBusy once the task's durable queue_started_at exceeds GPU_QUEUE_SECONDS.
        """
        if service not in LOCAL_GPU_SERVICES:
            return True
        if not self.gpu.enabled and not self.stage_slot.enabled:
            return True
        from .delivery import _to_epoch

        rec = record or self.tasks.get(task_id)
        pstate = dict(rec.provider_state or {})
        monotonic_fn = self.gpu._monotonic if self.gpu.enabled else self.stage_slot._monotonic
        queue_seconds = self.gpu.queue_seconds if self.gpu.enabled else self.stage_slot.queue_seconds
        now_mono = monotonic_fn()
        now_wall = time.time()
        q_started_iso = pstate.get("queue_started_at") or rec.created_at
        q_wall = _to_epoch(q_started_iso)
        elapsed = max(0.0, now_wall - q_wall) if q_wall is not None else 0.0
        q_mono = pstate.get("_queue_started_mono")
        if isinstance(q_mono, (int, float)):
            elapsed = max(elapsed, max(0.0, now_mono - float(q_mono)))

        if self.stage_slot.enabled:
            if not self.stage_slot.try_acquire(task_id, service):
                current = self.stage_slot.current_holder()
                if current and current[0] != task_id:
                    self._reconcile_slot_holder(current[0], current[1])
                if not self.stage_slot.try_acquire(task_id, service):
                    if queue_seconds <= 0 or elapsed >= queue_seconds:
                        holder_name = current[0] if current else "local_gpu_stage_slot"
                        raise LeaseBusy(holder_name)
                    return False

        if self.gpu.enabled:
            if not self.gpu.try_acquire():
                if self.stage_slot.enabled:
                    self.stage_slot.release(task_id, force=True)
                if queue_seconds <= 0 or elapsed >= queue_seconds:
                    raise LeaseBusy(self.gpu.lease_name)
                return False
        return True

    def defer_local_gpu_queue(self, record: TaskRecord, *, waiting_reason: str | None = None) -> TaskRecord:
        pstate = dict(record.provider_state or {})
        now_iso = datetime.now(UTC).isoformat()
        monotonic_fn = self.gpu._monotonic if self.gpu.enabled else self.stage_slot._monotonic
        if waiting_reason is None:
            if self.stage_slot.enabled and self.stage_slot.current_holder() is not None:
                waiting_reason = "gpu_stage_slot"
            else:
                waiting_reason = "gpu_lease"
        pstate.setdefault("queue_started_at", record.created_at or now_iso)
        pstate.setdefault("_queue_started_mono", monotonic_fn())
        pstate["waiting_reason"] = waiting_reason
        pstate["gpu_dispatched"] = False
        return self.tasks.update(record, status="queued", error=None, provider_state=pstate)

    def dispatch_queued_local_tasks(self) -> None:
        root = getattr(self.tasks, "root", None)
        if root is None or not root.is_dir():
            return
        woken = self._dispatch_wakeup.is_set()
        if woken:
            self._dispatch_wakeup.clear()
        now_wall = time.time()
        queued_candidates: list[tuple[str, str]] = []
        try:
            with os.scandir(root) as entries:
                for entry in entries:
                    if not entry.name.startswith("video_task_") or not entry.name.endswith(".json"):
                        continue
                    try:
                        rec = TaskRecord.model_validate_json(Path(entry.path).read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    pstate = rec.provider_state or {}
                    if (
                        rec.service in LOCAL_GPU_SERVICES
                        and rec.status == "queued"
                        and (
                            pstate.get("gpu_dispatched") is False
                            or (rec.error or {}).get("code") == "gpu_admission_reconciliation_required"
                        )
                    ):
                        retry_after = pstate.get("_gpu_retry_after_epoch")
                        if not woken and isinstance(retry_after, (int, float)) and now_wall < float(retry_after):
                            continue
                        queued_candidates.append((rec.created_at or "", rec.video_task_id))
        except OSError:
            return
        queued_candidates.sort()
        for _, tid in queued_candidates:
            try:
                self.status(tid)
            except Exception:
                continue

    def release_or_reconcile_local_gpu(self, task_id: str) -> None:
        try:
            record = self.tasks.get(task_id)
            if self.stage_slot.is_task_settled(record):
                self.release_local_slots(task_id)
        except Exception:
            pass
        if self.gpu.enabled and not self.scheduler.enabled:
            try:
                self.reconcile_gpu()
            except Exception:
                logging.getLogger(__name__).warning("GPU lease reconciliation deferred after dispatch")

    def _load_routes(self) -> dict[str, dict[str, object]]:
        raw = os.environ.get("H3_RUNTIME_ROUTES", "")
        if not raw:
            return {}
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as error:
            raise ValueError("H3_RUNTIME_ROUTES must be valid JSON") from error
        if not isinstance(value, dict):
            raise ValueError("H3_RUNTIME_ROUTES must be an object")
        routes: dict[str, dict[str, object]] = {}
        for route, config in value.items():
            if not isinstance(route, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", route):
                raise ValueError("runtime route names must be lowercase slugs")
            if not isinstance(config, dict) or not isinstance(config.get("url"), str) or not config["url"].startswith("http"):
                raise ValueError("each runtime route requires an HTTP URL")
            routes[route] = {"url": config["url"].rstrip("/"),
                             "version": str(config.get("version", "unknown")),
                             "requires_token": bool(config.get("requires_token", False))}
        return routes

    @staticmethod
    def _service_for_route(route: str) -> str:
        return (route if route in {"comfyui", "google-flow"} else
                "google" if route == "google" else "grok" if route == "grok" else "fal" if route == "fal" else
                "h3-vdn" if route == "h3-vdn" else
                "h3-sol" if route.startswith("h3-sol") else
                "h3-fasth3" if route == "h3-fasth3" else
                "h3-singularity" if route == "h3-singularity" else "h3")

    def runtime(self, route=None):
        selected = route or self.runtime_route
        service = self._service_for_route(selected)
        if selected in self.runtime_routes:
            config = self.runtime_routes[selected]
            if config["requires_token"] or service in {"h3-fasth3", "h3-vdn", "h3-singularity"}:
                token = (
                    self.fasth3_token if service == "h3-fasth3" else
                    self.vdn_token if service == "h3-vdn" else
                    self.singularity_token if service == "h3-singularity" else self.sol_token
                )
                if not token:
                    raise ExecutionError("Selected runtime route is not connected")
                return config["url"], {"Authorization": f"Bearer {token}"}, config["version"], selected
            return config["url"], {}, config["version"], selected
        if service == "h3-fasth3":
            if selected == self.runtime_route:
                if not self.fasth3_token:
                    raise ExecutionError("Selected runtime is not connected")
                return self.runtime_url, {"Authorization": f"Bearer {self.fasth3_token}"}, self.runtime_version, selected
            raise ExecutionError("route_unavailable")
        if service == "h3-singularity":
            raise ExecutionError("route_unavailable")
        if service == "h3" and selected in {"h3", self.runtime_route}:
            return self.runtime_url, {}, self.runtime_version, selected
        if service == "h3-sol" and selected in {"h3-sol", self.sol_route} and self.sol_url and self.sol_token:
            return self.sol_url, {"Authorization": f"Bearer {self.sol_token}"}, self.sol_version, self.sol_route
        raise ExecutionError("Selected runtime is not connected")

    def _record_route(self, record: TaskRecord) -> str:
        route = record.request.get("route")
        if isinstance(route, str) and route:
            return route
        if isinstance(record.runtime_route, str) and record.runtime_route:
            return record.runtime_route
        # Read old records created before route became the public selector.
        if record.service in {"h3-fasth3", "h3-singularity", "h3-vdn"}:
            return record.service
        return self.sol_route if record.service == "h3-sol" else self.runtime_route

    def catalog_view(self) -> dict[str, object]:
        from .channel_catalog import project
        return project(self)

    def require_channel(self, route: str, model: str) -> None:
        """New submissions only; callers check their stored idempotency record first."""
        from .channel_errors import ChannelError, safe_code
        catalog = self.catalog_view()
        entries = [entry for entry in catalog.get("execution", {}).get(route, {}).values()
                   if entry.get("model") == model]
        if any(entry.get("can_submit") is True for entry in entries):
            return
        for entry in entries:
            reason = entry.get('reason_code')
            if entry.get('state') in {'disabled', 'catalog_only'} and safe_code(reason, route):
                raise ChannelError(reason, source=route, accepted=False)
        raise ChannelError("channel_unavailable", source=route, accepted=False)

    def capabilities(self) -> dict[str, object]:
        """Separate configured adapters, live readiness and unverified GPU combinations."""
        from .providers.fal import FAL_ASPECT_RATIOS, FAL_LIP_PUBLIC_MODEL
        from .singularity import ASPECT_RATIOS
        routes = []
        names = {self.runtime_route, "fal", *self.runtime_routes}
        if self.sol_url:
            names.add("h3-sol")
        for route in sorted(names):
            service = self._service_for_route(route)
            try:
                if route == "fal":
                    configured = self.fal.connected()
                else:
                    self.runtime(route)
                    configured = True
            except ExecutionError:
                configured = False
            routes.append({
                "route": route, "model": "minimax-h3-ref2va", "configured": configured,
                "readiness": "not_checked",
                "limit_scope": "adapter",  # These are implementation limits, not model limits.
                "duration_seconds": {"minimum": 5 if service in {"fal", "h3-sol", "h3-vdn"} else 4, "maximum": 15},
                "aspect_ratios": sorted(FAL_ASPECT_RATIOS) if route == "fal" else list(ASPECT_RATIOS) if service in MODERN_H3_SERVICES else ["9:16"],
            })
            if route == "fal":
                routes[-1]["modes"] = ["reference_to_video"]
            if service in MODERN_H3_SERVICES:
                default_qp = route_quality_profile(route)
                routes[-1].update(quality_profiles=[default_qp], gpu_verified_combinations=[],
                                  verification_status="not_recorded", frame_grid="17k+5", fps=24,
                                  modes=["reference_to_video"],
                                  image_guidance={"modes": ["reference"], "default": "reference",
                                      "experimental": True, "gpu_verified": False, "exact_pixel_preservation": False,
                                      "hard_geometry_lock": False,
                                      "conditioning_strength": "soft_under_multi_reference_cross_style",
                                      "workflow_boundary": (
                                          "No parameter loss observed; single-image hold verifies frame-0 PackedLayout consumption, "
                                          "but multi-reference cross-style conversion acts as soft conditioning without hard geometry or camera lock. "
                                          "Render a matching photoreal first-frame keyframe before video motion generation."
                                      )},
                                  audio_guidance={"modes": ["reference"], "default": "reference",
                                      "timeline_experimental": True, "gpu_verified": False,
                                      "timeline_audio_format": "pcm_wav", "timeline_maximum_requested_seconds": 14,
                                      "exact_audio_preservation": False, "lip_sync_verified": False},
                                  defaults={"mode": "reference_to_video", "duration_seconds": 5,
                                            "aspect_ratio": "16:9", "quality_profile": default_qp},
                                  reference_limits={"images": 9, "videos": 3, "audios": 3,
                                      "minimum_total": 1, "total": 12, "max_file_bytes": MAX_ARTIFACT_BYTES,
                                      "total_duration_seconds": {"videos": 15, "audios": 15}})
                if configured:
                    url, headers, version, _ = self.runtime(route)
                    routes[-1]["configured_runtime_version"] = version
                    try:
                        response = self.client.get(f"{url}/health", headers=headers, timeout=10)
                        health = response.json()
                        routes[-1]["readiness"] = "ready" if response.status_code == 200 and health.get("ready") is True else "not_ready"
                        if response.status_code == 200:
                            routes[-1]["runtime_version"] = health.get("runtime_version", "unknown")
                            routes[-1]["runtime_capabilities"] = health.get("capabilities", {})
                            from .singularity import runtime_supports_timeline, runtime_supports_first_frame
                            if runtime_supports_first_frame(health):
                                routes[-1]["image_guidance"]["modes"].append("first_frame")
                            from .image_guides import runtime_supports as supports_image_guides
                            if service == "h3-fasth3" and supports_image_guides(health):
                                routes[-1]["image_guides"] = {
                                    "schema": "single-frame-v1", "maximum": 8, "index_base": 0,
                                    "experimental": True, "gpu_verified": False,
                                    "exact_pixel_preservation": False, "hard_geometry_lock": False,
                                }
                            if runtime_supports_timeline(health):
                                routes[-1]["audio_guidance"]["modes"].append("timeline")
                    except (httpx.HTTPError, ValueError, AttributeError):
                        routes[-1]["readiness"] = "unreachable"
        routes.append(self.grok.capability())
        routes.append(self.google.capability())
        routes.append({"route": "fal", "model": "bytedance-seedance-2.0-reference-to-video",
                       "configured": self.fal.connected(), "readiness": "not_checked",
                       "limit_scope": "adapter", "duration_seconds": {"minimum": 4, "maximum": 15},
                       "aspect_ratios": ["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"],
                       "modes": ["reference_to_video"],
                       "resolutions": ["480p", "720p"]})
        routes.extend(self.higgsfield.capabilities())
        routes.extend(self.google_flow.capabilities())
        routes.append({"route": "fal", "model": FAL_LIP_PUBLIC_MODEL,
                       "configured": self.fal.connected() and self.fal.lip_sync_declared(),
                       "readiness": "not_checked", "limit_scope": "adapter",
                       "modes": ["lip_sync"], "duration_seconds": {"minimum": 5, "maximum": 15},
                       "duration_basis": "source_audio", "aspect_ratios": ["adaptive"],
                       "resolutions": ["480p", "768p"], "prompt_usage": "task_description_only",
                       "reference_limits": {"images": 1, "audios": 1, "videos": 0}})
        catalog = self.catalog_view()
        dynamic_models = []
        for channel, entries in catalog.get("execution", {}).items():
            for entry in entries.values():
                if entry.get("model"):
                    dynamic_models.append({"model": entry["model"], "routes": [channel],
                        "execution_state": entry["state"], "can_submit": entry.get("can_submit", False)})
        external = {"fal", "grok", "google", "higgsfield", "google-flow"}
        from .channel_specs import external_routes
        route_templates = [item for item in routes if item["route"] in external]
        routes = [item for item in routes if item["route"] not in external]
        routes.extend(external_routes(route_templates, catalog))
        if self.comfyui.configured():
            routes.extend(self.comfyui.capabilities())
        return {"catalog": catalog, "channel_capabilities": catalog.get("channel_capabilities", {}),
                "default_model": "minimax-h3-ref2va", "default_route": self.runtime_route,
                "models": [
                    {"model": "minimax-h3-ref2va"},
                    {"model": "latentsync-1.6", "model_id": "latentsync-1.6", "business_type": "video_lipsync",
                     "routes": ["local"], "channel": "local", "backend": "latentsync_1_6",
                     "execution_state": "ready", "can_submit": True},
                    *dynamic_models,
                ],
                "model_specification": {"aspect_ratios": ["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"],
                                        "omni_adaptive": True},
                "postprocess": {
                    "interpolate": self.delivery.capability(),
                    "regenerate_2k": self.delivery.regenerate_capability(),
                    "lipsync": {"model_id": "latentsync-1.6", "business_type": "video_lipsync",
                                "backend": "latentsync_1_6", "configured": True},
                },
                "routes": routes, "inline_image_max_bytes": MAX_INLINE_IMAGE_BYTES,
                "chunk_import": {"max_chunk_bytes": 512 * 1024, "max_file_bytes": MAX_ARTIFACT_BYTES,
                                 "formats": ["PNG", "JPEG", "WebP", "MP4/H.264", "MP4/H.265", "WAV/PCM", "MP3"],
                                 "reference_duration_seconds": {"minimum": 2, "maximum": 15},
                                 "max_image_pixels": 16 * 1024 * 1024, "max_video_pixels": 4096 * 2160,
                                 "max_video_decoded_pixels": 1_000_000_000, "max_video_fps": 120,
                                 "audio_channels": [1, 2]},
                "content_rating": {
                    "supported": True,
                    "tool": "video.rate_content",
                    "rubric_version": "rubric v1.0",
                    "add_only": True,
                }}

    @property
    def imports(self):
        # Lazy initialization keeps unrelated read-only operations independent
        # of upload storage and avoids creating files during tool discovery.
        with self._lock:
            if not hasattr(self, "_imports"):
                from .imports import ImportStore
                from .media_validation import validate_reference_media
                self._imports = ImportStore(self.artifacts, validate_reference_media)
            return self._imports

    def import_image(self, *, project_id: str, content_base64: str,
                     filename: str, expected_sha256: str) -> ArtifactRecord:
        """Import caller-owned bytes, without fetching URLs or accepting access claims."""
        project_id = require_project_id(project_id)
        filename = require_filename(filename)
        media_type = MEDIA_TYPES.get(Path(filename).suffix.lower())
        digest = expected_sha256.strip().lower()
        if media_type not in {"image/png", "image/jpeg", "image/webp"}:
            raise ValueError("inline import supports PNG, JPEG, and WebP images only")
        if not SHA256_PATTERN.fullmatch(digest):
            raise ValueError("expected_sha256 must contain exactly 64 hexadecimal characters")
        if not content_base64 or len(content_base64) > 4 * ((MAX_INLINE_IMAGE_BYTES + 2) // 3):
            raise ValueError("inline image must contain 1 byte to 3 MiB")
        try:
            content = base64.b64decode(content_base64, validate=True)
        except (ValueError, binascii.Error) as error:
            raise ValueError("content_base64 is invalid") from error
        magic = (content.startswith(b"\x89PNG\r\n\x1a\n") if media_type == "image/png" else
                 content.startswith(b"\xff\xd8\xff") if media_type == "image/jpeg" else
                 content.startswith(b"RIFF") and content[8:12] == b"WEBP")
        if not magic or len(content) > MAX_INLINE_IMAGE_BYTES:
            raise ValueError("inline image content does not match filename or size limit")
        return self.artifacts.create_from_chunks(project_id=project_id, operation="video.import",
            filename=filename, media_type=media_type, chunks=(content,), expected_sha256=digest)

    def import_asset(self, *, project_id: str, source_url: str, filename: str, expected_sha256: str) -> ArtifactRecord:
        project_id = require_project_id(project_id)
        filename = require_filename(filename)
        media_type = MEDIA_TYPES.get(Path(filename).suffix.lower())
        if media_type is None:
            raise ValueError("filename uses an unsupported media extension")
        digest = expected_sha256.strip().lower()
        if not SHA256_PATTERN.fullmatch(digest):
            raise ValueError("expected_sha256 must contain exactly 64 hexadecimal characters")
        parsed = urlsplit(source_url)
        origin = f"{parsed.scheme}://{parsed.hostname}" if parsed.port in {None, 443} else f"{parsed.scheme}://{parsed.hostname}:{parsed.port}"
        if parsed.scheme != "https" or parsed.username or parsed.password or parsed.fragment or origin not in self.allowed_origins:
            raise ValueError("source_url must be an allowed absolute HTTPS object URL")
        decoded_path = parsed.path
        for _ in range(5):
            if "\\" in decoded_path or any(part in {".", ".."} for part in decoded_path.split("/")):
                raise ValueError("source_url must not contain path traversal")
            decoded = unquote(decoded_path)
            if decoded == decoded_path:
                break
            decoded_path = decoded
        else:
            raise ValueError("source_url path has excessive encoding")
        download_url = source_url
        for source, target in self.import_rewrites.items():
            if source_url.startswith(source):
                download_url = target + source_url[len(source):]
                break
        try:
            with self.client.stream("GET", download_url, headers={"Accept": "image/*, audio/*, video/*, application/octet-stream"}) as response:
                if not 200 <= response.status_code < 300:
                    raise ExecutionError(f"asset import returned HTTP {response.status_code}")
                length = response.headers.get("content-length")
                if length and not 0 < int(length) <= MAX_ARTIFACT_BYTES:
                    raise ExecutionError("asset import size must be between 1 byte and 1 GiB")
                return self.artifacts.create_from_chunks(project_id=project_id, operation="artifact.import",
                                                         filename=filename, media_type=media_type,
                                                         chunks=response.iter_bytes(), expected_sha256=digest)
        except httpx.HTTPError as error:
            raise ExecutionError("asset import request failed") from error

    def _normalize(self, project_id: str, model: str, prompt: str, duration_seconds: int,
                   aspect_ratio: str, references: dict[str, list[dict[str, str]]],
                   route: str = "h3", quality_profile: str | None = None,
                   audio_guidance: str | None = None, image_guidance: str | None = None,
                   *, allow_legacy_profile: bool = False, image_guides=None) -> tuple[dict[str, object], str]:
        if not isinstance(route, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", route):
            raise ValueError("route must be a lowercase slug")
        service = self._service_for_route(route)
        if quality_profile is None:
            quality_profile = route_quality_profile(route) if service in MODERN_H3_SERVICES else "du-0"
        from .singularity import check_audio_guidance, check_image_guidance
        check_audio_guidance(audio_guidance, service)
        check_image_guidance(image_guidance, service)
        from .image_guides import check_route as check_image_guides
        check_image_guides(image_guides, service, image_guidance)
        if quality_profile not in {"fasth3-nvfp4", "du-0"}:
            raise ValueError("quality_profile_not_available")
        if service in MODERN_H3_SERVICES:
            allowed_profiles = (
                {"fasth3-nvfp4", "du-0"}
                if (allow_legacy_profile and service == "h3-singularity")
                else {route_quality_profile(route)}
            )
            if quality_profile not in allowed_profiles:
                raise ValueError("quality_profile_not_available")
        elif quality_profile != "du-0":
            raise ValueError("quality_profile_not_available")
        if service in {"h3-sol", "h3-vdn"} and not 5 <= duration_seconds <= 15:
            raise ValueError("Selected channel duration must be an integer from 5 to 15 seconds")
        if model != "minimax-h3-ref2va":
            raise ValueError("model must be minimax-h3-ref2va")
        if type(duration_seconds) is not int or not 4 <= duration_seconds <= 15 or not prompt.strip():
            raise ValueError("duration_seconds must be an integer from 4 to 15 and prompt must not be empty")
        from .singularity import ASPECT_RATIOS, output_spec
        if service in MODERN_H3_SERVICES and aspect_ratio not in ASPECT_RATIOS:
            raise ValueError("Unsupported Singularity aspect_ratio")
        if service not in MODERN_H3_SERVICES and aspect_ratio != "9:16":
            raise ValueError("Selected local H3 channel supports only 9:16; query video.capabilities before submission")
        limits = {"images": 9, "videos": 3, "audios": 3}
        if not isinstance(references, dict) or set(references) - limits.keys() or any(not isinstance(v, list) for v in references.values()):
            raise ValueError("references must contain only images, videos and audios arrays")
        if service in MODERN_H3_SERVICES and not any(references.values()):
            raise ValueError("at least one reference is required")
        if service not in MODERN_H3_SERVICES and not references.get("images") and not references.get("videos"):
            raise ValueError("at least one image or video reference is required")
        if service in {"h3-vdn", *MODERN_H3_SERVICES} and sum(len(references.get(k, [])) for k in limits) > 12:
            raise ValueError("Selected route supports at most 12 references")
        if audio_guidance == "timeline" and (len(references.get("audios", [])) != 1 or references.get("videos")):
            raise ValueError("timeline_requires_one_audio_and_no_video")
        if audio_guidance == "timeline" and duration_seconds > 14:
            raise ValueError("timeline_audio_requested_seconds_must_be_4_to_14")
        reference_bytes = 0
        media_by_kind = {kind: [] for kind in limits}
        normalized: dict[str, list[dict[str, str]]] = {}
        for kind, limit in limits.items():
            items = references.get(kind, [])
            if len(items) > limit:
                raise ValueError(f"too many {kind} references")
            normalized[kind] = []
            for item in items:
                if not isinstance(item, dict) or set(item) != {"artifact_id", "purpose"} or not isinstance(item["purpose"], str):
                    raise ValueError("reference requires only artifact_id and purpose")
                artifact = self.artifacts.get(item["artifact_id"], project_id)
                reference_bytes += artifact.size
                expected_prefix = {"images": "image/", "videos": "video/", "audios": "audio/"}[kind]
                if not artifact.media_type.startswith(expected_prefix) or not item.get("purpose", "").strip():
                    raise ValueError(f"invalid {kind} reference")
                normalized[kind].append({"artifact_id": artifact.artifact_id, "purpose": item["purpose"].strip()})
                if service in MODERN_H3_SERVICES:
                    from .media_validation import validate_reference_media
                    media_by_kind[kind].append(validate_reference_media(self.artifacts.content_path(artifact), artifact.media_type))
        if service == "h3-vdn" and reference_bytes > 2 * 1024**3:
            raise ValueError("VDN references exceed 2 GiB")
        request = {"project_id": project_id, "model": model, "prompt": prompt.strip(),
                   "duration_seconds": duration_seconds, "aspect_ratio": aspect_ratio,
                   "references": normalized, "quality_profile": quality_profile}
        request["route"] = route
        if image_guidance is not None:
            request["image_guidance"] = image_guidance
        if audio_guidance is not None:
            request["audio_guidance"] = audio_guidance
        if service in MODERN_H3_SERVICES:
            for kind in ("videos", "audios"):
                if sum(m["duration_seconds"] for m in media_by_kind[kind]) > 15.001:
                    raise ValueError(f"{kind} references exceed 15 seconds in total")
            visuals = media_by_kind["images"] or media_by_kind["videos"]
            request["resolved_output"] = output_spec(aspect_ratio, duration_seconds, visuals[0] if visuals else None)
            if image_guides is not None:
                from .image_guides import validate as validate_image_guides
                request["image_guides"] = validate_image_guides(image_guides, media_by_kind["images"], request["resolved_output"])
            if image_guidance == "first_frame":
                if not media_by_kind["images"]:
                    raise ValueError("first_frame_requires_image")
                image = media_by_kind["images"][0]
                if any(image[k] != request["resolved_output"][k] for k in ("width", "height")):
                    raise ValueError("first_frame_canvas_mismatch")
            if audio_guidance == "timeline":
                from .singularity import validate_timeline_wav
                audio = self.artifacts.get(normalized["audios"][0]["artifact_id"], project_id)
                if audio.media_type != "audio/wav":
                    raise ValueError("timeline_audio_requires_pcm_wav")
                request["timeline_audio"] = validate_timeline_wav(self.artifacts.content_path(audio), request["resolved_output"]["frames"])
            for media in media_by_kind["videos"]:
                count = min(media["resampled_frames"], request["resolved_output"]["frames"])
                count -= (count - 5) % 17
                media.update(conditioning_frames=count, conditioning_duration_seconds=count / 24,
                             soundtrack_alignment="same_interval_as_video")
            request["reference_media"] = media_by_kind
            mapping = []
            audio_index = 0
            for kind, label in (("images", "Picture"), ("videos", "Video"), ("audios", "Audio")):
                for index, (item, media) in enumerate(zip(normalized[kind], media_by_kind[kind]), 1):
                    if kind == "videos" and media["has_audio"]:
                        audio_index += 1
                        mapping.append({"tag": f"<Audio {audio_index}>", "artifact_id": item["artifact_id"], "role": "video_soundtrack"})
                    if kind == "audios":
                        audio_index += 1
                    mapping.append({"tag": f"<{label} {audio_index if kind == 'audios' else index}>",
                                    "artifact_id": item["artifact_id"], "purpose": item["purpose"], "role": kind})
            request["reference_mapping"] = mapping
        canonical = json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return request, "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()

    def generate(self, *, project_id: str, idempotency_key: str, model: str, prompt: str,
                 duration_seconds: int, aspect_ratio: str,
                 references: dict[str, list[dict[str, str]]], route: str | None = None,
                 quality_profile: str | None = None, mode: str | None = None,
                 resolution: str | None = None, postprocess: dict | None = None,
                 channel_account_id: str | None = None, budget_limit: str | None = None,
                 price_ceiling: float | None = None, audio_guidance: str | None = None,
                 image_guidance: str | None = None,
                 image_guides=None,
                 workflow_params: dict[str, object] | None = None,
                 upscale: str | None = None) -> TaskRecord:
        with self._lock:
            project_id = require_project_id(project_id)
            if not idempotency_key.strip() or len(idempotency_key) > 128:
                raise ValueError("idempotency_key is invalid")
            explicit_route = route
            if explicit_route in {None, "local"} and isinstance(model, str) and model.strip().startswith("comfyui:"):
                explicit_route = "comfyui"
            explicit_qp = quality_profile
            existing_hint = self.tasks.find_idempotency(project_id, idempotency_key) if explicit_route is None else None
            route = explicit_route if explicit_route is not None else (self._record_route(existing_hint) if existing_hint is not None else self.runtime_route)
            service = self._service_for_route(route)
            from .singularity import check_audio_guidance, check_image_guidance
            check_audio_guidance(audio_guidance, service)
            check_image_guidance(image_guidance, service)
            from .image_guides import check_route as check_image_guides
            check_image_guides(image_guides, service, image_guidance)
            if route != "higgsfield" and price_ceiling is not None:
                raise ValueError("price_ceiling_not_supported")
            if route not in {'fal', 'grok', 'google', 'google-flow'} and (channel_account_id is not None or budget_limit is not None):
                raise ValueError('channel_budget_not_supported')
            if route != "comfyui" and workflow_params is not None:
                raise ValueError("unsupported_parameter")
            if route != "google-flow" and upscale is not None:
                raise ValueError("unsupported_upscale")
            from .delivery import normalize, authorize
            normalize(postprocess, route)
            if route == "comfyui":
                with self.tasks.exclusive():
                    return self.comfyui.generate(
                        project_id=project_id,
                        idempotency_key=idempotency_key,
                        model=model,
                        prompt=prompt,
                        duration_seconds=duration_seconds,
                        aspect_ratio=aspect_ratio,
                        references=references,
                        quality_profile=quality_profile,
                        mode=mode,
                        resolution=resolution,
                        workflow_params=workflow_params,
                    )
            if route == "google-flow":
                with self.tasks.exclusive():
                    return self.google_flow.generate(project_id=project_id, idempotency_key=idempotency_key,
                        model=model, prompt=prompt, duration_seconds=duration_seconds, aspect_ratio=aspect_ratio,
                        references=references, quality_profile=quality_profile, mode=mode, resolution=resolution,
                        budget_limit=budget_limit, channel_account_id=channel_account_id, upscale=upscale)
            if route == "higgsfield":
                with self.tasks.exclusive():
                    return self.higgsfield.generate(project_id=project_id, idempotency_key=idempotency_key,
                        model=model, prompt=prompt, duration_seconds=duration_seconds, aspect_ratio=aspect_ratio,
                        references=references, quality_profile=quality_profile, mode=mode, resolution=resolution,
                        price_ceiling=price_ceiling)
            if route == "grok":
                with self.tasks.exclusive():
                    return self.grok.generate(project_id=project_id, idempotency_key=idempotency_key,
                        model=model, prompt=prompt, duration_seconds=duration_seconds, aspect_ratio=aspect_ratio,
                        references=references, quality_profile=quality_profile, mode=mode, resolution=resolution,
                        channel_account_id=channel_account_id, budget_limit=budget_limit)
            if route == "google":
                with self.tasks.exclusive():
                    return self.google.generate(project_id=project_id, idempotency_key=idempotency_key,
                        model=model, prompt=prompt, duration_seconds=duration_seconds, aspect_ratio=aspect_ratio,
                        references=references, quality_profile=quality_profile, mode=mode, resolution=resolution,
                        channel_account_id=channel_account_id, budget_limit=budget_limit)
            model = model or "minimax-h3-ref2va"
            aspect_ratio = aspect_ratio or "16:9"
            if route == "fal":
                resolved_qp = quality_profile or "du-0"
                from .providers.fal import FAL_LIP_PUBLIC_MODEL
                allowed_modes = {None, "lip_sync"} if model == FAL_LIP_PUBLIC_MODEL else {None, "reference_to_video"}
                if mode not in allowed_modes or resolved_qp != "du-0":
                    raise ValueError("unsupported_parameter")
                with self.tasks.exclusive():
                    return self.fal.generate(project_id=project_id, idempotency_key=idempotency_key,
                                             model=model, prompt=prompt, duration_seconds=duration_seconds,
                                             aspect_ratio=aspect_ratio, references=references,
                                             channel_account_id=channel_account_id, budget_limit=budget_limit,
                                             resolution=resolution)
            allowed_modes = {None, "reference_to_video"} if service in MODERN_H3_SERVICES else {None}
            if mode not in allowed_modes or resolution is not None:
                raise ValueError("unsupported_parameter")

            self._begin_reservation()
            try:
                with self.tasks.exclusive():
                    existing = self.tasks.find_idempotency(project_id, idempotency_key)
                    route = explicit_route if explicit_route is not None else (self._record_route(existing) if existing is not None else self.runtime_route)
                    service = self._service_for_route(route)
                    check_audio_guidance(audio_guidance, service)
                    check_image_guidance(image_guidance, service)
                    normalize(postprocess, route)
                    allowed_modes = {None, "reference_to_video"} if service in MODERN_H3_SERVICES else {None}
                    if mode not in allowed_modes or resolution is not None:
                        raise ValueError("unsupported_parameter")
                    allow_legacy_profile = False
                    if explicit_qp is None:
                        if (
                            existing is not None
                            and self._record_route(existing) == route
                            and isinstance(existing.request.get("quality_profile"), str)
                        ):
                            resolved_qp = existing.request["quality_profile"]
                            allow_legacy_profile = True
                        elif service in MODERN_H3_SERVICES:
                            resolved_qp = route_quality_profile(route)
                        else:
                            resolved_qp = "du-0"
                    else:
                        resolved_qp = explicit_qp

                    request, digest = self._normalize(
                        project_id, model, prompt, duration_seconds, aspect_ratio,
                        references, route, resolved_qp, audio_guidance, image_guidance,
                        allow_legacy_profile=allow_legacy_profile,
                        image_guides=image_guides,
                    )
                    request, digest = self.delivery.prepare(request, digest, postprocess, check=False)
                    authority = authorize(self.client, project_id) if postprocess is not None else None
                    if existing:
                        if existing.input_digest != digest:
                            raise TaskConflict("idempotency key already exists with different input")
                        return existing
                    if postprocess is not None:
                        self.delivery.prepare(request, digest, postprocess)
                    runtime_url, runtime_headers, runtime_version, runtime_route = self.runtime(route)
                    prefetched_health: dict[str, object] | None = None
                    if service == "h3-singularity":
                        try:
                            health_resp = self.client.get(f"{runtime_url}/health", headers=runtime_headers, timeout=10)
                            if health_resp.status_code != 200:
                                raise ExecutionError("runtime_not_ready")
                            health_json = health_resp.json()
                            if not isinstance(health_json, dict) or health_json.get("ready") is not True:
                                raise ExecutionError("runtime_not_ready")
                            if health_json.get("default_quality_profile") not in (None, "du-0"):
                                raise ExecutionError("runtime_not_ready")
                            prefetched_health = health_json
                        except ExecutionError:
                            raise
                        except (httpx.HTTPError, ValueError) as exc:
                            raise ExecutionError("runtime_not_ready") from exc
                    conditions = []
                    material_tags = []
                    singular = {"images": "image", "videos": "video", "audios": "audio"}
                    tag_name = {"images": "Picture", "videos": "Video", "audios": "Audio"}
                    # Diffusers numbers video soundtracks as audio references too. Put explicit
                    # audio first so <Audio 1> continues to name the first audio Artifact.
                    kinds = ("images", "audios", "videos") if service == "h3-vdn" else ("images", "videos", "audios")
                    for kind in kinds:
                        for index, item in enumerate(request["references"][kind], start=1):
                            conditions.append({"type": singular[kind],
                                               "uri": f"{self.runtime_artifact_url}/runtime-artifacts/{item['artifact_id']}/content",
                                               "role": "reference"})
                            if service in {"h3-sol", "h3-vdn", *MODERN_H3_SERVICES}:
                                asset = self.artifacts.get(item["artifact_id"], project_id)
                                conditions[-1].update(sha256=asset.sha256, size=asset.size)
                            material_tags.append(f"<{tag_name[kind]} {index}> is the approved {item['purpose']} reference")
                    compiled_prompt = request["prompt"] if service in MODERN_H3_SERVICES else "; ".join(material_tags) + ". " + request["prompt"]
                    steps = (
                        H3_PROFILE_NFE[resolved_qp]
                        if service in MODERN_H3_SERVICES
                        else (4 if service in {"h3-vdn", "h3-sol"} else 21)
                    )
                    payload = {"model": "MiniMaxAI/MiniMax-H3", "task": "ref2va", "prompt": compiled_prompt,
                               "seconds": duration_seconds, "conditions": conditions,
                               "target": {"short_edge": 768, "aspect_ratio": aspect_ratio, "duration_seconds": float(duration_seconds)},
                               "num_outputs_per_prompt": 1, "num_inference_steps": steps, "flow_shift": 12.0,
                               "audio_flow_shift": 3.0, "seed": 7,
                               "quality_profile": resolved_qp}
                    if "image_guidance" in request:
                        payload["image_guidance"] = request["image_guidance"]
                    if "image_guides" in request:
                        payload["image_guides"] = request["image_guides"]
                    if "audio_guidance" in request:
                        payload["audio_guidance"] = request["audio_guidance"]
                    # Persist the attempt before calling the runtime. An ambiguous network
                    # failure must not permit a duplicate GPU request under the same key.
                    reserved = self.tasks.create(project_id=project_id, idempotency_key=idempotency_key,
                                                 input_digest=digest, request=request, runtime_task_id="", status="queued",
                                                 authority=authority, runtime_endpoint=runtime_url,
                                                 runtime_version=runtime_version, runtime_route=runtime_route,
                                                 provider_state={"gpu_dispatched": False})
                    reserved = self.tasks.update(reserved, service=service, runtime_version=runtime_version, runtime_route=runtime_route,
                                                 runtime_endpoint=runtime_url, authority=authority,
                                                 delivery=self.delivery.initial(reserved) if postprocess is not None else None)
                    with self._state_guard:
                        self._submitting_tasks.add(reserved.video_task_id)
            finally:
                self._end_reservation()

        if service == "h3-vdn":
            payload["project_id"] = project_id
        if service in {"h3-sol", "h3-vdn", *MODERN_H3_SERVICES}:
            payload["idempotency_key"] = reserved.video_task_id
        return self._dispatch_local_generation(
            reserved,
            payload=payload,
            already_marked_submitting=True,
            prefetched_health=prefetched_health,
        )

    def _build_local_generation_payload(self, record: TaskRecord) -> dict[str, object]:
        service = record.service
        project_id = record.project_id
        request = record.request
        resolved_qp = request["quality_profile"]
        duration_seconds = request["duration_seconds"]
        aspect_ratio = request["aspect_ratio"]
        conditions = []
        material_tags = []
        singular = {"images": "image", "videos": "video", "audios": "audio"}
        tag_name = {"images": "Picture", "videos": "Video", "audios": "Audio"}
        kinds = ("images", "audios", "videos") if service == "h3-vdn" else ("images", "videos", "audios")
        for kind in kinds:
            for index, item in enumerate(request["references"][kind], start=1):
                conditions.append({
                    "type": singular[kind],
                    "uri": f"{self.runtime_artifact_url}/runtime-artifacts/{item['artifact_id']}/content",
                    "role": "reference",
                })
                if service in {"h3-sol", "h3-vdn", *MODERN_H3_SERVICES}:
                    asset = self.artifacts.get(item["artifact_id"], project_id)
                    conditions[-1].update(sha256=asset.sha256, size=asset.size)
                material_tags.append(f"<{tag_name[kind]} {index}> is the approved {item['purpose']} reference")
        compiled_prompt = (
            request["prompt"]
            if service in MODERN_H3_SERVICES
            else "; ".join(material_tags) + ". " + request["prompt"]
        )
        steps = (
            H3_PROFILE_NFE[resolved_qp]
            if service in MODERN_H3_SERVICES
            else (4 if service in {"h3-vdn", "h3-sol"} else 21)
        )
        payload: dict[str, object] = {
            "model": "MiniMaxAI/MiniMax-H3",
            "task": "ref2va",
            "prompt": compiled_prompt,
            "seconds": duration_seconds,
            "conditions": conditions,
            "target": {
                "short_edge": 768,
                "aspect_ratio": aspect_ratio,
                "duration_seconds": float(duration_seconds),
            },
            "num_outputs_per_prompt": 1,
            "num_inference_steps": steps,
            "flow_shift": 12.0,
            "audio_flow_shift": 3.0,
            "seed": 7,
            "quality_profile": resolved_qp,
        }
        if "image_guidance" in request:
            payload["image_guidance"] = request["image_guidance"]
        if "image_guides" in request:
            payload["image_guides"] = request["image_guides"]
        if "audio_guidance" in request:
            payload["audio_guidance"] = request["audio_guidance"]
        if service == "h3-vdn":
            payload["project_id"] = project_id
        if service in {"h3-sol", "h3-vdn", *MODERN_H3_SERVICES}:
            payload["idempotency_key"] = record.video_task_id
        return payload

    def _dispatch_local_generation(
        self,
        record: TaskRecord,
        *,
        payload: dict[str, object] | None = None,
        already_marked_submitting: bool = False,
        prefetched_health: dict[str, object] | None = None,
    ) -> TaskRecord:
        if not already_marked_submitting:
            with self._state_guard:
                self._submitting_tasks.add(record.video_task_id)

        service = record.service
        route = self._record_route(record)
        image_guidance = record.request.get("image_guidance")
        audio_guidance = record.request.get("audio_guidance")

        def _fail_pre_submit(
            code: str,
            message: str,
            *,
            retryable: bool = False,
            extra: dict[str, object] | None = None,
        ) -> TaskRecord:
            err: dict[str, object] = {"code": code, "message": message}
            if retryable:
                err["retryable"] = True
            if extra:
                err.update(extra)
            cleaned_pstate = {
                k: v
                for k, v in (record.provider_state or {}).items()
                if k not in {"waiting_reason", "gpu_dispatched"}
            }
            cleaned_pstate["worker_settled"] = True
            updates: dict[str, object] = {
                "status": "failed",
                "error": err,
                "provider_state": cleaned_pstate,
            }
            if record.delivery is not None:
                updates["delivery"] = {
                    **record.delivery,
                    "status": "failed",
                    "stage": "generation",
                    "error": err,
                    "completed_at": datetime.now(UTC).isoformat(),
                }
            updated = self.tasks.update(record, **updates)
            self.release_local_slots(updated.video_task_id, force=True)
            return self.maybe_release_scheduler_lease(updated)

        try:
            runtime_url, runtime_headers, _, _ = self.runtime(route)
        except ExecutionError as exc:
            with self._state_guard:
                self._submitting_tasks.discard(record.video_task_id)
            if str(exc) == "route_unavailable":
                return _fail_pre_submit("route_unavailable", MESSAGES["route_unavailable"])
            raise
        runtime_url = record.runtime_endpoint or runtime_url

        acquired = False
        post_attempted = False
        preparation_stage = "local_gpu_admission"
        try:
            grant_headers: dict[str, str] = {}
            local_gating = bool((not self.scheduler.enabled) and (self.gpu.enabled or self.stage_slot.enabled))
            if service in LOCAL_H3_SERVICES and self.engine_gate.enabled:
                target_ident = self.probe_runtime_identity(runtime_url, runtime_headers)
                try:
                    acquired = self.acquire_engine_slot(
                        record.video_task_id,
                        service,
                        runtime_identity=target_ident,
                        record=record,
                    )
                except LeaseBusy:
                    return _fail_pre_submit("gpu_busy", MESSAGES["gpu_busy"], retryable=True)
                if not acquired:
                    return self.defer_local_gpu_queue(record, waiting_reason="engine_slot")
            elif service in LOCAL_H3_SERVICES and local_gating:
                try:
                    acquired = self.acquire_local_gpu(record.video_task_id, service, record=record)
                except LeaseBusy:
                    return _fail_pre_submit("gpu_busy", MESSAGES["gpu_busy"], retryable=True)
                if not acquired:
                    return self.defer_local_gpu_queue(record)

            preparation_stage = "scheduler_admission"
            if self.scheduler.enabled and service in LOCAL_H3_SERVICES:
                try:
                    sched_ok, record, grant_headers = self.acquire_scheduler_grant(
                        record,
                        service,
                        runtime_url=runtime_url,
                        runtime_headers=runtime_headers,
                        bind_immediately=True,
                    )
                except LeaseBusy:
                    return _fail_pre_submit("gpu_busy", MESSAGES["gpu_busy"], retryable=True)
                if not sched_ok:
                    return record

            preparation_stage = "target_binding"
            if self.scheduler.enabled and service in LOCAL_H3_SERVICES:
                record, grant_headers = self.ensure_scheduler_target_bound(
                    record,
                    runtime_url=runtime_url,
                    runtime_headers=runtime_headers,
                )

            preparation_stage = "runtime_readiness"
            if service in {"h3-vdn", *MODERN_H3_SERVICES}:
                try:
                    if prefetched_health is not None:
                        health_data = prefetched_health
                    else:
                        health = self.client.get(f"{runtime_url}/health", headers=runtime_headers, timeout=10)
                        if health.status_code == 503:
                            return _fail_pre_submit(
                                "runtime_not_ready",
                                "H3 runtime is not ready; generation was not submitted",
                                retryable=True,
                            )
                        health.raise_for_status()
                        health_data = health.json()
                    if not isinstance(health_data, dict) or not isinstance(health_data.get("ready"), bool):
                        raise ValueError("Invalid readiness response")
                    if image_guidance == "first_frame":
                        from .singularity import runtime_supports_first_frame
                        if not runtime_supports_first_frame(health_data):
                            return _fail_pre_submit(
                                "first_frame_not_supported",
                                "Selected runtime does not support first-frame guidance; generation was not submitted",
                            )
                    if record.request.get("image_guides") is not None:
                        from .image_guides import runtime_supports as supports_image_guides
                        if not supports_image_guides(health_data):
                            return _fail_pre_submit(
                                "image_guides_not_supported",
                                "Selected runtime does not support single-frame image guides; generation was not submitted",
                            )
                    if audio_guidance == "timeline":
                        from .singularity import runtime_supports_timeline
                        if not runtime_supports_timeline(health_data):
                            return _fail_pre_submit(
                                "timeline_audio_not_supported",
                                "Selected runtime does not support timeline audio; generation was not submitted",
                            )
                    if not health_data["ready"]:
                        return _fail_pre_submit(
                            "runtime_not_ready",
                            "H3 runtime is not ready; generation was not submitted",
                            retryable=True,
                        )
                except (httpx.ConnectError, httpx.ConnectTimeout):
                    return _fail_pre_submit(
                        "runtime_unavailable",
                        "H3 runtime is unreachable; generation was not submitted",
                    )
                except (httpx.HTTPError, ValueError):
                    return _fail_pre_submit(
                        "runtime_health_check_failed",
                        "H3 readiness check failed; generation was not submitted",
                    )

            preparation_stage = "payload"
            if payload is None:
                payload = self._build_local_generation_payload(record)

            dispatched_pstate = {
                k: v for k, v in (record.provider_state or {}).items() if k != "waiting_reason"
            }
            dispatched_pstate["gpu_dispatched"] = True
            record = self.tasks.update(record, provider_state=dispatched_pstate)

            try:
                post_headers = {**runtime_headers, **grant_headers}
                post_attempted = True
                response = self.client.post(f"{runtime_url}/v1/videos", json=payload, headers=post_headers)
                response.raise_for_status()
                runtime_task_id = response.json()["id"]
                if not isinstance(runtime_task_id, str) or not runtime_task_id.strip():
                    raise ValueError("Invalid runtime task id")
                return self.tasks.update(
                    record,
                    runtime_task_id=runtime_task_id,
                    status="queued",
                    error=None,
                    dispatched_at=datetime.now(UTC).isoformat(),
                )
            except (httpx.ConnectError, httpx.ConnectTimeout):
                return _fail_pre_submit(
                    "runtime_unavailable",
                    "H3 runtime is unreachable; generation was not submitted",
                )
            except httpx.HTTPStatusError as error:
                if 400 <= error.response.status_code < 500:
                    rt_code = self._extract_safe_runtime_reject_code(error.response)
                    detail_msg = (
                        f"Runtime rejected submission (HTTP {error.response.status_code}: {rt_code})"
                        if rt_code else
                        f"Runtime rejected submission (HTTP {error.response.status_code})"
                    )
                    return _fail_pre_submit(
                        "runtime_rejected",
                        detail_msg,
                        extra={"runtime_error_code": rt_code} if rt_code else None,
                    )
                return self.tasks.update(
                    record,
                    status="queued" if service in MODERN_H3_SERVICES else "failed",
                    error={
                        "code": "submission_unconfirmed",
                        "message": "Runtime submission could not be confirmed; do not resubmit automatically",
                    },
                )
            except (httpx.HTTPError, KeyError, ValueError, TypeError):
                return self.tasks.update(
                    record,
                    status="queued" if service in MODERN_H3_SERVICES else "failed",
                    error={
                        "code": "submission_unconfirmed",
                        "message": "Runtime submission could not be confirmed; do not resubmit automatically",
                    },
                )
        except Exception:
            if post_attempted:
                # Once POST starts, even an unexpected client/response error
                # cannot prove the runtime did not accept the request.
                return self.tasks.update(record, status="queued", error={
                    "code": "submission_unconfirmed",
                    "message": "Runtime submission could not be confirmed; retain the original task and key",
                })
            # No runtime POST was attempted in this dispatch. Record this fact
            # before cleanup so a preparation error cannot leave an orphan queue.
            return _fail_pre_submit(
                "submission_preparation_failed",
                f"Local generation preparation failed at {preparation_stage} before runtime submission",
                retryable=True,
            )
        finally:
            with self._state_guard:
                self._submitting_tasks.discard(record.video_task_id)
            if acquired:
                # A failed HTTP observation is not evidence of stopped GPU
                # work. Reconcile the durable task set, including unknowns.
                self.release_or_reconcile_local_gpu(record.video_task_id)

    def reconcile_expired_admissions(self) -> None:
        """Read-only scheduler reconciliation; never acquires or submits inference."""
        root = getattr(self.tasks, "root", None)
        if root is None or not root.is_dir():
            return
        for path in root.glob("video_task_*.json"):
            try:
                with self.tasks.task_lock(path.stem, blocking=False) as acquired:
                    if not acquired:
                        continue
                    record = self.tasks.get(path.stem)
                    cached = (record.provider_state or {}).get("_gpu_lease")
                    if record.status != "queued" or not isinstance(cached, dict) or not cached.get("lease_id"):
                        continue
                    # Refresh even an expired cached receipt from an older server.
                    lease = self.scheduler.get_lease(str(cached["lease_id"]))
                    if (isinstance(lease, dict) and lease.get("lease_id") == cached["lease_id"]
                            and lease.get("state") == "expired"):
                        self._expired_scheduler_admission(record, lease)
            except Exception:
                logging.getLogger(__name__).warning("Expired admission reconciliation deferred: %s", path.stem)

    def recover_ready_engine(self, service, uid):
        if not self.tasks.root.is_dir():
            raise ExecutionError("engine_generation_requires_reconciliation")
        leases = self.scheduler.list_leases()
        for pending in self.engine_journal.pending(service):
            try:
                ptask = self.tasks.get(pending["task_id"])
            except Exception as exc:
                raise ExecutionError("engine_generation_requires_reconciliation") from exc
            if ptask.status not in TERMINAL_TASK_STATUS:
                raise ExecutionError("engine_generation_requires_reconciliation")
            self.reconcile_pending_grant(ptask, pending["attempt_id"], service, None, leases, resume=False)
            self.engine_journal.confirm_acquire(ptask.video_task_id, pending["attempt_id"], service)
        if self.engine_journal.pending(service):
            raise ExecutionError("engine_generation_requires_reconciliation")
        active_lease_ids = {
            str(l.get("lease_id") or "")
            for l in leases
            if l.get("state") not in {"expired", "released"} and l.get("lease_id")
        }
        pending_releases = getattr(self.scheduler, "_pending_releases", None) or {}
        for path in self.tasks.root.iterdir():
            if not path.match("video_task_*.json"):
                continue
            task = TaskRecord.model_validate_json(path.read_bytes())
            ps = task.provider_state or {}
            if service in {task.service, ps.get("_gpu_active_service"), (task.delivery or {}).get("stage")}:
                if ps.get("gpu_dispatched") and task.status not in TERMINAL_TASK_STATUS:
                    raise ExecutionError("engine_generation_requires_reconciliation")
                if ps.get("_gpu_lease_owned") and not ps.get("_gpu_lease_released"):
                    lease_doc = ps.get("_gpu_lease") if isinstance(ps.get("_gpu_lease"), dict) else {}
                    lease_id = str(lease_doc.get("lease_id") or "")
                    if (
                        task.status in TERMINAL_TASK_STATUS
                        and ps.get("worker_settled") is not False
                        and lease_id not in active_lease_ids
                        and lease_id not in pending_releases
                    ):
                        ps = {**ps, "_gpu_lease_released": True}
                        self.tasks.update(task, provider_state=ps)
                    else:
                        raise ExecutionError("engine_generation_requires_reconciliation")
        if any(l.get("stage_id") == service and l.get("state") not in {"expired", "released"}
               for l in leases):
            raise ExecutionError("engine_generation_requires_reconciliation")
        self.engine_journal.recover_ready_generation(service, uid, time.time())

    def retire_idle_engine(self, service, *, rollback=False):
        if not self._int8_scaling_enabled():
            return
        journal = self.engine_journal
        state = journal.generation(service)
        if self.gpu.engine_replicas(service) != 1:
            return
        with self._lock:
            if not state:
                url, headers = self._resolve_service_runtime_target(service)
                response = self.client.get(f"{url}/health", headers=headers, timeout=5)
                health = response.json() if response.status_code == 200 else {}
                identity = health.get("runtime_identity")
                if health.get("ready") is True and self._has_concrete_runtime_identity(identity):
                    self.recover_ready_engine(service, identity["pod_uid"])
                return
            previous = self._engine_idle_observations.pop(service, None)
            self.scheduler.flush_pending_releases()
            with self.scheduler._journal_lock:
                if self.scheduler._pending_releases:
                    return
            owners = set()
            latest = state["last_active"]
            if not self.tasks.root.is_dir():
                return
            for pending in journal.pending(service):
                task = self.tasks.get(pending["task_id"])
                if task.status not in TERMINAL_TASK_STATUS:
                    return
                self.reconcile_pending_grant(task, pending["attempt_id"], service, None,
                                             self.scheduler.list_leases(), resume=False)
                journal.confirm_acquire(task.video_task_id, pending["attempt_id"], service)
            for path in self.tasks.root.iterdir():
                if not path.match("video_task_*.json"):
                    continue
                rec = TaskRecord.model_validate_json(path.read_bytes())
                ps = rec.provider_state or {}
                pipeline = rec.delivery or {}
                if rec.service != service and ps.get("_gpu_active_service") != service and pipeline.get("stage") != service:
                    continue
                owners.add(rec.video_task_id)
                if self.collector.eligible(rec) or (rec.collection or {}).get("state") in {"downloading", "retry_wait"}:
                    return
                if rec.status not in TERMINAL_TASK_STATUS or pipeline.get("status") in {"queued", "running"}:
                    return
                if ps.get("worker_settled") is False:
                    return
                lease = ps.get("_gpu_lease") or {}
                reconciliation = ps.get("admission_reconciliation") or {}
                sealed_without_grant = (
                    lease.get("state") == "expired" and lease.get("never_granted") is True
                    and ps.get("gpu_dispatched") is False and ps.get("worker_settled") is True
                    and reconciliation.get("outcome") == "unstarted_fence_sealed"
                    and reconciliation.get("runtime_task_found") is False
                )
                if ps.get("_gpu_lease_owned") and not ps.get("_gpu_lease_released") and not sealed_without_grant:
                    return
                if rec.completed_at:
                    latest = max(latest, datetime.fromisoformat(rec.completed_at).timestamp())
            with self._state_guard:
                if owners.intersection(self._submitting_tasks):
                    return
            with self.collector.lock:
                if owners.intersection(self.collector.active):
                    return
            for lease in self.scheduler.list_leases():
                if lease.get("state") not in {"expired", "released"} and (
                    lease.get("stage_id") == service or lease.get("holder_task_id") in owners
                    or lease.get("consumer_kind") == "video." + service):
                    return
            # Wall time survives restarts. The process-local observation also requires
            # a full idle interval even if the wall clock jumps forwards.
            if not rollback:
                idle_key = (state["generation"], latest)
                if previous is None or previous[0] != idle_key:
                    previous = (idle_key, time.monotonic())
                self._engine_idle_observations[service] = previous
                if (time.monotonic() - previous[1] < self.gpu.idle_seconds
                        or time.time() - latest < self.gpu.idle_seconds):
                    return
            from contextlib import closing
            with closing(journal.connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                current = db.execute("SELECT * FROM engine_scale_state WHERE service=?", (service,)).fetchone()
                if not current or dict(current) != state:
                    return
                if db.execute("SELECT 1 FROM pending_lease_acquires WHERE service=? LIMIT 1", (service,)).fetchone():
                    return
                url, headers = self._resolve_service_runtime_target(service)
                try:
                    resp = self.client.get(f"{url}/health", headers=headers, timeout=5)
                    body = resp.json() if resp.status_code == 200 else None
                except (ValueError, httpx.HTTPError):
                    body = None
                if body is None:
                    if db.execute("SELECT 1 FROM recovered_engine_generations WHERE service=? AND generation=?",
                                  (service, state["generation"])).fetchone():
                        return
                    if state["bound_pod_uid"] or state["dispatched_pod_uid"]:
                        return
                elif (not isinstance(body, dict) or body.get("gpu_worker_active") is not False
                      or body.get("active_task_ids") != [] or body.get("reap_stalled") is True
                      or not state["woken_pod_uid"]
                      or (body.get("runtime_identity") or {}).get("pod_uid") != state["woken_pod_uid"]):
                    return
                self.gpu.scale_engine(service, 0)

    def reconcile_gpu(self) -> None:
        if self._int8_scaling_enabled():
            for engine in ("regenerate_2k", "character_swap", "lipsync"):
                try:
                    self.retire_idle_engine(engine)
                except Exception:
                    logging.getLogger(__name__).exception("Engine idle reconciliation deferred for %s", engine)
        if self.scheduler.enabled:
            self.reconcile_expired_admissions()
            try:
                self.scheduler.flush_pending_releases()
            except Exception:
                pass
            root = getattr(self.tasks, "root", None)
            if root is not None and root.is_dir():
                try:
                    with os.scandir(root) as entries:
                        for entry in entries:
                            if not entry.name.startswith("video_task_") or not entry.name.endswith(".json"):
                                continue
                            try:
                                rec = TaskRecord.model_validate_json(Path(entry.path).read_text(encoding="utf-8"))
                            except Exception:
                                continue
                            pstate = rec.provider_state or {}
                            lease_doc = pstate.get("_gpu_lease")
                            if (
                                is_lease_granted(lease_doc)
                                and not pstate.get("_gpu_lease_released")
                                and pstate.get("_gpu_lease_owned") is not False
                            ):
                                if rec.status in {"succeeded", "failed", "cancelled"} and pstate.get("worker_settled") is False:
                                    try:
                                        rec = self.status(rec.video_task_id)
                                        pstate = rec.provider_state or {}
                                        lease_doc = pstate.get("_gpu_lease")
                                        if not is_lease_granted(lease_doc) or pstate.get("_gpu_lease_released"):
                                            continue
                                    except Exception:
                                        pass
                                if self.stage_slot.is_task_settled(rec):
                                    self.maybe_release_scheduler_lease(rec)
                                else:
                                    try:
                                        hb_doc = self.scheduler.heartbeat(
                                            str(lease_doc["lease_id"]),
                                            fencing_token=int(lease_doc.get("fencing_token") or 0),
                                            expected_version=int(lease_doc.get("version") or 0),
                                        )
                                        if isinstance(hb_doc, dict) and hb_doc.get("lease_id") == lease_doc.get("lease_id"):
                                            with self.tasks.task_lock(rec.video_task_id, purpose="write"):
                                                fresh = self.tasks.get(rec.video_task_id)
                                                fresh_ps = dict(fresh.provider_state or {})
                                                cur_lease = fresh_ps.get("_gpu_lease")
                                                if (
                                                    isinstance(cur_lease, dict)
                                                    and cur_lease.get("lease_id") == hb_doc.get("lease_id")
                                                    and not fresh_ps.get("_gpu_lease_released")
                                                    and int(hb_doc.get("version") or 0) >= int(cur_lease.get("version") or 0)
                                                ):
                                                    fresh_ps["_gpu_lease"] = hb_doc
                                                    self.tasks.update(fresh, provider_state=fresh_ps)
                                    except Exception:
                                        pass
                except OSError:
                    pass
            self.dispatch_queued_local_tasks()
            return
        if not self.gpu.enabled:
            return
        with self._state_guard:
            in_flight = self._reserving_count > 0 or bool(self._submitting_tasks)
        if in_flight:
            self.gpu.renew_existing()
            return
        if not self._lock.acquire(blocking=False):
            self.gpu.renew_existing()
            return
        try:
            try:
                active = self._local_h3_active()
            except Exception:
                self.gpu.renew_existing()
                raise
            if active:
                if not self.gpu.try_acquire():
                    logging.getLogger(__name__).warning("GPU lease recovery waiting for existing holder")
            else:
                self.gpu.release()
        finally:
            self._lock.release()
        self.dispatch_queued_local_tasks()

    def _local_h3_active(self) -> bool:
        root = getattr(self.tasks, "root", None)
        if root is None or not root.is_dir():
            raise ExecutionError("GPU task reconciliation storage is unavailable")
        saw_interpolate = False
        saw_sr = False
        saw_depth = False
        unsettled_records: list[TaskRecord] = []
        # scandir propagates unreadable-directory errors; glob can silently
        # produce an empty collection and incorrectly imply an idle backend.
        with os.scandir(root) as entries:
            for entry in entries:
                if not entry.name.startswith("video_task_") or not entry.name.endswith(".json"):
                    continue
                record = TaskRecord.model_validate_json(Path(entry.path).read_text(encoding="utf-8"))
                if (record.provider_state or {}).get("gpu_dispatched") is False and (
                    not record.runtime_task_id
                    or record.service in {"sr", "interpolate", "regenerate_2k", "depth", "h3-latent-upscale"}
                ):
                    continue
                if record.service == "interpolate":
                    saw_interpolate = True
                elif record.service == "sr":
                    saw_sr = True
                elif record.service == "depth":
                    saw_depth = True
                if record.service in LOCAL_GPU_SERVICES and (
                    record.status not in TERMINAL_TASK_STATUS or
                    (record.status == "failed" and (record.error or {}).get("code") in
                     {"submission_unconfirmed", "runtime_task_lost"})
                ):
                    return True
                if (record.delivery or {}).get("status") in {"queued", "running"} and (
                    record.service in LOCAL_GPU_SERVICES or record.request.get("route") in MODERN_H3_SERVICES
                ):
                    return True
                if record.service in LOCAL_GPU_SERVICES and (record.provider_state or {}).get("worker_settled") is False:
                    unsettled_records.append(record)

        for record in unsettled_records:
            try:
                if record.service in self.processing:
                    self.processing[record.service].status(record.video_task_id)
                else:
                    self.status(record.video_task_id)
            except Exception:
                return True
            refreshed = self.tasks.get(record.video_task_id)
            if (refreshed.provider_state or {}).get("worker_settled") is False:
                return True

        health_targets: list[tuple[str, dict[str, str]]] = []
        for candidate_route in ("h3-fasth3", "h3-singularity"):
            try:
                c_url, c_headers, _, _ = self.runtime(candidate_route)
                health_targets.append((f"{c_url}/health", c_headers))
            except ExecutionError:
                pass
        try:
            r2k_url, r2k_headers, _ = self.processing["regenerate_2k"]._runtime_target()
            health_targets.append((f"{r2k_url}/health", r2k_headers))
        except ExecutionError:
            pass
        if (
            saw_interpolate
            or "VIDEO_INTERPOLATION_RUNTIME_URL" in os.environ
            or "VIDEO_PROJECT_SERVICE_URL" in os.environ
        ):
            health_targets.append((f"{self.processing['interpolate'].url}/health", {}))
        if saw_sr or "VIDEO_SR_RUNTIME_URL" in os.environ:
            health_targets.append((f"{self.processing['sr'].url}/health", {}))
        if saw_depth or "VIDEO_DEPTH_RUNTIME_URL" in os.environ:
            health_targets.append((f"{self.depth.url}/health", {}))

        for h_url, h_headers in health_targets:
            try:
                resp = self.client.get(h_url, headers=h_headers, timeout=5)
                if resp.status_code == 200:
                    body = resp.json()
                    if isinstance(body, dict) and body.get("gpu_worker_active") is True:
                        return True
            except Exception:
                continue
        return False

    def cancel_generation(self, record: TaskRecord, *, timeout_error: dict[str, object] | None = None) -> TaskRecord:
        record = self.tasks.get(record.video_task_id)
        if record.service == "comfyui":
            return self.comfyui.cancel(record)
        prev_state = dict(record.provider_state or {})
        now_epoch = time.time()
        attempts = int(prev_state.get("_cancel_attempts", 0)) + 1
        worker_settled = bool(prev_state.get("worker_settled", False))
        cancel_delivered = bool(prev_state.get("cancel_delivered", False))
        started_at = prev_state.get("started_at")
        finished_at = prev_state.get("finished_at")
        force_backoff = False

        lease_bound = bool(self._bound_lease_identity(prev_state.get("_gpu_lease")))
        uncertain_untracked = (
            not record.runtime_task_id
            and record.service in MODERN_H3_SERVICES
            and (
                prev_state.get("gpu_dispatched") is not False
                or lease_bound
                or (record.error or {}).get("code") in {
                    "submission_unconfirmed",
                    "gpu_admission_reconciliation_required",
                }
            )
        )
        if uncertain_untracked:
            try:
                runtime_url, runtime_headers, _, _ = self.runtime(self._record_route(record))
                runtime_url = record.runtime_endpoint or runtime_url
                probe_state, recovered_tid, _ = self._probe_runtime_task_acceptance(
                    record, runtime_url, runtime_headers
                )
                if probe_state == "accepted" and recovered_tid:
                    record = self.tasks.update(record, runtime_task_id=recovered_tid)
                elif probe_state == "not_found":
                    lease_doc = prev_state.get("_gpu_lease") if isinstance(prev_state.get("_gpu_lease"), dict) else {}
                    lease_id = str(lease_doc.get("lease_id") or "").strip()
                    fencing_token = int(lease_doc.get("fencing_token") or 0)
                    if lease_id or fencing_token > 0:
                        live_ident = self.probe_runtime_identity(runtime_url, runtime_headers)
                        if self._has_concrete_runtime_identity(live_ident):
                            bound_ident = self._bound_lease_identity(lease_doc)
                            if self._is_bound_container_replaced(bound_ident, live_ident):
                                worker_settled = True
                                cancel_delivered = True
                            else:
                                seal_state, seal_proof = self._seal_expired_lease_on_runtime(
                                    runtime_url,
                                    runtime_headers,
                                    lease_id=lease_id,
                                    fencing_token=fencing_token,
                                    expected_pod_uid=str(bound_ident.get("pod_uid") or ""),
                                    expected_container_id=str(bound_ident.get("container_id") or ""),
                                    expected_boot_id=str(bound_ident.get("boot_id") or ""),
                                    require_worker_idle=(prev_state.get("worker_settled") is False),
                                )
                                if seal_state == "sealed":
                                    post_state, post_tid, _ = self._probe_runtime_task_acceptance(
                                        record, runtime_url, runtime_headers
                                    )
                                    if post_state == "accepted" and post_tid:
                                        record = self.tasks.update(record, runtime_task_id=post_tid)
                                    elif post_state == "not_found":
                                        if isinstance(seal_proof, dict):
                                            prev_state["reclaim_proof"] = dict(seal_proof)
                                        worker_settled = True
                                        cancel_delivered = True
                                    else:
                                        force_backoff = True
                                else:
                                    force_backoff = True
                        else:
                            force_backoff = True
                    elif prev_state.get("gpu_dispatched") is False:
                        worker_settled = True
                        cancel_delivered = True
                    else:
                        force_backoff = True
                else:
                    force_backoff = True
            except ExecutionError as exc:
                if str(exc) == "route_unavailable":
                    worker_settled = True
                    cancel_delivered = True
                else:
                    force_backoff = True

        if not uncertain_untracked and (prev_state.get("gpu_dispatched") is False or not record.runtime_task_id):
            worker_settled = True
            cancel_delivered = True
        elif record.runtime_task_id:
            try:
                runtime_url, runtime_headers, _, _ = self.runtime(self._record_route(record))
                runtime_url = record.runtime_endpoint or runtime_url
                resp = self.client.delete(
                    f"{runtime_url}/v1/videos/{record.runtime_task_id}",
                    headers=runtime_headers,
                    timeout=15,
                )
                if resp.status_code == 200:
                    body = resp.json()
                    worker_settled = bool(body.get("worker_settled", False))
                    started_at = body.get("started_at", started_at)
                    finished_at = body.get("finished_at", finished_at)
                    if (
                        worker_settled
                        or body.get("cancel_requested") is True
                        or body.get("status") in {"cancelled", "canceled", "failed", "succeeded", "completed"}
                    ):
                        cancel_delivered = True
                    else:
                        force_backoff = True
                elif resp.status_code == 409:
                    cancel_delivered = True
                    poll = self.client.get(
                        f"{runtime_url}/v1/videos/{record.runtime_task_id}",
                        headers=runtime_headers,
                        timeout=10,
                    )
                    if poll.status_code == 200:
                        body = poll.json()
                        worker_settled = bool(body.get("worker_settled", True))
                        started_at = body.get("started_at", started_at)
                        finished_at = body.get("finished_at", finished_at)
                elif resp.status_code == 404:
                    worker_settled = True
                    cancel_delivered = True
                else:
                    worker_settled = False
            except ExecutionError as exc:
                if str(exc) == "route_unavailable":
                    worker_settled = True
                    cancel_delivered = True
                else:
                    worker_settled = False
            except (httpx.HTTPError, ValueError, TypeError):
                worker_settled = False

        next_retry_at = (
            0.0
            if cancel_delivered
            else _next_cancel_backoff_epoch(max(attempts, 2) if force_backoff else attempts, now_epoch)
        )
        provider_state = {
            **prev_state,
            "started_at": started_at,
            "finished_at": finished_at,
            "worker_settled": worker_settled,
            "cancel_delivered": cancel_delivered,
            "_cancel_requested": True,
            "_cancel_attempts": attempts,
            "_next_cancel_retry_at": next_retry_at,
        }
        provider_state.pop("waiting_reason", None)
        if prev_state.get("gpu_dispatched") is False:
            provider_state.pop("gpu_dispatched", None)
        if timeout_error is not None and not worker_settled:
            provider_state["_pending_timeout_error"] = timeout_error
            target_status = "running"
            target_error = None
        else:
            provider_state.pop("_pending_timeout_error", None)
            target_status = "failed" if timeout_error is not None else "cancelled"
            target_error = timeout_error or {"code": "cancelled", "message": "Video generation was cancelled"}
        updated = self.tasks.update(
            record,
            status=target_status,
            error=target_error,
            provider_state=provider_state,
        )
        if worker_settled:
            self.stage_slot.release(updated.video_task_id)
            updated = self.maybe_release_scheduler_lease(updated)
        return updated

    def _fail_route_unavailable(self, record: TaskRecord) -> TaskRecord:
        err = {"code": "route_unavailable", "message": MESSAGES["route_unavailable"], "retryable": False}
        cleaned_pstate = {
            k: v
            for k, v in (record.provider_state or {}).items()
            if k not in {"waiting_reason", "gpu_dispatched", "_pending_timeout_error"}
        }
        cleaned_pstate["worker_settled"] = True
        updates: dict[str, object] = {
            "status": "failed",
            "error": err,
            "provider_state": cleaned_pstate,
        }
        if record.delivery is not None and record.delivery.get("status") not in {"succeeded", "failed"}:
            updates["delivery"] = {
                **record.delivery,
                "status": "failed",
                "stage": record.delivery.get("stage") or "generation",
                "error": err,
                "completed_at": datetime.now(UTC).isoformat(),
            }
        updated = self.tasks.update(record, **updates)
        self.release_local_slots(updated.video_task_id, force=True)
        updated = self.maybe_release_scheduler_lease(updated)
        return updated

    def collect_media(self, video_task_id: str) -> TaskRecord:
        """Run heavy media download / Artifact upload outside lightweight status probe pool."""
        record = self.tasks.get(video_task_id)
        if record.status in {"succeeded", "failed", "cancelled"}:
            return record
        if record.service == "higgsfield":
            return self.higgsfield.collect_media(record)
        if record.service == "google-flow":
            return self.google_flow.collect_media(record)
        if record.service == "google":
            return self.google.collect_media(record)
        if record.service == "grok":
            return self.grok.collect_media(record)
        return self.status(video_task_id, defer_collect=False)

    @task_serialized
    def status(self, video_task_id: str, *, defer_collect: bool = False) -> TaskRecord:
        record = self.tasks.get(video_task_id)
        if record.service == "comfyui":
            return self.comfyui.status(record)
        if record.service == "google-flow":
            return self.google_flow.status(record, defer_collect=defer_collect)
        if record.service == "higgsfield":
            return self.higgsfield.status(record, defer_collect=defer_collect)
        if record.service == "grok":
            return self.grok.status(record, defer_collect=defer_collect)
        if record.service == "google":
            return self.google.status(record, defer_collect=defer_collect)
        if record.service == "fal":
            from .providers.fal import FalError
            try:
                return self.fal.status(record)
            except FalError as error:
                raise ExecutionError(str(error)) from error
        if record.service in self.processing:
            return self.processing[record.service].status(video_task_id)
        if record.service == "depth":
            return self.depth.status(video_task_id)
        if record.service == "world_reconstruct":
            return self.world_reconstruct.status(video_task_id)

        if (
            record.service in LOCAL_H3_SERVICES
            and record.status == "queued"
            and (record.error or {}).get("code") == "gpu_admission_reconciliation_required"
        ):
            record = self.reconcile_expired_scheduler_admission(record)
            if record.status in TERMINAL_TASK_STATUS or not record.runtime_task_id:
                return record

        if (
            record.service in LOCAL_H3_SERVICES
            and record.status == "queued"
            and (record.provider_state or {}).get("gpu_dispatched") is False
        ):
            record = self._dispatch_local_generation(record)
            if (record.error or {}).get("code") == "gpu_admission_reconciliation_required":
                record = self.reconcile_expired_scheduler_admission(record)
                if record.status in TERMINAL_TASK_STATUS or not record.runtime_task_id:
                    return record
            else:
                return record

        pstate_init = record.provider_state or {}
        if (
            record.service in LOCAL_H3_SERVICES
            and record.runtime_task_id
            and pstate_init.get("worker_settled") is False
            and (pstate_init.get("_pending_timeout_error") is not None or pstate_init.get("_cancel_requested") is True)
            and pstate_init.get("cancel_delivered") is not True
            and _cancel_backoff_ready(pstate_init, time.time())
        ):
            record = self.cancel_generation(record, timeout_error=pstate_init.get("_pending_timeout_error"))
            if record.status in {"succeeded", "failed", "cancelled"} and (record.provider_state or {}).get("worker_settled") is not False:
                return record
            if (record.provider_state or {}).get("cancel_delivered") is not True:
                return record

        if (record.service in MODERN_H3_SERVICES and not record.runtime_task_id
            and (record.status in {"queued", "running"} or (record.error or {}).get("code") == "submission_unconfirmed")):
            try:
                url, headers, _, _ = self.runtime(self._record_route(record))
            except ExecutionError as exc:
                if str(exc) == "route_unavailable":
                    return self._fail_route_unavailable(record)
                raise
            url = record.runtime_endpoint or url
            try:
                response = self.client.get(f"{url}/v1/videos/by-idempotency/{record.video_task_id}", headers=headers, timeout=10)
                if response.status_code == 404:
                    if record.request.get('postprocess'):
                        # The opted-in workflow owns a durable dispatch intent.
                        # Reusing the exact runtime key closes a crash before POST
                        # as well as a lost response, without duplicate inference.
                        from .delivery import authorize
                        authorize(self.client, record.project_id, record.authority)
                        req = record.request
                        payload = self._build_local_generation_payload(record)
                        if req.get('image_guides') is not None:
                            from .image_guides import runtime_supports
                            health = self.client.get(f'{url}/health', headers=headers, timeout=10)
                            authorize(self.client, record.project_id, record.authority)
                            health.raise_for_status()
                            data = health.json()
                            if not runtime_supports(data) or data.get('ready') is not True:
                                raise ValueError('image_guides_not_supported_or_not_ready')
                        if req.get('image_guidance') == 'first_frame':
                            from .singularity import runtime_supports_first_frame
                            health = self.client.get(f'{url}/health', headers=headers, timeout=10)
                            health.raise_for_status()
                            data = health.json()
                            if not runtime_supports_first_frame(data) or data.get('ready') is not True:
                                raise ValueError('first_frame_not_supported_or_not_ready')
                        acquired = False
                        grant_hdrs: dict[str, str] = {}
                        local_gating = bool((not self.scheduler.enabled) and (self.gpu.enabled or self.stage_slot.enabled))
                        if record.service in LOCAL_H3_SERVICES and self.engine_gate.enabled:
                            target_ident = self.probe_runtime_identity(url, headers)
                            try:
                                acquired = self.acquire_engine_slot(
                                    record.video_task_id,
                                    record.service,
                                    runtime_identity=target_ident,
                                    record=record,
                                )
                            except LeaseBusy:
                                failed_rec = self.tasks.update(
                                    record,
                                    status="failed",
                                    provider_state={**(record.provider_state or {}), "worker_settled": True},
                                    error={"code": "gpu_busy", "message": MESSAGES["gpu_busy"], "retryable": True},
                                )
                                self.release_local_slots(failed_rec.video_task_id, force=True)
                                return self.maybe_release_scheduler_lease(failed_rec)
                            if not acquired:
                                return self.defer_local_gpu_queue(record, waiting_reason="engine_slot")
                        elif local_gating:
                            try:
                                acquired = self.acquire_local_gpu(record.video_task_id, record.service, record=record)
                            except LeaseBusy:
                                failed_rec = self.tasks.update(
                                    record,
                                    status="failed",
                                    provider_state={**(record.provider_state or {}), "worker_settled": True},
                                    error={"code": "gpu_busy", "message": MESSAGES["gpu_busy"], "retryable": True},
                                )
                                self.release_local_slots(failed_rec.video_task_id, force=True)
                                return self.maybe_release_scheduler_lease(failed_rec)
                            if not acquired:
                                return self.defer_local_gpu_queue(record)
                        if self.scheduler.enabled and record.service in LOCAL_H3_SERVICES:
                            try:
                                sched_ok, record, grant_hdrs = self.acquire_scheduler_grant(
                                    record,
                                    record.service,
                                    runtime_url=url,
                                    runtime_headers=headers,
                                    bind_immediately=True,
                                )
                            except LeaseBusy:
                                failed_rec = self.tasks.update(
                                    record,
                                    status="failed",
                                    provider_state={**(record.provider_state or {}), "worker_settled": True},
                                    error={"code": "gpu_busy", "message": MESSAGES["gpu_busy"], "retryable": True},
                                )
                                self.release_local_slots(failed_rec.video_task_id, force=True)
                                return self.maybe_release_scheduler_lease(failed_rec)
                            if not sched_ok:
                                return record
                        if self.scheduler.enabled and record.service in LOCAL_H3_SERVICES:
                            record, grant_hdrs = self.ensure_scheduler_target_bound(
                                record,
                                runtime_url=url,
                                runtime_headers=headers,
                            )
                        try:
                            response = self.client.post(f'{url}/v1/videos', headers={**headers, **grant_hdrs}, json=payload, timeout=30)
                        finally:
                            if acquired:
                                self.release_or_reconcile_local_gpu(record.video_task_id)
                    else:
                    # A delayed submission can still arrive; absence is not
                    # permission to change keys or dispatch another GPU job.
                        return self.tasks.update(record, status="queued", error={
                            "code": "submission_unconfirmed",
                            "message": "Runtime has no confirmed task for this key; submission outcome requires reconciliation",
                        })
                response.raise_for_status()
                recovered = response.json()
                identity = recovered.get("id")
                expected_prefix = "fasth3" if record.service == "h3-fasth3" else "singularity"
                if not isinstance(identity, str) or not re.fullmatch(rf"{expected_prefix}_[0-9a-f]{{32}}", identity):
                    raise ValueError("invalid recovered identity")
            except (httpx.HTTPError, ValueError, AttributeError) as error:
                raise ExecutionError("H3 submission remains unconfirmed; retain the original task and key") from error
            record = self.tasks.update(
                record,
                runtime_task_id=identity,
                status="queued",
                error=None,
                dispatched_at=record.dispatched_at or datetime.now(UTC).isoformat(),
            )
        if record.service == "fal":
            from .providers.fal import FalError
            try:
                return self.fal.status(record)
            except FalError as error:
                raise ExecutionError(str(error)) from error
        if record.service in self.processing:
            return self.processing[record.service].status(video_task_id)
        if record.service == "depth":
            return self.depth.status(video_task_id)
        if record.status in {"succeeded", "failed", "cancelled"}:
            if record.service in MODERN_H3_SERVICES and record.runtime_task_id and (record.provider_state or {}).get("worker_settled") is False:
                try:
                    runtime_url, runtime_headers, _, _ = self.runtime(self._record_route(record))
                    runtime_url = record.runtime_endpoint or runtime_url
                    poll = self.client.get(f"{runtime_url}/v1/videos/{record.runtime_task_id}", timeout=10, headers=runtime_headers)
                    if poll.status_code == 200:
                        body = poll.json()
                        pstate = {
                            **(record.provider_state or {}),
                            "worker_settled": bool(body.get("worker_settled", False)),
                        }
                        for key in ("started_at", "finished_at", "gpu_epoch", "reclaim_proof"):
                            if key in body:
                                pstate[key] = body[key]
                        record = self.tasks.update(record, provider_state=pstate)
                        if pstate.get("worker_settled") is True:
                            self.release_local_slots(record.video_task_id)
                            record = self.maybe_release_scheduler_lease(record)
                    elif poll.status_code == 404:
                        pstate = {**(record.provider_state or {}), "worker_settled": True}
                        record = self.tasks.update(record, provider_state=pstate)
                        self.release_local_slots(record.video_task_id)
                        record = self.maybe_release_scheduler_lease(record)
                except ExecutionError as exc:
                    if str(exc) == "route_unavailable":
                        pstate = {**(record.provider_state or {}), "worker_settled": True}
                        record = self.tasks.update(record, provider_state=pstate)
                        self.release_local_slots(record.video_task_id, force=True)
                        record = self.maybe_release_scheduler_lease(record)
                except (httpx.HTTPError, ValueError, TypeError):
                    pass
            return record
        try:
            runtime_url, runtime_headers, _, _ = self.runtime(self._record_route(record))
        except ExecutionError as exc:
            if str(exc) == "route_unavailable":
                return self._fail_route_unavailable(record)
            raise
        runtime_url = record.runtime_endpoint or runtime_url
        try:
            response = self.client.get(f"{runtime_url}/v1/videos/{record.runtime_task_id}", timeout=10, headers=runtime_headers)
            if response.status_code == 404:
                return self.tasks.update(record, error={
                    "code": "runtime_task_lost",
                    "message": "H3 runtime task could not be found; execution outcome remains unconfirmed",
                })
            response.raise_for_status()
            runtime_data = response.json()
            runtime_status = runtime_data["status"]
        except (httpx.HTTPError, KeyError, ValueError) as error:
            raise ExecutionError("H3 runtime status request failed") from error
        mapped = {"queued": "queued", "in_progress": "running", "completed": "succeeded",
                  "failed": "failed", "failure": "failed", "cancelled": "cancelled"}.get(runtime_status)
        if mapped is None:
            raise ExecutionError("H3 runtime returned an unknown status")
        error = None
        if mapped == "failed":
            rt_code = (runtime_data.get("error") or {}).get("code") if isinstance(runtime_data.get("error"), dict) else None
            if rt_code in SAFE_H3_RUNTIME_ERROR_CODES:
                error = {"code": rt_code, "message": MESSAGES.get(rt_code, "H3 generation failed")}
            else:
                error = {"code": "runtime_failed", "message": "H3 generation failed"}
        elif mapped == "cancelled":
            if record.error and str(record.error.get("code", "")).startswith(("stage_timeout_", "chain_active_timeout")):
                error = record.error
            else:
                error = {"code": "cancelled", "message": "H3 generation was cancelled"}
        identity = runtime_data.get("execution_instance_id")
        if identity is not None:
            try:
                identity = str(uuid.UUID(identity))
            except (ValueError, TypeError, AttributeError):
                raise ExecutionError("Runtime returned invalid instance identity")
        stage = runtime_data.get("stage")
        if stage not in {"queued", "downloading", "warming", "generating", "saving", "completed", "interrupted", "download_failed", "engine_failed"}:
            stage = None
        metrics = runtime_data.get("runtime_metrics") or ({"runtime_total_seconds": runtime_data["result"]["generate_seconds"]} if isinstance(runtime_data.get("result"), dict) and isinstance(runtime_data["result"].get("generate_seconds"), (int, float)) else {})
        if record.service in MODERN_H3_SERVICES and isinstance(runtime_data.get("result"), dict):
            metrics = {**metrics, "result_sha256": runtime_data["result"].get("content_sha256")}
        provider_state = dict(record.provider_state or {})
        for key in ("started_at", "finished_at", "worker_settled", "gpu_epoch", "reclaim_proof"):
            if key in runtime_data:
                provider_state[key] = runtime_data[key]
        if mapped in {"succeeded", "failed", "cancelled"} and "worker_settled" not in runtime_data:
            provider_state.setdefault("worker_settled", True)
        pending_timeout = provider_state.get("_pending_timeout_error")
        if pending_timeout is not None:
            if provider_state.get("worker_settled") is True:
                provider_state.pop("_pending_timeout_error", None)
                mapped = "failed"
                error = pending_timeout
            else:
                mapped = "running"
                error = None
        updated = self.tasks.update(
            record,
            status=mapped,
            error=error,
            execution_instance_id=identity,
            runtime_stage=stage,
            runtime_metrics=metrics or None,
            provider_state=provider_state or None,
        )
        if self.stage_slot.is_task_settled(updated):
            self.release_local_slots(updated.video_task_id)
            updated = self.maybe_release_scheduler_lease(updated)
        if (
            updated.service in MODERN_H3_SERVICES
            and updated.status == "running"
            and not updated.request.get("postprocess")
            and (updated.provider_state or {}).get("_pending_timeout_error") is None
        ):
            from .delivery import P1_STAGE_TIMEOUT_SECONDS, _to_epoch
            import time as _time
            started_epoch = _to_epoch((updated.provider_state or {}).get("started_at"))
            if started_epoch is not None and (_time.time() - started_epoch) > P1_STAGE_TIMEOUT_SECONDS:
                return self.cancel_generation(
                    updated,
                    timeout_error={
                        "code": "stage_timeout_generation",
                        "message": MESSAGES["stage_timeout_generation"],
                        "retryable": False,
                    },
                )
        return updated

    @task_serialized
    def result(self, video_task_id: str) -> TaskRecord:
        return self.collector.reconcile_cached(self._result(video_task_id))

    def _result(self, video_task_id: str) -> TaskRecord:
        record = self.tasks.get(video_task_id)
        if record.service == "comfyui":
            return self.comfyui.result(record)
        if record.service == "google-flow":
            return self.google_flow.result(record)
        if record.service == "higgsfield":
            return self.higgsfield.result(record)
        if record.service == "grok":
            return self.grok.result(record)
        if record.service == "google":
            return self.google.result(record)
        if record.service == "fal":
            from .providers.fal import FalError
            try:
                return self.fal.result(record)
            except FalError as error:
                raise ExecutionError(str(error)) from error
        record = self.status(video_task_id)
        if record.service in self.processing:
            return self.processing[record.service].result(video_task_id)
        if record.service == "depth":
            return self.depth.result(video_task_id)
        if record.status != "succeeded":
            raise ExecutionError("video task has not succeeded")
        if record.artifact_id:
            return record
        runtime_url, runtime_headers, _, _ = self.runtime(self._record_route(record))
        runtime_url = record.runtime_endpoint or runtime_url
        try:
            response = self.client.get(f"{runtime_url}/v1/videos/{record.runtime_task_id}/content", headers=runtime_headers)
            response.raise_for_status()
            payload = response.content
        except httpx.HTTPError as error:
            raise ExecutionError("H3 result download failed") from error
        expected = record.request.get("resolved_output") if record.service in MODERN_H3_SERVICES else None
        digest = hashlib.sha256(payload).hexdigest()
        if expected and digest != (record.runtime_metrics or {}).get("result_sha256"):
            raise ExecutionError("Singularity result SHA-256 mismatch or missing runtime digest")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.mp4"
            path.write_bytes(payload)
            probe = _check_media(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                                    "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_read_frames,duration,sample_rate,channels",
                                    "-of", "json", str(path)], text=True, timeout=120)
            if expected:
                _check_media(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0",
                              "-map", "0:a:0", "-f", "null", "-"], timeout=180)
        data = json.loads(probe.stdout)
        video = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
        audio = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
        if not video or video.get("codec_name") != "h264" or video.get("r_frame_rate") != "24/1":
            raise ExecutionError("H3 result failed the H.264/24 FPS media contract")
        duration_ms = round(float(data["format"]["duration"]) * 1000)
        expected_ms = int(record.request["duration_seconds"]) * 1000
        # H3 rounds generation to its internal temporal frame bucket, which can
        # leave less than one second of edit handle beyond the requested length.
        if expected:
            if (video.get("width"), video.get("height"), int(video.get("nb_read_frames", 0))) != (expected["width"], expected["height"], expected["frames"]):
                raise ExecutionError("Singularity output geometry or decoded frame count differs from resolved request")
            if video.get("avg_frame_rate") != "24/1":
                raise ExecutionError("Singularity output must have constant 24 FPS")
            if not audio or audio.get("codec_name") != "aac" or int(audio.get("channels", 0)) != 2:
                raise ExecutionError("Singularity result requires stereo AAC audio")
            if abs(float(video.get("duration", 0)) - expected["video_duration_seconds"]) > 1 / 24:
                raise ExecutionError("Singularity video stream duration mismatch")
            if abs(float(audio.get("duration", 0)) - expected["video_duration_seconds"]) > 0.1:
                raise ExecutionError("Singularity audio stream duration mismatch")
        elif abs(duration_ms - expected_ms) > H3_DURATION_TOLERANCE_MS:
            raise ExecutionError("H3 result duration is outside the approved tolerance")
        artifact = self.artifacts.create_from_chunks(project_id=record.project_id, operation="video.result",
                                                     filename=f"{record.video_task_id}.mp4", media_type="video/mp4",
                                                     chunks=(payload,))
        media = {"duration_ms": duration_ms, "width": video["width"], "height": video["height"],
                 "frame_rate": 24, "video_codec": "h264", "audio_codec": audio.get("codec_name") if audio else None,
                 "audio_sample_rate": int(audio["sample_rate"]) if audio and audio.get("sample_rate") else None,
                 "audio_channels": audio.get("channels") if audio else None}
        if expected:
            media.update(frames=int(video["nb_read_frames"]), video_duration_seconds=float(video["duration"]),
                         audio_duration_seconds=float(audio["duration"]), sha256=digest, resolved_output=expected,
                         complete_decode_verified=True)
        return self.tasks.update(record, artifact_id=artifact.artifact_id, media=media)
