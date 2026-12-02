"""World 3D reconstruction adapter & set-package v1.2 validator (sole owner: verdantflare-app-video)."""

from __future__ import annotations

import hashlib
import json
import os
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

SUPPORTED_SCHEMA_VERSIONS = frozenset({"1.0", "1.1", "1.2"})
ALLOWED_V12_EXTENSIONS = frozenset({".json", ".glb", ".gltf", ".png", ".jpg", ".spz"})
ALLOWED_SPLAT_MIMES = frozenset({"application/octet-stream", "model/spz"})
V12_MAX_FILES = 32
V12_MAX_SPZ_BYTES = 128 * 1024 * 1024
V12_MAX_TOTAL_BYTES = 160 * 1024 * 1024
RECONSTRUCT_MAX_PLY_CACHE_BYTES = 2 * 1024 * 1024 * 1024
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class WorldReconstructError(Exception):
    def __init__(self, code: str, message: str, status: int = 400) -> None:
        self.code = code
        self.status = status
        super().__init__(message)


class ReconstructEngine(ABC):
    route: str = ""

    @abstractmethod
    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError


class RouteAWorldMirror2Engine(ReconstructEngine):
    """Phase 1 active reconstruction engine (WorldMirror 2.0 -> .spz)."""

    route = "route_a_worldmirror2"

    def __init__(self, runtime_url: str, client: Any = None) -> None:
        self.runtime_url = runtime_url.rstrip("/")
        self.client = client

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.client is None:
            raise WorldReconstructError("UPSTREAM_UNAVAILABLE", "world-reconstruct HTTP client is not configured", 503)
        resp = self.client.post(f"{self.runtime_url}/v1/reconstruct", json=payload)
        if resp.status_code >= 400:
            raise WorldReconstructError("RECONSTRUCT_RUNTIME_ERROR", f"runtime returned HTTP {resp.status_code}", 502)
        return resp.json()


class RouteBProjectionStub(ReconstructEngine):
    """Phase 1 interface-only stub for multi-view projection auto-texturing (WF06)."""

    route = "route_b_projection_stub"

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise WorldReconstructError(
            "ENGINE_ROUTE_NOT_ENABLED_IN_PHASE1",
            "Route B multi-view projection engine is reserved as an interface slot in Phase 1",
            501,
        )


def check_intermediate_ply_cache_limit(size_bytes: int, max_bytes: int = RECONSTRUCT_MAX_PLY_CACHE_BYTES) -> None:
    if size_bytes < 0 or size_bytes > max_bytes:
        raise WorldReconstructError(
            "RECONSTRUCT_CACHE_LIMIT_EXCEEDED",
            f"intermediate .ply cache size {size_bytes} exceeds limit {max_bytes}",
            413,
        )


def validate_set_package_v12(
    manifest: dict[str, Any],
    *,
    max_files: int = V12_MAX_FILES,
    max_spz_bytes: int = V12_MAX_SPZ_BYTES,
    max_total_bytes: int = V12_MAX_TOTAL_BYTES,
) -> dict[str, Any]:
    """Validate set-package v1.0 / v1.1 / v1.2 manifest against WF01, WF02, WF09 contracts."""
    version = manifest.get("schema_version")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise WorldReconstructError(
            "UNSUPPORTED_SCHEMA_VERSION",
            f"unsupported schema_version: {version!r}",
            400,
        )
    # WF09: Phase 1 forbids placeholder chunks[] / lod fields in v1.2
    for forbidden in ("chunks", "lod"):
        if forbidden in manifest:
            raise WorldReconstructError(
                "INVALID_SET_PACKAGE",
                f"field {forbidden!r} is not allowed in set-package {version}",
                400,
            )

    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise WorldReconstructError("INVALID_SET_PACKAGE", "files[] must be a non-empty list", 400)
    if len(files) > max_files:
        raise WorldReconstructError(
            "PACKAGE_SIZE_EXCEEDED",
            f"package file count {len(files)} exceeds limit {max_files}",
            413,
        )

    total_bytes = 0
    splat_count = 0
    seen_paths: set[str] = set()
    for item in files:
        if not isinstance(item, dict):
            raise WorldReconstructError("INVALID_SET_PACKAGE", "each files[] entry must be an object", 400)
        if "size_bytes" in item:
            raise WorldReconstructError("INVALID_SET_PACKAGE", "use 'size' instead of 'size_bytes'", 400)
        rel_path = item.get("path", "")
        mime = item.get("mime", "")
        size = item.get("size")
        sha = item.get("sha256", "")
        role = item.get("role")

        if not isinstance(rel_path, str) or not rel_path or rel_path in seen_paths or ".." in Path(rel_path).parts:
            raise WorldReconstructError("INVALID_SET_PACKAGE", f"invalid or duplicate file path: {rel_path!r}", 400)
        seen_paths.add(rel_path)

        suffix = Path(rel_path).suffix.lower()
        if suffix not in ALLOWED_V12_EXTENSIONS:
            raise WorldReconstructError("INVALID_SET_PACKAGE", f"extension {suffix!r} is not allowed in delivery package", 400)
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise WorldReconstructError("INVALID_SET_PACKAGE", f"invalid file size for {rel_path}", 400)
        if not isinstance(sha, str) or not SHA256_RE.fullmatch(sha):
            raise WorldReconstructError("INVALID_SET_PACKAGE", f"invalid sha256 for {rel_path}", 400)

        if role == "splat":
            if version != "1.2":
                raise WorldReconstructError("INVALID_SET_PACKAGE", "role='splat' requires schema_version '1.2'", 400)
            if suffix != ".spz":
                raise WorldReconstructError("INVALID_SET_PACKAGE", "delivery splat must be .spz only", 400)
            if mime not in ALLOWED_SPLAT_MIMES:
                raise WorldReconstructError("INVALID_SET_PACKAGE", f"invalid splat mime: {mime!r}", 400)
            if size > max_spz_bytes:
                raise WorldReconstructError(
                    "PACKAGE_SIZE_EXCEEDED",
                    f"splat file {rel_path} size {size} exceeds single-file limit {max_spz_bytes}",
                    413,
                )
            transform = item.get("transform")
            if transform is not None:
                if not isinstance(transform, list) or len(transform) != 4 or any(not isinstance(r, list) or len(r) != 4 for r in transform):
                    raise WorldReconstructError("INVALID_SET_PACKAGE", "splat transform must be a 4x4 row-major matrix", 400)
            splat_count += 1

        total_bytes += size
        if total_bytes > max_total_bytes:
            raise WorldReconstructError(
                "PACKAGE_SIZE_EXCEEDED",
                f"total package size {total_bytes} exceeds limit {max_total_bytes}",
                413,
            )

    return {
        "schema_version": version,
        "file_count": len(files),
        "total_bytes": total_bytes,
        "splat_count": splat_count,
    }


class WorldReconstructExecutor:
    """Isomorphic local GPU task controller owned solely by verdantflare-app-video."""

    service = "world_reconstruct"

    def __init__(self, executor: Any, *, engine: ReconstructEngine | None = None) -> None:
        self.executor = executor
        self.tasks = executor.tasks
        self.artifacts = executor.artifacts
        self.url = os.environ.get("VIDEO_WORLD_RECONSTRUCT_URL", "http://video-world-reconstruct:8000").rstrip("/")
        self.runtime_version = os.environ.get("VIDEO_WORLD_RECONSTRUCT_VERSION", "worldmirror-2.0-v0.1.0")
        self.engine: ReconstructEngine = engine or RouteAWorldMirror2Engine(self.url, getattr(executor, "client", None))

    def _compute_digest(self, request: dict[str, Any]) -> str:
        encoded = json.dumps(request, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return "sha256:" + hashlib.sha256(encoded).hexdigest()

    def submit(
        self,
        *,
        project_id: str,
        idempotency_key: str,
        priors_bundle_sha256: str,
        lookdev_bundle_sha256: str,
        route: str = "route_a_worldmirror2",
        engine_version: str | None = None,
    ) -> Any:
        if not project_id or not idempotency_key.strip() or len(idempotency_key) > 128:
            raise WorldReconstructError("INVALID_ARGUMENT", "project_id and idempotency_key are required", 400)
        ver = engine_version or self.runtime_version
        request = {
            "project_id": project_id,
            "service": self.service,
            "route": route,
            "engine_version": ver,
            "priors_bundle_sha256": priors_bundle_sha256,
            "lookdev_bundle_sha256": lookdev_bundle_sha256,
        }
        digest = self._compute_digest(request)
        existing = self.tasks.find_idempotency(project_id, idempotency_key)
        if existing is not None:
            if existing.input_digest != digest:
                raise WorldReconstructError("IDEMPOTENCY_CONFLICT", "idempotency key exists with different input", 409)
            return existing

        record = self.tasks.create(
            project_id=project_id,
            idempotency_key=idempotency_key,
            input_digest=digest,
            request=request,
            runtime_task_id="",
            status="queued",
        )
        record = self.tasks.update(
            record,
            service=self.service,
            runtime_version=ver,
            runtime_task_id=record.video_task_id,
            provider_state={"owner": "verdantflare-app-video", "worker_settled": False, "published_revisions": 0},
        )
        if getattr(self.executor, "scheduler", None) and self.executor.scheduler.enabled:
            sched_ok, record, _grant_headers = self.executor.acquire_scheduler_grant(
                record,
                self.service,
                runtime_url=self.url,
                bind_immediately=True,
            )
            if not sched_ok:
                return record
        return self.tasks.update(record, status="running")

    def get_scoped(self, video_task_id: str, *, project_id: str) -> Any:
        """Read task strictly scoped to owning project_id; cross-project access returns 403."""
        record = self.tasks.get(video_task_id) if hasattr(self.tasks, "get") else self.tasks._records.get(video_task_id)
        if record is None:
            raise WorldReconstructError("TASK_NOT_FOUND", f"task not found: {video_task_id}", 404)
        if record.project_id != project_id:
            raise WorldReconstructError("PERMISSION_DENIED", "cross-project read denied", 403)
        return record

    def cancel(self, record: Any, *, confirm_worker_settled: Any) -> Any:
        """Cancel running task: MUST confirm worker_settled before releasing GPU lease."""
        settled = bool(confirm_worker_settled(record.video_task_id))
        if not settled:
            pstate = dict(record.provider_state or {})
            pstate["worker_settled"] = False
            pstate["cancel_pending"] = True
            return self.tasks.update(record, status="cancelling", provider_state=pstate)
        pstate = dict(record.provider_state or {})
        pstate["worker_settled"] = True
        pstate["cancel_pending"] = False
        updated = self.tasks.update(record, status="cancelled", provider_state=pstate)
        self.executor.maybe_release_scheduler_lease(updated)
        return updated

    def finalize_and_publish(
        self,
        record: Any,
        *,
        manifest: dict[str, Any],
        upload_fn: Any,
        commit_revision_fn: Any,
        intermediate_ply_bytes: int = 0,
    ) -> Any:
        """Validate quotas & bytes, upload all artifacts, and atomically commit revision."""
        if intermediate_ply_bytes:
            check_intermediate_ply_cache_limit(intermediate_ply_bytes)
        summary = validate_set_package_v12(manifest)
        uploaded_refs: list[dict[str, Any]] = []
        try:
            for item in manifest["files"]:
                ref = upload_fn(record.project_id, item["path"], item["size"], item["sha256"])
                uploaded_refs.append({"path": item["path"], "content_ref": ref, "size": item["size"], "sha256": item["sha256"]})
            revision_id = commit_revision_fn(record.project_id, manifest, uploaded_refs)
        except Exception as exc:
            pstate = dict(record.provider_state or {})
            pstate["published_revisions"] = 0
            pstate["last_upload_error"] = str(exc)
            return self.tasks.update(record, status="retryable_upload", provider_state=pstate)

        pstate = dict(record.provider_state or {})
        pstate["worker_settled"] = True
        pstate["published_revisions"] = 1
        pstate["revision_id"] = revision_id
        pstate["package_summary"] = summary
        updated = self.tasks.update(record, status="completed", provider_state=pstate)
        self.executor.maybe_release_scheduler_lease(updated)
        return updated
