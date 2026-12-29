from __future__ import annotations

import asyncio
import contextlib
import hmac
from functools import wraps

import httpx
import json
import logging
import os
from typing import Annotated, Literal

from pydantic import Field, StrictInt
from mcp import types
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route

from .artifacts import ArtifactError, ArtifactNotFound, ArtifactStore, require_project_id
from . import __version__, titles
from .content_rating import ContentRatingError, ContentRatingStore, include_nsfw_from_headers
from .executor import ExecutionError, VideoExecutor
from .channel_errors import MESSAGES, tool_errors
from .generation_route import H3_ROUTES, explicit_route_for_model
from . import h3_history, operator_forward, motion_fixed, sr_fixed, processing_fixed
from .dashboard import (Dashboard, _etag_matches, _record_organization_id, _require_history_identity,
                        public_admission_reconciliation, public_gpu_queue, public_task)
from .registry import EtcdRegistry
from .collection import public_collection
from .tasks import TaskConflict, TaskNotFound, TaskRecord, TaskStore
from .media_arguments import private_media_field, valid_arguments
from .delivery import CALLER, normalize as normalize_postprocess, normalize_regenerate_postprocess, authorize
from .regenerate import ROUTE_QUALITY_PROFILE, is_valid_h3_frame_bucket, resolve_2k_target_geometry, route_quality_profile

logging.getLogger("httpx").setLevel(logging.WARNING)

artifacts = ArtifactStore.from_environment()
tasks = TaskStore.from_environment()
ratings = ContentRatingStore(tasks.db_path, domain="video")
executor = VideoExecutor(artifacts, tasks)
dashboard = Dashboard(executor)


def _task_summary(data):
    """Task polling is not a second result or file transfer endpoint."""
    fields = ("task_id", "video_task_id", "project_id", "order_id", "status", "service", "route",
              "runtime_route", "stage", "created_at", "updated_at", "needs_attention", "progress",
              "request_id", "idempotency_key", "title", "operator_app_id", "canonical_tool",
              "image_guidance", "input_digest", "cancellation", "acceptance", "generation", "collection",
              "validation", "integrity", "output_id", "output_count", "stored_count", "readable_count",
              "validated_count", "recovery_count", "mismatch_count", "total", "offset", "limit")
    out = {k: data[k] for k in fields if isinstance(data.get(k), (str, int, float, bool))}
    for key in ("order", "delivery", "collection"):
        value = data.get(key)
        if isinstance(value, dict):
            out[key] = _task_summary(value)
        elif key == "delivery" and isinstance(value, str):
            out[key] = value
    for key in ("tasks", "orders", "outputs"):
        if isinstance(data.get(key), list):
            out[key] = [_task_summary(item) for item in data[key] if isinstance(item, dict)]
    error = data.get("error")
    if isinstance(error, dict) and isinstance(error.get("code"), str):
        out["error"] = {"code": error["code"], "retryable": error.get("retryable") is True}
        if error["code"] == "unsupported_parameter" and error.get("field") in budget.LIMITS:
            out["error"].update(field=error["field"], message=UPGRADE)
    return out


_PROCESSING = {"video.depth": "depth", "video.interpolate": "postprocess_rife",
               "video.regenerate_2k": "regenerate_2k"}


class _FrameProjectError(ValueError):
    """Public failure before any frame lookup."""


def _frame_authorizer():
    checked = False

    def check(client, project_id):
        nonlocal checked
        try:
            actor = authorize(client, project_id)
        except (PermissionError, ExecutionError) as exc:
            # Once lookup starts, even revocation must hide the state of the frame.
            if checked:
                raise ValueError("frame_unavailable") from exc
            code = "project_access_denied" if isinstance(exc, PermissionError) else "project_unavailable"
            raise _FrameProjectError(code) from exc
        checked = True
        return actor

    return check


class VideoServer(MCPServer):
    async def list_tools(self):
        # The private Tela bridge invokes its tools by name with separate credentials.
        return [tool for tool in await super().list_tools() if not tool.name.startswith("video.tela.") and tool.name != "video.refvsr.workspace"]

    async def budget_schema(self, name):
        # Quote the render specification without exposing a callable bridge tool.
        tools = await super().list_tools() if name == "video.tela.render" else await self.list_tools()
        return next((tool.input_schema for tool in tools if tool.name == name), None)

    async def _processing(self, name, base, arguments, context):
        from .film_archive import h3_result
        from .imports import UUID7
        if not isinstance(arguments, dict):
            raise ValueError("invalid_arguments")
        action = name[len(base):]
        if action in ("", ".generate"):
            fixed = arguments.get("source_artifact_id")
            if not isinstance(fixed, str) or not fixed.startswith("vfa1_") or not UUID7.fullmatch(fixed[5:]):
                raise ValueError("fixed_video_required")
            if arguments.get("output_format", "mp4") != "mp4":
                raise ValueError("unsupported_output_format")
            if not operator_forward.operator_url(operator_forward.ENGINE_CLUSTER):
                raise ValueError("processing_unavailable")
            if base in ("video.depth", "video.interpolate"):
                service = base.split(".")[1]
                params = processing_fixed.parameters(service, arguments)
                project = arguments.get("project_id")
                key = arguments.get("idempotency_key", "")
                if (not isinstance(project, str) or not project or not isinstance(key, str)
                        or (action or service == "interpolate") and not key.strip()):
                    raise ValueError("invalid_arguments")
                data = await asyncio.to_thread(_operator_alias, base, service, project, key,
                                               dict(params, source_artifact_id=fixed))
                if not data:
                    raise ValueError("processing_unavailable")
                return _result(_task_summary(data))
        elif action == ".result":
            task = arguments.get("video_task_id")
            if set(arguments) != {"video_task_id"} or not isinstance(task, str) or not h3_history._ID.fullmatch(task):
                raise ValueError("invalid_task")
            return _result(await asyncio.to_thread(h3_result, executor, task, _is_task_nsfw,
                                                   expected=_PROCESSING[base]))
        elif action != ".status":
            raise ValueError("unregistered_preview")
        reply = await super().call_tool(name, arguments, context)
        if reply.is_error:
            raise ValueError("processing_unavailable")
        return _result(_task_summary(reply.structured_content or {}))

    async def _fixed_operator(self, name, base, arguments, context):
        import sqlite3
        import subprocess
        from . import lipsync_fixed
        from .film_archive import h3_result

        invoke, pattern, preview, error = {
            "video.motion_transfer": (motion_fixed.invoke, motion_fixed.ID, "comparison", "motion_unavailable"),
            "video.character_swap": (motion_fixed.invoke_swap, motion_fixed.SWAP_ID, "preview", "swap_unavailable"),
            "video.lipsync": (lipsync_fixed.invoke, h3_history.LIP_ID, None, "lipsync_unavailable"),
        }[base]
        try:
            if not isinstance(arguments, dict):
                raise ValueError("invalid_request")
            preflight = name == "video.preflight"
            if preflight or name == base or (base != "video.motion_transfer" and name == base + ".generate"):
                data = await asyncio.to_thread(invoke, executor, authorize, _active_ratings(), arguments, preflight)
                return _result(data if preflight else _task_summary(data))
            task = arguments.get("video_task_id")
            if set(arguments) != {"video_task_id"} or not isinstance(task, str) or not pattern.fullmatch(task):
                raise ValueError("invalid_task")
            if (preview and name == base + ".preview") or (base != "video.motion_transfer" and name == base + ".result"):
                data = await asyncio.to_thread(h3_result, executor, task, _is_task_nsfw, expected=base.split(".")[1])
                if name.endswith(".preview"):
                    key = preview + "_artifact_id"
                    return _result({"task_id": task, "project_id": data["project_id"], "status": "succeeded",
                                    key: data[key], "media": data[preview + "_media"]})
                return _result(data)
            if base != "video.motion_transfer" and name == base + ".status":
                result = await super().call_tool(name, arguments, context)
                if not result.is_error:
                    return _result(_task_summary(result.structured_content or {}))
            raise ValueError("invalid_request")
        except (ValueError, KeyError, RuntimeError, OSError, httpx.HTTPError, ArtifactError,
                sqlite3.Error, subprocess.SubprocessError):
            reply = _result({"error": {"code": error}})
            reply.is_error = True
            return reply

    async def call_tool(self, name, arguments, context=None):
        bridge = name.startswith("video.tela.") and (CALLER.get() or {}).get("tela_bridge")
        if name == "video.refvsr.workspace" and (CALLER.get() or {}).get("refvsr_bridge"):
            bridge = True
        if not bridge and arguments is not None and not valid_arguments(name, arguments):
            reply = _result(budget.invalid("parameters") if name == "video.budget"
                            else {"error": {"code": "invalid_media_arguments"}})
            reply.is_error = True
            return reply
        if isinstance(arguments, dict):
            field = next((key for key in budget.LIMITS if key in arguments), None)
            if not field and name in {"video.create", "video.generate", "video.preflight"}:
                field = workflow_control(arguments.get("workflow_params"))
            if field:
                reply = _result({"error": {"code": "unsupported_parameter", "field": field,
                                          "message": UPGRADE}})
                reply.is_error = True
                return reply
            if name.startswith("video.h3.latent.upscale."):
                allowed = ({"source_video_task_id", "project_id", "idempotency_key", "profile_id",
                            "target_width", "target_height", "seed"} if name.endswith(".generate") else {"video_task_id"})
                if set(arguments) - allowed:
                    reply = _result({"error": {"code": "unsupported_parameter"}})
                    reply.is_error = True
                    return reply
            if name in {"video.prepare_first_frame", "video.inspect_result"}:
                fields = self._tool_manager.get_tool(name).parameters["properties"]
                if set(arguments) - set(fields):
                    reply = _result({"error": {"code": "unsupported_parameter"}})
                    reply.is_error = True
                    return reply
            if name == "video.result" and set(arguments) - {"video_task_id", "task_id", "execution_proof_only"}:
                reply = _result({"error": {"code": "unsupported_parameter"}})
                reply.is_error = True
                return reply
            if name in {"video.create", "video.generate", "video.preflight"} and muse.selected(
                    arguments.get("route"), arguments.get("model")):
                host = getattr(self, "muse_host", None)
                if host is not None and name in {"video.create", "video.generate"}:
                    import sqlite3
                    try:
                        data = await asyncio.to_thread(
                            host.create, "video", dict(arguments), tasks,
                            lambda project: authorize(executor.client, project, require_write=True))
                        return _result(data)
                    except (ValueError, RuntimeError, OSError, sqlite3.Error, httpx.HTTPError):
                        reply = _result({"error": {"code": "muse_submission_unconfirmed", "retryable": False}})
                else:
                    reply = _result(muse.unavailable())
                reply.is_error = True
                return reply
        base = ".".join(name.split(".")[:2])
        if base in _PROCESSING:
            try:
                return await self._processing(name, base, arguments, context)
            except (ValueError, RuntimeError, KeyError, OSError, httpx.HTTPError) as exc:
                public = {"fixed_video_required", "unsupported_output_format", "unregistered_preview",
                          "invalid_target_frame_rate", "invalid_source_media", "unsupported_depth_parameters",
                          "unsupported_parameter"}
                code = str(exc) if str(exc) in public else "processing_unavailable"
                if isinstance(exc, PermissionError):
                    code = "project_access_denied"
                reply = _result({"error": {"code": code}})
                reply.is_error = True
                return reply
        selected = base
        if name == "video.preflight" and isinstance(arguments, dict):
            selectors = tuple(arguments.get(k) for k in ("route", "mode", "operation"))
            if "interpolate" in selectors or "depth" in selectors or arguments.get("model") == "video-depth-anything":
                route = "depth" if "depth" in selectors or arguments.get("model") == "video-depth-anything" else "interpolate"
                try:
                    params = processing_fixed.parameters(route, arguments, preflight=True)
                    project, fixed = arguments["project_id"], arguments["source_artifact_id"]
                    if not isinstance(project, str) or not isinstance(fixed, str):
                        raise ValueError("invalid_source_media")
                    _, media = await asyncio.to_thread(_bind_processing, project, fixed, route, params)
                    return _result(dict(status="validated", route=route, project_id=project, source_artifact_id=fixed,
                                        source_media=media, parameters=params, gpu_verified=False))
                except (KeyError, ValueError, RuntimeError, OSError, httpx.HTTPError) as exc:
                    public = {"conflicting_processing_route", "invalid_source_media", "invalid_target_frame_rate",
                              "unsupported_depth_parameters", "unsupported_parameter"}
                    code = str(exc) if str(exc) in public else "processing_unavailable"
                    reply = _result({"error": {"code": "project_access_denied" if isinstance(exc, PermissionError) else code}})
                    reply.is_error = True
                    return reply
            if "sr" in selectors:
                try:
                    return _result(await asyncio.to_thread(sr_fixed.preflight, executor, arguments))
                except (ValueError, KeyError, RuntimeError, OSError, httpx.HTTPError) as exc:
                    code = "project_access_denied" if isinstance(exc, PermissionError) else "processing_unavailable"
                    reply = _result({"error": {"code": code}})
                    reply.is_error = True
                    return reply
            if any(k in arguments for k in ("target_width", "target_height", "quality_mode", "backend",
                                             "target_fps_num", "target_fps_den", "output_format")):
                reply = _result({"error": {"code": "unsupported_parameter"}})
                reply.is_error = True
                return reply
            if "motion_transfer" in selectors:
                selected = "video.motion_transfer"
            elif "character_swap" in selectors or arguments.get("character_image_artifact_id") is not None:
                selected = "video.character_swap"
            elif ("lipsync" in selectors or arguments.get("model") == "latentsync-1.6"
                  or arguments.get("audio_artifact_id") is not None):
                selected = "video.lipsync"
        if selected in ("video.motion_transfer", "video.character_swap", "video.lipsync"):
            return await self._fixed_operator(name, selected, arguments, context)
        if (name == "video.preflight" and isinstance(arguments, dict)
                and (arguments.get("source_artifact_id") is not None or arguments.get("route") == "regenerate_2k")
                and not any(arguments.get(k) in ("motion_transfer", "character_swap", "lipsync")
                            for k in ("route", "mode", "operation"))
                and arguments.get("model") != "latentsync-1.6"
                and arguments.get("audio_artifact_id") is None and arguments.get("character_image_artifact_id") is None):
            try:
                fixed = arguments.get("source_artifact_id")
                if arguments.get("references"):
                    raise ValueError("invalid_reference")
                native = await asyncio.to_thread(_processing_source, arguments.get("project_id"), fixed)
                reply = await super().call_tool(name, dict(arguments, source_artifact_id=native), context)
                data = reply.structured_content or {}
                if reply.is_error or data.get("source_artifact_id") != native:
                    raise ValueError("processing_unavailable")
                fields = ("status", "gpu_verified", "source_media", "resolved_output", "delivery_output",
                          "postprocess", "prompt", "profile", "grid_mode", "seed")
                return _result(dict({k: data[k] for k in fields if k in data}, source_artifact_id=fixed))
            except (ValueError, KeyError, RuntimeError, OSError, httpx.HTTPError, ArtifactError):
                reply = _result({"error": {"code": "processing_unavailable"}})
                reply.is_error = True
                return reply
        from . import cloud_inputs, reference_inputs
        from .frame_inputs import TOOLS, bind_pair, frame_pair, h3_start
        if name in {"video.status", "video.list", "video.cancel"}:
            reply = await super().call_tool(name, arguments, context)
            if reply.is_error:
                return reply
            raw = reply.structured_content or {}
            summary = _task_summary(raw)
            if name == "video.status" and raw.get("reference_mapping"):
                summary["reference_mapping"] = raw["reference_mapping"]
            return _result(summary)
        if name not in TOOLS or not isinstance(arguments, dict):
            return await super().call_tool(name, arguments, context)
        model = arguments.get("model")
        if (arguments.get("route") in (None, "local", "comfyui") and isinstance(model, str)
                and model.strip().startswith("comfyui:")):
            # Published workflows resolve fixed media directly against their exposed slots.
            return await super().call_tool(name, arguments, context)
        route = arguments.get("route") or executor.runtime_route
        if isinstance(route, str) and route in H3_ROUTES:
            field = unsupported_h3_option(arguments)
            if field:
                reply = _result({"error": {"code": "unsupported_parameter", "field": field}})
                reply.is_error = True
                return reply
        try:
            frames = frame_pair(arguments)
            if frames:
                bound = await asyncio.to_thread(bind_pair, executor, _frame_authorizer(), arguments, frames)
        except (ValueError, PermissionError, ArtifactError, httpx.HTTPError, OSError) as exc:
            public = isinstance(exc, _FrameProjectError) or str(exc) in {"invalid_frame_pair", "dual_frame_not_supported"}
            code = str(exc) if public else "frame_unavailable"
            reply = _result({"error": {"code": code}})
            reply.is_error = True
            return reply
        if not frames:
            cloud = cloud_inputs.select(executor, arguments)
            if cloud is None and not reference_inputs.applies(executor, arguments):
                return await super().call_tool(name, arguments, context)
            try:
                bound, expected = await asyncio.to_thread(reference_inputs.bind, executor, authorize,
                                                          cloud or arguments, cloud=cloud is not None)
                reply = await super().call_tool(name, bound, context)
                if reply.is_error:
                    raise ValueError("reference_unavailable")
                if cloud is not None:
                    return _result(cloud_inputs.project_reply(reply.structured_content or {}, expected,
                                                              cloud["route"], name == "video.preflight"))
                return _result(reference_inputs.project_reply(reply.structured_content or {}, expected,
                                                              name == "video.preflight"))
            except (ValueError, KeyError, PermissionError, ArtifactError, httpx.HTTPError, OSError) as exc:
                public = {"invalid_reference", "reference_mapping_mismatch"}
                reply = _result({"error": {"code": str(exc) if str(exc) in public else "reference_unavailable"}})
                reply.is_error = True
                return reply
        reply = await super().call_tool(name, bound, context)
        payload = reply.structured_content or {}
        if reply.is_error:
            return reply
        data = {k: payload[k] for k in ("status", "task_id", "video_task_id", "order_id", "created_at",
                "input_digest", "can_submit", "blocked_reason", "route", "reason_code", "generation_verified",
                "resolved_output") if k in payload}
        if name != "video.preflight":
            data.update({k: payload[k] for k in ("quoted_credits", "quote_source", "unit", "price") if k in payload})
        if h3_start(arguments):
            if payload.get("status") == "failed":
                code = payload.get("error_code")
                if code not in ("APP_STOPPED", "PERMISSION_DENIED", "INVALID_ARGUMENT", "UNAVAILABLE"):
                    code = "generation_failed"
                reply = _result({"error": {"code": code}})
                reply.is_error = True
                return reply
            if name == "video.preflight":
                data.pop("input_digest", None)
                data.update(reference_inputs.admission_fields(payload))
            # Preserve the engine's actual tag and role. Never infer acceptance from input alone.
            local = bound["references"]["images"][0]
            mapping = payload.get("reference_mapping")
            if (not isinstance(mapping, list) or len(mapping) != 1 or not isinstance(mapping[0], dict)
                    or mapping[0].get("artifact_id") != local["artifact_id"]
                    or mapping[0].get("purpose") != local["purpose"]
                    or mapping[0].get("role") != "images" or mapping[0].get("tag") != "<Picture 1>"):
                reply = _result({"error": {"code": "frame_mapping_mismatch"}})
                reply.is_error = True
                return reply
            for key in ("project_id", "request_id", "image_guidance", "prompt", "reference_media",
                        "postprocess", "paid", "requires_channel_account"):
                if key in payload:
                    data[key] = payload[key]
            data["reference_mapping"] = [dict(frames[0], tag="<Picture 1>", role="images")]
            # A queued record can outlive a lost runtime POST response. Keep the
            # original lookup identifiers, never promote it to confirmed acceptance.
            error = payload.get("error")
            if name != "video.preflight" and (error or payload.get("error_code")):
                code = error.get("code") if isinstance(error, dict) else payload.get("error_code")
                if code != "submission_unconfirmed":
                    code = "generation_failed"
                reply = _result({**data, "error": {"code": code}})
                reply.is_error = True
                return reply
            return _result(data)
        return _result(dict(data, reference_mapping={"images": frames}))


mcp = VideoServer("VerdantFlare Video")


def _active_tasks() -> TaskStore:
    state = getattr(globals().get("app"), "state", None)
    return getattr(state, "tasks", None) or executor.tasks


def _active_artifacts() -> ArtifactStore:
    state = getattr(globals().get("app"), "state", None)
    return getattr(state, "artifacts", None) or executor.artifacts


def _active_ratings() -> ContentRatingStore:
    state = getattr(globals().get("app"), "state", None)
    return getattr(state, "ratings", None) or ratings


def _is_task_nsfw(record) -> bool:
    return _active_tasks().is_record_nsfw(record, _active_ratings())


def _project_auth_enabled() -> bool:
    return bool(os.getenv("VIDEO_PROJECT_SERVICE_URL", "").strip()
                or os.getenv("VIDEO_PROJECT_SERVICE_TOKEN", "").strip())


def _check_task_access(record: TaskRecord, *, write: bool = False) -> None:
    # A known task number is not a capability. This also covers native H3,
    # which has no channel adapter to perform the normal permission check.
    if muse.owns_task(record):
        if _project_auth_enabled():
            _require_history_identity()
        actor = authorize(executor.client, record.project_id, require_write=write)
        if not muse.matches_owner(record, actor):
            raise TaskNotFound("submission_not_found")
    elif _project_auth_enabled():
        _require_history_identity()
        actor = authorize(executor.client, record.project_id, require_write=write)
        org = _record_organization_id(record)
        if org and org != actor["organization_id"]:
            raise PermissionError("organization_mismatch")


def _resolve_rating_target(version_id: str, project_id: str | None = None) -> tuple[str, str, str | None]:
    vid = (version_id or "").strip()
    if not vid:
        raise TaskNotFound("NOT_FOUND: empty version_id")
    t_store = _active_tasks()
    a_store = _active_artifacts()
    task_rec = t_store.find_by_artifact_or_task(vid)
    if task_rec is not None:
        if project_id and task_rec.project_id != project_id:
            raise TaskNotFound(f"NOT_FOUND: {vid}")
        primary_vid = (task_rec.delivery or {}).get("final_artifact_id") or task_rec.artifact_id or vid
        resolved_vid = vid if vid != task_rec.video_task_id else primary_vid
        return resolved_vid, task_rec.project_id, task_rec.video_task_id
    try:
        art = a_store.get(vid, project_id)
    except (ArtifactError, ValueError) as e:
        raise TaskNotFound(f"NOT_FOUND: {vid}") from e
    return art.artifact_id, art.project_id, None

IMAGE_GUIDANCE_DESCRIPTION = (
    "Local H3 (h3-fasth3 / h3-singularity) only; experimental frame-0 conditioning. "
    "Exact output canvas required; not pixel preservation. Single-image frame-0 consumption is verified, "
    "but multi-reference cross-style conversion acts as soft conditioning without hard geometry lock "
    "(render a matching photoreal first-frame keyframe before motion generation)."
)
from . import budget, muse
from .execution_fields import UPGRADE, unsupported_h3_option, workflow_control
from .image_guides import DESCRIPTION as IMAGE_GUIDES_DESCRIPTION, SCHEMA as IMAGE_GUIDES_SCHEMA

VIDEO_TOOLS_SCHEMA = [
    budget.SCHEMA,
    {
        "name": "video.create",
        "description": "Create an asynchronous video generation task using minimax-h3-ref2va or configured routes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Text prompt describing the desired video"},
                "model": {"type": "string", "description": "Business model; omitted resolves for the selected route"},
                "aspect_ratio": {"type": "string", "enum": ["adaptive", "21:9", "16:9", "9:16", "1:1", "4:3", "3:4"], "description": "Check video.capabilities for route-specific adapter limits, not model limits"},
                "duration_seconds": {"type": "integer", "minimum": 1, "maximum": 45, "default": 5},
                "route": {"type": "string", "description": "Execution channel; omitted uses the host default from video.capabilities"},
                "quality_profile": {"type": "string", "description": "H3 only; omit for Grok"},
                "image_guidance": {
                    "type": "string",
                    "enum": ["reference", "first_frame"],
                    "description": IMAGE_GUIDANCE_DESCRIPTION,
                },
                "audio_guidance": {"type": "string", "enum": ["reference", "timeline"], "description": "H3 Singularity only; timeline is experimental full-duration PCM audio conditioning, not guaranteed lip sync"},
                "mode": {"type": "string", "enum": ["text_to_video", "image_to_video", "first_last_frame_to_video", "reference_to_video"]},
                "resolution": {"type": "string", "enum": ["480p", "720p", "1080p", "2K"]},
                "references": {"type": "object", "description": "For paired frames use images with fixed vfa1_ artifact_id and first_frame / last_frame purpose."},
                "project_id": {"type": "string", "description": "Project ID"},
                "idempotency_key": {"type": "string", "description": "Unique idempotency key"},
            },
            "required": ["prompt", "project_id", "idempotency_key"],
        },
    },
    {
        "name": "video.status",
        "description": "Read by task ID or recover your own submission by project and original idempotency key.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "Video task ID"},
                "video_task_id": {"type": "string", "description": "Alias for task_id"},
                "project_id": {"type": "string"},
                "idempotency_key": {"type": "string", "minLength": 1, "maxLength": 128},
            },
            "oneOf": [
                {"anyOf": [{"required": ["task_id"]}, {"required": ["video_task_id"]}],
                 "not": {"anyOf": [{"required": ["project_id"]}, {"required": ["idempotency_key"]}]}},
                {"required": ["project_id", "idempotency_key"],
                 "not": {"anyOf": [{"required": ["task_id"]}, {"required": ["video_task_id"]}]}},
            ],
        },
    },
    {
        "name": "video.result",
        "description": "Read the fixed final video receipt or request execution proof without collecting media.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "execution_proof_only": {"type": "boolean", "default": False},
                "task_id": {"type": "string", "description": "Video task ID"},
                "video_task_id": {"type": "string", "description": "Alias for task_id"},
            },
        },
    },
    {
        "name": "video.depth",
        "description": "Queue temporal RGB-to-depth conversion of a registered project video.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_artifact_id": {"type": "string", "description": "Source video artifact ID"},
                "model": {"type": "string", "default": "video-depth-anything"},
                "output_format": {"type": "string", "default": "mp4"},
                "project_id": {"type": "string"},
                "idempotency_key": {"type": "string"},
            },
            "required": ["source_artifact_id"],
        },
    },
    {
        "name": "video.sr",
        "description": "Restore a project video with SeedVR2.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_artifact_id": {"type": "string", "description": "Source video artifact ID"},
                "target_width": {"type": "integer"},
                "target_height": {"type": "integer"},
                "quality_mode": {"type": "string", "default": "standard"},
                "backend": {"type": "string", "default": "seedvr2"},
                "seed": {"type": "integer", "default": 666},
            },
            "required": ["source_artifact_id", "target_width", "target_height"],
        },
    },
    {
        "name": "video.interpolate",
        "description": "Double a project video CFR frame rate with RIFE.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_artifact_id": {"type": "string", "description": "Source video artifact ID"},
                "project_id": {"type": "string", "description": "Owning Studio project ID"},
                "idempotency_key": {"type": "string", "description": "Stable key for submission and recovery"},
                "target_fps_num": {"type": "integer", "default": 48},
                "target_fps_den": {"type": "integer", "default": 1},
                "backend": {"type": "string", "default": "rife"},
            },
            "required": ["source_artifact_id", "project_id", "idempotency_key"],
        },
    },
    {
        "name": "video.character_swap",
        "description": "Replace the specified person in a source video with one character image.",
        "inputSchema": {
            "type": "object", "additionalProperties": False,
            "required": ["project_id", "idempotency_key", "source_artifact_id", "character_image_artifact_id", "prompt"],
            "properties": {
                "project_id": {"type": "string"}, "idempotency_key": {"type": "string"},
                "source_artifact_id": {"type": "string"}, "character_image_artifact_id": {"type": "string"},
                "prompt": {"type": "string", "minLength": 1, "maxLength": 16384},
                "seed": {"type": "integer", "minimum": 0, "maximum": 4294967295, "default": 7},
                "seed_mode": {"enum": ["fixed"]}, "character_lora_version": {"enum": ["v1.5", "v1"]},
                "turbo_variant": {"enum": ["fl2v_turbo_8step", "pika_h3_flex_turbo_8step_hd_ref2va"]},
                "resolution_preset": {"enum": ["768p", "480p"]},
                "lora_strength": {"type": "number", "minimum": 0.5, "maximum": 1.2},
            },
        },
    },
    {
        "name": "video.regenerate_2k",
        "description": "Regenerate a project 24 FPS H3 video into strict aspect-preserving 2K with Open-H3-Regenerate-2K-IC, preserving lossless AAC audio.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "source_artifact_id": {"type": "string", "description": "Source 24 FPS H3 video artifact ID"},
                "project_id": {"type": "string", "description": "Owning Studio project ID"},
                "idempotency_key": {"type": "string", "description": "Stable key for submission and recovery"},
                "profile": {"type": "string", "enum": ["open_h3_2k_ic"], "default": "open_h3_2k_ic"},
                "grid_mode": {"type": "string", "enum": ["budget_1440p", "exact_2x"], "default": "budget_1440p"},
                "prompt": {"type": "string", "description": "Optional conditioning prompt; auto-resolved from same-project H3 parent task when omitted"},
                "seed": {"type": "integer", "minimum": 0, "maximum": 4294967295, "default": 7},
                "title": {"type": "string", "description": "Optional readable task title"},
                "postprocess": {"type": "object", "description": "Optional postprocess, e.g. {'interpolate': {'profile': 'rife_2x'}}"},
            },
            "required": ["source_artifact_id", "project_id", "idempotency_key"],
        },
    },
    {
        "name": "video.lipsync",
        "description": "Synchronize lip movements of a project video to a PCM WAV audio track with local LatentSync 1.6.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "project_id": {"type": "string", "description": "Owning Studio project ID"},
                "idempotency_key": {"type": "string", "description": "Stable key for submission and recovery"},
                "source_video_artifact_id": {"type": "string", "description": "Source video artifact ID"},
                "audio_artifact_id": {"type": "string", "description": "Driver PCM WAV audio artifact ID"},
                "inference_steps": {"type": "integer", "minimum": 10, "maximum": 50, "default": 20},
                "guidance_scale": {"type": "number", "minimum": 1.0, "maximum": 3.0, "default": 1.5},
                "seed": {"type": "integer", "minimum": 0, "maximum": 4294967295, "default": 1247},
                "audio_mix_mode": {"type": "string", "enum": ["driver_wav", "source_audio", "mute"], "default": "driver_wav"},
                "title": {"type": "string", "description": "Optional readable task title"},
            },
            "required": ["project_id", "idempotency_key", "source_video_artifact_id", "audio_artifact_id"],
        },
    },
]

VIDEO_TOOLS_SCHEMA.extend([
    {"name": "video.capabilities", "description": "Read host defaults, adapter limits and live Singularity readiness; readiness does not prove GPU generation acceptance.",
     "inputSchema": {"type": "object", "properties": {}}},
])
registry = EtcdRegistry(domain="video", tools=VIDEO_TOOLS_SCHEMA, version=__version__)


def _latent_errors(function):
    """Expose stable post-processing errors without forwarding internal messages."""
    @wraps(function)
    def guarded(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (TaskNotFound, TaskConflict, ValueError, ExecutionError, ArtifactError, httpx.HTTPError, PermissionError) as exc:
            retryable = False
            if isinstance(exc, PermissionError):
                code, message = 'project_access_denied', 'Project access denied.'
            elif isinstance(exc, TaskNotFound):
                code, message = 'task_not_found', 'The task is unavailable in the authorized scope.'
            elif isinstance(exc, TaskConflict):
                code, message = 'idempotency_conflict', 'The idempotency key belongs to different inputs.'
            elif isinstance(exc, ValueError):
                code, message = 'invalid_request', 'Provide a valid public task ID and supported parameters; MP4 input is not accepted.'
            elif isinstance(exc, ExecutionError):
                code = str(exc).split(':', 1)[0]
                messages = {
                    'source_not_found': 'The source is unavailable in the authorized scope.',
                    'archive_unavailable': 'Result archival is unavailable; no processing task was submitted.',
                    'runtime_not_ready': 'The post-processing runtime is not ready; no processing task was submitted.',
                    'source_not_ready': 'The source task has not completed successfully.',
                    'unsupported_source_route': 'The source route does not support latent post-processing.',
                    'missing_latent_bundle': 'The source has no retained latent bundle; MP4-only tasks cannot be processed.',
                    'source_node_mismatch': 'The source resources are not available on the processing node.',
                    'source_identity_mismatch': 'The source resource identity does not match the task.',
                    'invalid_source_descriptor': 'The source resource descriptor is invalid.',
                    'source_changed_after_registration': 'The registered source resources have changed.',
                }
                if code in messages:
                    message = messages[code]
                    retryable = code in {'archive_unavailable', 'runtime_not_ready'}
                else:
                    code, message = 'postprocessing_unavailable', 'Post-processing is unavailable; retain the task ID and retry the query.'
                    retryable = True
            else:
                code, message = 'postprocessing_unavailable', 'Resource access is unavailable; retain the task ID and retry the query.'
                retryable = True
            result = _result({'error': {'code': code, 'message': message, 'retryable': retryable}})
            result.is_error = True
            return result
    return guarded


@mcp.tool(name="video.h3.latent.upscale.generate")
@_latent_errors
def video_h3_latent_generate(source_video_task_id: str, project_id: str | None = None,
                            idempotency_key: str | None = None, profile_id: str | None = None,
                            target_width: int | None = None, target_height: int | None = None,
                            seed: int | None = None) -> types.CallToolResult:
    """Post-process a completed H3 task using retained same-node latent resources; never accept MP4 input."""
    adapter = executor.processing["h3-latent-upscale"]
    record = adapter.generate(source_video_task_id, project_id=project_id, idempotency_key=idempotency_key,
                              profile_id=profile_id, target_width=target_width, target_height=target_height, seed=seed)
    return _result(_task_summary(dict(adapter.public_status(record), task_id=record.video_task_id)))


@mcp.tool(name="video.h3.latent.upscale.status")
@_latent_errors
def video_h3_latent_status(video_task_id: str) -> types.CallToolResult:
    """Read the current status without transferring output files."""
    if _is_task_nsfw(_active_tasks().get(video_task_id)):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    adapter = executor.processing["h3-latent-upscale"]
    adapter.check_access(executor.tasks.get(video_task_id))
    record = adapter.status(video_task_id)
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result(_task_summary(dict(adapter.public_status(record), task_id=record.video_task_id)))


@mcp.tool(name="video.h3.latent.upscale.result")
@_latent_errors
def video_h3_latent_result(video_task_id: str) -> types.CallToolResult:
    """Read the verified fixed version of the latent upscale film."""
    if _is_task_nsfw(_active_tasks().get(video_task_id)):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    adapter = executor.processing["h3-latent-upscale"]
    adapter.check_access(executor.tasks.get(video_task_id))
    record = adapter.result(video_task_id)
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result(adapter.public_result(record))


@mcp.tool(name="video.h3.latent.upscale.preview")
@_latent_errors
def video_h3_latent_preview(video_task_id: str) -> types.CallToolResult:
    """Read the fixed version of the latent upscale preview."""
    if _is_task_nsfw(_active_tasks().get(video_task_id)):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    adapter = executor.processing["h3-latent-upscale"]
    adapter.check_access(executor.tasks.get(video_task_id))
    record = adapter.result(video_task_id)
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result(adapter.public_result(record, preview=True))


@mcp.tool(name="video.depth.generate")
def video_depth_generate(project_id: str, idempotency_key: str, source_artifact_id: str,
                         model: str = "video-depth-anything", output_format: str = "mp4") -> types.CallToolResult:
    """Queue temporal RGB-to-depth conversion of a registered project video."""
    forwarded = _operator_alias("video.depth", "depth", project_id, idempotency_key, {
        "source_artifact_id": source_artifact_id, "output_format": output_format})
    if forwarded is not None:
        return _result(forwarded)
    record = executor.depth.generate(project_id=project_id, idempotency_key=idempotency_key,
                                    source_artifact_id=source_artifact_id, model=model, output_format=output_format)
    return _result({**executor.depth.public_status(record), **titles.project(executor.tasks, record)})


@mcp.tool(name="video.depth.status")
def video_depth_status(video_task_id: str) -> types.CallToolResult:
    """Check the status of a depth extraction task."""
    if (forwarded := _operator_task(video_task_id)) is not None:
        return forwarded
    if _is_task_nsfw(_active_tasks().get(video_task_id)):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    record = executor.depth.status(video_task_id)
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result({**executor.depth.public_status(record), **titles.project(executor.tasks, record)})


@mcp.tool(name="video.depth.result")
def video_depth_result(video_task_id: str) -> types.CallToolResult:
    """Read the fixed Artifact receipt for a completed depth extraction task."""
    if (forwarded := _operator_task(video_task_id)) is not None:
        return forwarded
    if _is_task_nsfw(_active_tasks().get(video_task_id)):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    record = executor.depth.result(video_task_id)
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result({**executor.depth.public_result(record), **titles.project(executor.tasks, record)})


def video_depth_preview(video_task_id: str) -> types.CallToolResult:
    """Get an immutable side-by-side source RGB / grayscale depth MP4."""
    if (forwarded := _operator_task(video_task_id)) is not None:
        return forwarded
    if _is_task_nsfw(_active_tasks().get(video_task_id)):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    record = executor.depth.result(video_task_id)
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result({**executor.depth.public_result(record, preview=True), **titles.project(executor.tasks, record)})


# Legacy video.world_reconstruct.* MCP tools were migrated to first-class world-mcp (v0.1.10+).


@mcp.tool(name="video.refvsr.workspace")
@tool_errors
def refvsr_workspace(action: str, project_id: str, payload: dict) -> types.CallToolResult:
    """Private Studio RefVSR control bridge."""
    from .refvsr_workspace import dispatch
    try:
        return _result(dispatch(executor, _is_task_nsfw, action, project_id, payload))
    except PermissionError:
        return _result({"failure": 403})
    except (ValueError, TypeError, KeyError, TaskNotFound):
        return _result({"failure": 422})


@mcp.tool(name="video.sr.generate")
@tool_errors
def video_sr_generate(project_id: str, idempotency_key: str, source_artifact_id: str,
                      target_width: int, target_height: int, quality_mode: str = "standard",
                      backend: str = "seedvr2", seed: int | None = None,
             reference_artifact_ids: list[str] | None = None,
             first_frame_artifact_id: str | None = None, prompt: str = "") -> types.CallToolResult:
    """Restore one fixed MP4 with SeedVR2 or video-refvsr (up to four fixed image IDs and an optional opening frame). Reuse the same project and idempotency key on retry."""
    record = sr_fixed.generate(executor, project_id, idempotency_key, source_artifact_id,
        target_width=target_width, target_height=target_height,
        quality_mode=quality_mode, backend=backend, seed=seed,
        reference_artifact_ids=reference_artifact_ids, first_frame_artifact_id=first_frame_artifact_id, prompt=prompt)
    return _result(_task_summary(dict(executor.processing["sr"].public_status(record), task_id=record.video_task_id)))


@mcp.tool(name="video.interpolate.generate")
def video_interpolate_generate(project_id: str, idempotency_key: str, source_artifact_id: str,
                               target_fps_num: int = 48, target_fps_den: int = 1,
                               backend: str = "rife") -> types.CallToolResult:
    """Double a project video's CFR frame rate with RIFE, preserving duration and dimensions."""
    authorize(executor.client, project_id)
    forwarded = _operator_alias("video.interpolate", "interpolate", project_id, idempotency_key, {
        "source_artifact_id": source_artifact_id, "target_fps_num": target_fps_num, "target_fps_den": target_fps_den})
    if forwarded is not None:
        return _result(forwarded)
    adapter = executor.processing["interpolate"]
    record = adapter.generate(project_id=project_id, idempotency_key=idempotency_key,
        source_artifact_id=source_artifact_id, target_fps_num=target_fps_num,
        target_fps_den=target_fps_den, backend=backend)
    return _result({**adapter.public_status(record), **titles.project(executor.tasks, record)})


@mcp.tool(name="video.sr.status")
@tool_errors
def video_sr_status(video_task_id: str) -> types.CallToolResult:
    """Read the current super-resolution task status without transferring files."""
    sr_fixed.checked_task(executor, video_task_id, _is_task_nsfw)
    adapter = executor.processing["sr"]
    record = adapter.status(video_task_id)
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result(_task_summary(adapter.public_status(record)))


@mcp.tool(name="video.sr.result")
@tool_errors
def video_sr_result(video_task_id: str) -> types.CallToolResult:
    """Return the verified fixed Artifact ID and media digest for the restored film."""
    return _result(sr_fixed.result(executor, video_task_id, _is_task_nsfw))


@mcp.tool(name="video.sr.preview")
@tool_errors
def video_sr_preview(video_task_id: str) -> types.CallToolResult:
    """Return the separate fixed Artifact ID and digest for the side-by-side preview."""
    return _result(sr_fixed.result(executor, video_task_id, _is_task_nsfw, preview=True))


@mcp.tool(name="video.interpolate.status")
def video_interpolate_status(video_task_id: str) -> types.CallToolResult:
    """Check the status of a RIFE interpolation task."""
    if (forwarded := _operator_task(video_task_id)) is not None:
        return forwarded
    existing = _active_tasks().get(video_task_id)
    if _is_task_nsfw(existing):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    authorize(executor.client, existing.project_id)
    adapter = executor.processing["interpolate"]
    record = adapter.status(video_task_id)
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result({**adapter.public_status(record), **titles.project(executor.tasks, record)})


@mcp.tool(name="video.interpolate.result")
def video_interpolate_result(video_task_id: str) -> types.CallToolResult:
    """Read the fixed Artifact receipt for a completed RIFE interpolation task."""
    if (forwarded := _operator_task(video_task_id)) is not None:
        return forwarded
    existing = _active_tasks().get(video_task_id)
    if _is_task_nsfw(existing):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    authorize(executor.client, existing.project_id)
    adapter = executor.processing["interpolate"]
    record = adapter.result(video_task_id)
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result({**adapter.public_result(record), **titles.project(executor.tasks, record)})


def video_interpolate_preview(video_task_id: str) -> types.CallToolResult:
    if (forwarded := _operator_task(video_task_id)) is not None:
        return forwarded
    existing = _active_tasks().get(video_task_id)
    if _is_task_nsfw(existing):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    authorize(executor.client, existing.project_id)
    adapter = executor.processing["interpolate"]
    record = adapter.result(video_task_id)
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result({**adapter.public_result(record, preview=True), **titles.project(executor.tasks, record)})


def _submit_regenerate_2k(
    *,
    source_artifact_id: str,
    project_id: str,
    idempotency_key: str,
    profile: str = "open_h3_2k_ic",
    grid_mode: str = "budget_1440p",
    prompt: str | None = None,
    seed: int = 7,
    title: object = None,
    postprocess: dict | None = None,
) -> dict[str, object]:
    authorize(executor.client, project_id)
    from .delivery import normalize_regenerate_postprocess
    forwarded = _operator_alias("video.regenerate_2k", "regenerate_2k", project_id, idempotency_key, {
        "source_artifact_id": source_artifact_id, "grid_mode": grid_mode, "prompt": prompt, "seed": seed,
        "postprocess": normalize_regenerate_postprocess(postprocess)}) if operator_forward.operator_url(
        operator_forward.ENGINE_CLUSTER) else None
    if forwarded is not None:
        return forwarded
    adapter = executor.processing["regenerate_2k"]
    warning = None
    cleaned_title = None
    if title is not None:
        try:
            cleaned_title = titles.validate_title(title)
        except ValueError:
            cleaned_title, warning = None, "invalid_optional_title; readable fallback used"
    token = titles.PROVIDED_TITLE.set(cleaned_title)
    try:
        record = adapter.generate(
            project_id=project_id,
            idempotency_key=idempotency_key,
            source_artifact_id=source_artifact_id,
            profile=profile,
            grid_mode=grid_mode,
            prompt=prompt,
            seed=seed,
            postprocess=postprocess,
        )
    finally:
        titles.PROVIDED_TITLE.reset(token)
    naming = titles.project(executor.tasks, record)
    if warning:
        naming["title_warning"] = warning
    res = adapter.public_status(record)
    res["task_id"] = record.video_task_id
    return {**res, **naming}


@mcp.tool(name="video.motion_transfer")
@tool_errors
def video_motion_transfer(project_id: str, idempotency_key: str, source_artifact_id: str,
                          character_image_artifact_id: str, prompt: str = "",
                          environment_mode: str = "model_default", environment_image_artifact_id: str | None = None,
                          audio_mode: str = "preserve_source", quality_preset: str = "standard",
                          seed: int = 7, outfit_image_artifact_id: str | None = None) -> types.CallToolResult:
    """Transfer the motion in a project video to the target character."""
    authorize(executor.client, project_id)
    arguments = {"source_artifact_id": source_artifact_id, "character_image_artifact_id": character_image_artifact_id,
                 "environment_mode": environment_mode, "prompt": prompt, "audio_mode": audio_mode,
                 "quality_preset": quality_preset, "seed": seed}
    if outfit_image_artifact_id is not None:
        arguments["outfit_image_artifact_id"] = outfit_image_artifact_id
    if environment_image_artifact_id is not None:
        arguments["environment_image_artifact_id"] = environment_image_artifact_id
    return _result(operator_forward.forward("video.motion_transfer", arguments, project_id=project_id,
                                            idempotency_key=idempotency_key))


@mcp.tool(name="video.motion_transfer.preview")
@tool_errors
def video_motion_transfer_preview(video_task_id: str) -> types.CallToolResult:
    """Read the comparison artifact of an existing motion-transfer task."""
    if operator_forward.operator_for_task(video_task_id) != operator_forward.MOTION_TRANSFER:
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result(operator_forward.status(video_task_id, action="preview"))


@mcp.tool(name="video.character_swap")
@mcp.tool(name="video.character_swap.generate")
@tool_errors
def video_character_swap(project_id: str, idempotency_key: str, source_artifact_id: str,
                         character_image_artifact_id: str, prompt: str, seed: int = 7,
                         character_lora_version: str = "v1.5", lora_strength: float = 1.0,
                         turbo_variant: str = "fl2v_turbo_8step", resolution_preset: str = "768p",
                         seed_mode: str = "fixed") -> types.CallToolResult:
    """Replace one person in a project video using its target character image."""
    authorize(executor.client, project_id)
    forwarded = _operator_alias("video.character_swap", "character_swap", project_id, idempotency_key, {
        "source_artifact_id": source_artifact_id, "character_image_artifact_id": character_image_artifact_id,
        "prompt": prompt, "seed": seed, "character_lora_version": character_lora_version, "lora_strength": lora_strength,
        "turbo_variant": turbo_variant, "resolution_preset": resolution_preset, "seed_mode": seed_mode})
    if forwarded is not None:
        return _result(forwarded)
    adapter = executor.processing["character_swap"]
    record = adapter.generate(project_id=project_id, idempotency_key=idempotency_key,
        source_artifact_id=source_artifact_id, character_image_artifact_id=character_image_artifact_id,
        prompt=prompt, seed=seed, character_lora_version=character_lora_version, lora_strength=lora_strength,
        turbo_variant=turbo_variant, resolution_preset=resolution_preset, seed_mode=seed_mode)
    return _result({**adapter.public_status(record), "task_id": record.video_task_id,
                    **titles.project(executor.tasks, record)})


@mcp.tool(name="video.regenerate_2k.generate")
@tool_errors
def video_regenerate_2k_generate(
    project_id: str,
    idempotency_key: str,
    source_artifact_id: str,
    profile: str = "open_h3_2k_ic",
    grid_mode: str = "budget_1440p",
    prompt: str | None = None,
    seed: int = 7,
    title: str | None = None,
    postprocess: dict | None = None,
) -> types.CallToolResult:
    """Regenerate an existing 24 FPS H3 video into strict aspect-preserving 2K."""
    return _result(
        _submit_regenerate_2k(
            source_artifact_id=source_artifact_id,
            project_id=project_id,
            idempotency_key=idempotency_key,
            profile=profile,
            grid_mode=grid_mode,
            prompt=prompt,
            seed=seed,
            title=title,
            postprocess=postprocess,
        )
    )


@mcp.tool(name="video.regenerate_2k.status")
@tool_errors
def video_regenerate_2k_status(video_task_id: str) -> types.CallToolResult:
    """Check the status of a 2K regeneration task."""
    if (forwarded := _operator_task(video_task_id)) is not None:
        return forwarded
    existing = _active_tasks().get(video_task_id)
    if _is_task_nsfw(existing):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    authorize(executor.client, existing.project_id)
    adapter = executor.processing["regenerate_2k"]
    record = adapter.status(video_task_id)
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result({**adapter.public_status(record), **titles.project(executor.tasks, record)})


@mcp.tool(name="video.regenerate_2k.result")
@tool_errors
def video_regenerate_2k_result(video_task_id: str) -> types.CallToolResult:
    """Read the fixed Artifact receipt for a completed 2K regeneration task."""
    if (forwarded := _operator_task(video_task_id)) is not None:
        return forwarded
    existing = _active_tasks().get(video_task_id)
    if _is_task_nsfw(existing):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    authorize(executor.client, existing.project_id)
    adapter = executor.processing["regenerate_2k"]
    record = adapter.result(video_task_id)
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result({**adapter.public_result(record), **titles.project(executor.tasks, record)})


@tool_errors
def video_regenerate_2k_preview(video_task_id: str) -> types.CallToolResult:
    if (forwarded := _operator_task(video_task_id)) is not None:
        return forwarded
    existing = _active_tasks().get(video_task_id)
    if _is_task_nsfw(existing):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    authorize(executor.client, existing.project_id)
    adapter = executor.processing["regenerate_2k"]
    record = adapter.result(video_task_id)
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result({**adapter.public_result(record, preview=True), **titles.project(executor.tasks, record)})


@mcp.tool(name="video.character_swap.status")
@tool_errors
def video_character_swap_status(video_task_id: str) -> types.CallToolResult:
    """Check the status of a character swap task."""
    if (forwarded := _operator_task(video_task_id)) is not None:
        return forwarded
    existing = _active_tasks().get(video_task_id)
    if existing.service != "character_swap" or _is_task_nsfw(existing):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    authorize(executor.client, existing.project_id)
    adapter = executor.processing["character_swap"]
    record = adapter.status(video_task_id)
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result({**adapter.public_status(record), **titles.project(executor.tasks, record)})


@mcp.tool(name="video.character_swap.result")
@tool_errors
def video_character_swap_result(video_task_id: str) -> types.CallToolResult:
    """Read the fixed Artifact receipt for a completed character swap task."""
    if (forwarded := _operator_task(video_task_id)) is not None:
        return forwarded
    existing = _active_tasks().get(video_task_id)
    if existing.service != "character_swap" or _is_task_nsfw(existing):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    authorize(executor.client, existing.project_id)
    adapter = executor.processing["character_swap"]
    record = adapter.result(video_task_id)
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result({**adapter.public_result(record), **titles.project(executor.tasks, record)})


@mcp.tool(name="video.character_swap.preview")
@tool_errors
def video_character_swap_preview(video_task_id: str) -> types.CallToolResult:
    """Read the fixed preview receipt for a completed character swap."""
    if (forwarded := _operator_task(video_task_id)) is not None:
        return forwarded
    existing = _active_tasks().get(video_task_id)
    if existing.service != "character_swap" or _is_task_nsfw(existing):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    authorize(executor.client, existing.project_id)
    adapter = executor.processing["character_swap"]
    record = adapter.result(video_task_id)
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result({**adapter.public_result(record, preview=True), **titles.project(executor.tasks, record)})


@mcp.tool(name="video.lipsync")
@mcp.tool(name="video.lipsync.generate")
@tool_errors
def video_lipsync(
    project_id: str,
    idempotency_key: str,
    source_video_artifact_id: str,
    audio_artifact_id: str,
    inference_steps: int = 20,
    guidance_scale: float = 1.5,
    seed: int = 1247,
    audio_mix_mode: str = "driver_wav",
    title: str | None = None,
) -> types.CallToolResult:
    """Synchronize lip movement on a project video using a dry vocal PCM WAV via LatentSync 1.6."""
    authorize(executor.client, project_id)
    # Enforce NSFW source video isolation (S5)
    t_store = _active_tasks()
    r_store = _active_ratings()
    if getattr(t_store, "root", None) is not None and t_store.root.is_dir():
        for path in t_store.root.glob("video_task_*.json"):
            try:
                src_rec = TaskRecord.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if src_rec.project_id == project_id and (
                src_rec.artifact_id == source_video_artifact_id
                or (src_rec.delivery or {}).get("final_artifact_id") == source_video_artifact_id
            ):
                if t_store.is_record_nsfw(src_rec, r_store):
                    raise TaskNotFound(f"NOT_FOUND: {source_video_artifact_id}")
    forwarded = _operator_alias("video.lipsync", "lipsync", project_id, idempotency_key, {
        "source_video_artifact_id": source_video_artifact_id, "audio_artifact_id": audio_artifact_id,
        "inference_steps": inference_steps, "guidance_scale": guidance_scale, "seed": seed, "audio_mix_mode": audio_mix_mode})
    if forwarded is not None:
        return _result(forwarded)
    tok = titles.PROVIDED_TITLE.set(titles.validate_title(title) if title is not None else None)
    try:
        adapter = executor.processing["lipsync"]
        record = adapter.generate(
            project_id=project_id,
            idempotency_key=idempotency_key,
            source_artifact_id=source_video_artifact_id,
            audio_artifact_id=audio_artifact_id,
            inference_steps=inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            audio_mix_mode=audio_mix_mode,
        )
    finally:
        titles.PROVIDED_TITLE.reset(tok)
    return _result({**adapter.public_status(record), "task_id": record.video_task_id,
                    **titles.project(executor.tasks, record)})


@mcp.tool(name="video.lipsync.status")
@tool_errors
def video_lipsync_status(video_task_id: str) -> types.CallToolResult:
    """Check the status of a lip sync task."""
    if (forwarded := _operator_task(video_task_id)) is not None:
        return forwarded
    existing = _active_tasks().get(video_task_id)
    if existing.service != "lipsync" or _is_task_nsfw(existing):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    authorize(executor.client, existing.project_id)
    adapter = executor.processing["lipsync"]
    record = adapter.status(video_task_id)
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result({**adapter.public_status(record), **titles.project(executor.tasks, record)})


@mcp.tool(name="video.lipsync.result")
@tool_errors
def video_lipsync_result(video_task_id: str) -> types.CallToolResult:
    """Read the fixed Artifact receipt for a completed lip sync task."""
    if (forwarded := _operator_task(video_task_id)) is not None:
        return forwarded
    existing = _active_tasks().get(video_task_id)
    if existing.service != "lipsync" or _is_task_nsfw(existing):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    authorize(executor.client, existing.project_id)
    adapter = executor.processing["lipsync"]
    record = adapter.result(video_task_id)
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result({**adapter.public_result(record), **titles.project(executor.tasks, record)})


@tool_errors
def video_lipsync_preview(video_task_id: str) -> types.CallToolResult:
    if (forwarded := _operator_task(video_task_id)) is not None:
        return forwarded
    existing = _active_tasks().get(video_task_id)
    if existing.service != "lipsync" or _is_task_nsfw(existing):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    authorize(executor.client, existing.project_id)
    adapter = executor.processing["lipsync"]
    record = adapter.result(video_task_id)
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {video_task_id}")
    return _result({**adapter.public_result(record, preview=True), **titles.project(executor.tasks, record)})


def _result(value: dict[str, object]) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(value, ensure_ascii=False))], structuredContent=value)


@mcp.tool(name="video.tela.revalidate")
def video_tela_revalidate(project_id: str, task_id: str, fixed_inputs: dict[str, str],
                          admitted: dict[str, str], restore: bool) -> types.CallToolResult:
    """Recheck the queued caller and the exact role bindings before execution."""
    import re
    from .tela_inputs import resolve
    if not (CALLER.get() or {}).get("tela_bridge") or not re.fullmatch(r"tela-[0-9]{14}-[0-9]{4,19}", task_id):
        raise ValueError("Tela is unavailable")
    actor = authorize(executor.client, require_project_id(project_id))
    from .tela_project import bind
    versions = []
    resolve(artifacts, actor, project_id, fixed_inputs, admitted=admitted, restore=restore,
            resolved_versions=versions)
    if not versions:
        raise ValueError("missing_tela_bindings")
    bind(executor.client, artifacts, actor, project_id, task_id, "inputs", versions, check_only=not restore)
    return _result(dict(task_id=task_id, project_id=project_id, **fixed_inputs))


@mcp.tool(name="video.tela.archive")
def video_tela_archive(project_id: str, task_id: str, idempotency_key: str) -> types.CallToolResult:
    """Reconcile one pending render. Only the authenticated Tela control service may initiate it."""
    import re
    from . import film_archive
    token = os.getenv("TELA_CALLBACK_TOKEN")
    if not token or not (CALLER.get() or {}).get("tela_bridge"):
        raise ValueError("Tela is unavailable")
    if not re.fullmatch(r"tela-[0-9]{14}-[0-9]{4,19}", task_id):
        raise ValueError("invalid Tela task")
    actor = authorize(executor.client, require_project_id(project_id))
    response = httpx.post(
        "http://tela-control:8080/internal/video/output",
        headers={"Authorization": "Bearer " + token, "X-User-Id": actor["user_id"],
                 "X-Organization-Id": actor["organization_id"], "X-Project-Id": project_id},
        json={"task_id": task_id, "idempotency_key": idempotency_key}, timeout=30, trust_env=False)
    response.raise_for_status()
    result = response.json()
    if (result.get("task_id") != task_id or result.get("project_id") != project_id
            or not re.fullmatch("[0-9a-f]{64}", result.get("output_sha256") or "")):
        raise ValueError("invalid Tela output")
    job = dict(project=project_id, task=task_id, write_id=film_archive.uuid7())
    saved = film_archive.archive(artifacts, actor, job, result, tela=True)
    from .tela_project import bind
    bind(executor.client, artifacts, actor, project_id, task_id, "output", [dict(saved["media"], mime="video/mp4")])
    return _result(dict(task_id=task_id, project_id=project_id, sha256=saved["sha256"],
                        artifact_id="vfa1_" + saved["media"]["version_id"]))


@mcp.tool(name="video.tela.render")
def video_tela_render(project_id: str, arguments: dict, idempotency_key: str,
                      source: str = "mcp") -> types.CallToolResult:
    """Submit a Tela shot through Video MCP. Identity comes from the authenticated caller."""
    token = os.getenv("TELA_CALLBACK_TOKEN")
    if not token or not (CALLER.get() or {}).get("tela_bridge"):
        raise ValueError("Tela is unavailable")
    if not project_id.strip() or source not in ("ui", "mcp") or arguments.get("project_id", project_id) != project_id:
        raise ValueError("invalid Tela scope")
    actor = authorize(executor.client, project_id)
    from .tela_inputs import resolve
    resolved = resolve(artifacts, actor, project_id, arguments)
    fixed_inputs = {k: v for k, v in arguments.items() if resolved[k] != v}
    arguments = resolved
    response = httpx.post(
        "http://tela-control:8080/internal/video/render",
        headers={"Authorization": "Bearer " + token, "X-User-Id": actor["user_id"],
                 "X-Organization-Id": actor["organization_id"], "X-Project-Id": project_id},
        json={"arguments": {**arguments, "project_id": project_id}, "source": source, "fixed_inputs": fixed_inputs,
              "idempotency_key": idempotency_key}, timeout=30, trust_env=False)
    response.raise_for_status()
    result = response.json()
    if result.get("status") != 200:
        return types.CallToolResult(isError=True, structuredContent=result,
                                    content=[types.TextContent(type="text", text=result["error"])])
    return _result(result)


def _processing_source(project, fixed):
    return _bind_processing(project, fixed, None, {})[0]


def _bind_processing(project, fixed, route, params):
    from .tela_inputs import resolve
    from .lipsync_fixed import check_ratings
    actor = authorize(executor.client, require_project_id(project))
    versions = []
    store = executor.artifacts
    native = resolve(store, actor, project, {"source": fixed}, resolved_versions=versions)["source"]
    check_ratings(_active_ratings(), versions)
    media = processing_fixed.inspect_source(store.content_path(store.get(native, project)), route, params) if route else None
    if authorize(executor.client, project) != actor:
        raise PermissionError("project access denied")
    return native, media


def _operator_alias(alias: str, service: str, project_id: str, idempotency_key: str | None, arguments: dict) -> dict | None:
    """Forward a migrated tool to its operator app when that operator is configured."""
    owner = operator_forward.OPERATOR_FOR_SERVICE.get(service)
    if not owner or not operator_forward.operator_url(owner):
        return None
    if alias in _PROCESSING and str(arguments.get("source_artifact_id", "")).startswith("vfa1_"):
        fixed = arguments["source_artifact_id"]
        if service in ("interpolate", "depth"):
            params = processing_fixed.parameters(service, arguments)
            native, _ = _bind_processing(project_id, fixed, service, params)
            arguments = params
        else:
            native = _processing_source(project_id, fixed)
        arguments = dict(arguments, source_artifact_id=native, fixed_source_id=fixed)
    return operator_forward.forward(alias, arguments, project_id=project_id, idempotency_key=idempotency_key)


def _forward_h3_generation(alias: str, *, model: str | None = None, route: str | None, project_id: str, idempotency_key: str, prompt: str,
                           duration_seconds: int, aspect_ratio: str | None, references: dict | None,
                           quality_profile: str | None, postprocess: dict | None,
                           image_guidance: str | None = None, image_guides=None, seed: int | None = None,
                           audio_guidance: str | None = None,
                           shot_delivery_sha256: str | None = None) -> types.CallToolResult | None:
    """FastH3 / Singularity routes (and their P2 2K / P3 RIFE chain) run in video-engine-cluster."""
    if model and model not in {"minimax-h3-ref2va", "MiniMaxAI/MiniMax-H3"} and route not in {"h3-fasth3", "h3-singularity"}:
        return None
    effective_route = route or executor.runtime_route
    if effective_route in {"h3", "local"}:
        service = "h3-fasth3"
    else:
        service = executor._service_for_route(effective_route)
    if service not in {"h3-fasth3", "h3-singularity"}:
        return None
    if not operator_forward.operator_url(operator_forward.ENGINE_CLUSTER):
        return None
    from .delivery import normalize as normalize_postprocess
    authorize(executor.client, project_id)
    muse.check_generation_key(_active_tasks(), project_id, idempotency_key)
    chain = normalize_postprocess(postprocess, service)
    if audio_guidance is not None:
        raise ValueError("capability_not_supported")
    if image_guides is not None or seed is not None:
        if service != "h3-fasth3":
            raise ValueError("capability_not_supported")
        if seed is not None and (type(seed) is not int or not 0 <= seed <= 0xffffffff):
            raise ValueError("invalid_seed")
        executor._normalize(require_project_id(project_id), model or "minimax-h3-ref2va",
                            prompt, duration_seconds, aspect_ratio or "16:9", references or {},
                            service, quality_profile or route_quality_profile(service),
                            audio_guidance, image_guidance, image_guides=image_guides)
    forwarded = operator_forward.forward(alias, {
        **({"shot_delivery_sha256": shot_delivery_sha256} if shot_delivery_sha256 else {}),
        **({"image_guides": image_guides} if image_guides is not None else {}),
        **({"seed": seed} if seed is not None else {}),
        "prompt": prompt, "route": service, "duration_seconds": duration_seconds, "aspect_ratio": aspect_ratio,
        "references": references or None, "quality_profile": quality_profile, "postprocess": chain,
        **({"image_guidance": image_guidance} if image_guidance is not None else {}),
    }, project_id=project_id, idempotency_key=idempotency_key)
    return _result(forwarded)


def _operator_task(task_id: str, action: str = "status") -> types.CallToolResult | None:
    """Status/result of a task that lives in an operator ledger (vec-/vls-/hcs- ids)."""
    if not operator_forward.operator_for_task(task_id or ""):
        return None
    return _result(operator_forward.status(task_id, action=action))


@mcp.tool(name="video.budget")
async def video_budget(tool: str, arguments: dict[str, object]) -> types.CallToolResult:
    """Estimate native costs without uploading media, reserving funds or starting a job."""
    schema = await mcp.budget_schema(tool)
    data = await asyncio.to_thread(budget.estimate, executor, authorize, tool, arguments, schema)
    reply = _result(data)
    reply.is_error = "error" in data
    return reply


def _public_capabilities(value):
    # The provider catalog is shared with internal adapters. Never mutate it
    # or require a client to supply a provider's private media URL.
    if isinstance(value, list):
        return [_public_capabilities(item) for item in value]
    if not isinstance(value, dict):
        return value
    public = {k: _public_capabilities(v) for k, v in value.items() if not k.endswith("_url")}
    props = public.get("properties")
    inline = False
    if isinstance(props, dict):
        # The Google adapter builds this object from an authorized frame.
        # It is not a client input, even when advertised by a channel schema.
        # Inspect the original declaration before recursion removes data.
        image = value["properties"].get("image")
        fields = image.get("properties") if isinstance(image, dict) else None
        inline = isinstance(fields, dict) and "data" in fields and "mime_type" in fields
        public["properties"] = {k: v for k, v in props.items()
                                if not private_media_field(k) and not (inline and k == "image")}
    # A composition branch can require fields declared in another branch.
    if isinstance(public.get("required"), list):
        public["required"] = [k for k in public["required"]
                              if not isinstance(k, str) or not (private_media_field(k) or inline and k == "image")]
    return public


@mcp.tool(name="video.capabilities")
def video_capabilities() -> types.CallToolResult:
    """Read adapter limits and live Singularity readiness; readiness is not GPU acceptance."""
    caps = executor.capabilities()
    return _result(_public_capabilities({**caps, "operator_apps": operator_forward.capabilities()}))


@tool_errors
def video_import(project_id: str, filename: str, expected_sha256: str,
                 source_url: str | None = None, content_base64: str | None = None) -> types.CallToolResult:
    """Import exactly one allowed HTTPS source or <=3 MiB image payload; never resolve central IDs."""
    if (source_url is None) == (content_base64 is None):
        raise ValueError("provide exactly one of source_url or content_base64")
    common = dict(project_id=project_id, filename=filename, expected_sha256=expected_sha256)
    record = (executor.import_image(**common, content_base64=content_base64) if content_base64 is not None
              else executor.import_asset(**common, source_url=source_url))
    return _result({"status": "completed", "project_id": record.project_id, "artifact": record.model_dump(),
                    "download_path": artifacts.download_path(record.artifact_id)})


@tool_errors
def video_import_prepare(project_id: str, idempotency_key: str, filename: str, size: int,
                         sha256: str, purpose: str, source_content_ref: dict[str, str] | None = None,
                         image_task_id: str | None = None, artifact_id: str | None = None) -> types.CallToolResult:
    """Import an archived MOSS source with image_task_id, source_content_ref and purpose=reference.
    Set artifact_id for verified Station reuse without client uploads.
    Otherwise prepare a resumable upload. A claimed ContentRef alone never triggers a read.
    """
    if artifact_id is not None:
        from .image_source import import_station
        return _result(import_station(executor, authorize, project_id=project_id, artifact_id=artifact_id,
            image_task_id=image_task_id, source_content_ref=source_content_ref, filename=filename,
            idempotency_key=idempotency_key, size=size, sha256=sha256, purpose=purpose))
    if image_task_id is not None:
        from .image_source import import_moss
        return _result(import_moss(executor, authorize, project_id=project_id,
            image_task_id=image_task_id, source_content_ref=source_content_ref, filename=filename,
            idempotency_key=idempotency_key, size=size, sha256=sha256, purpose=purpose))
    return _result(executor.imports.prepare(project_id=project_id, idempotency_key=idempotency_key,
        filename=filename, size=size, sha256=sha256, purpose=purpose, source_content_ref=source_content_ref))


@tool_errors
def video_import_chunk(project_id: str, import_id: str, offset: int, content_base64: str, sha256: str) -> types.CallToolResult:
    """Append up to 512 KiB at the confirmed offset; identical repeated bytes are safe."""
    return _result(executor.imports.chunk(project_id=project_id, import_id=import_id, offset=offset,
        content_base64=content_base64, sha256=sha256))


@tool_errors
def video_import_status(project_id: str, import_id: str) -> types.CallToolResult:
    """Read the durable offset and final immutable identity after an interrupted upload."""
    return _result(executor.imports.status(project_id=project_id, import_id=import_id,
        authorize_image=lambda: authorize(executor.client, project_id, require_write=False)))


def video_import_commit(project_id: str, import_id: str) -> types.CallToolResult:
    """Verify all bytes and decode media before publishing a native Video artifact."""
    try:
        committed = executor.imports.commit(project_id=project_id, import_id=import_id)
    except ValueError as exc:
        # Validators carry stable codes, but arbitrary exception text may contain
        # private paths. Never echo it or infer retryability from its wording.
        messages = {code: message for code, message in MESSAGES.items()
                    if code.startswith(("reference_", "import_", "invalid_import_")) or code == "image_source_managed"}
        code = str(exc)
        if code not in messages:
            code = "import_validation_failed"
        result = _result({"error": {
            "code": code,
            "message": messages.get(code, "The import could not be validated. Check the media and import parameters."),
            "retryable": code == "import_incomplete",
            "source": "video",
        }})
        result.is_error = True
        return result
    return _result(committed)


@mcp.tool(name="video.preflight")
@tool_errors
def video_preflight(project_id: str, prompt: str = "",
                    references: dict[str, list[dict[str, str]]] | None = None,
                    duration_seconds: int = 5, aspect_ratio: str | None = None,
                    model: str | None = None, route: str | None = None,
                    quality_profile: str | None = None, mode: str | None = None,
                    resolution: str | None = None, postprocess: dict | None = None,
                    channel_account_id: str | None = None,
                    audio_guidance: str | None = None,
                    image_guidance: Annotated[str | None, Field(default=None, description=IMAGE_GUIDANCE_DESCRIPTION)] = None,
                    image_guides: Annotated[list[dict[str, object]] | None, Field(default=None, description=IMAGE_GUIDES_DESCRIPTION, json_schema_extra=IMAGE_GUIDES_SCHEMA)] = None,
                    source_artifact_id: str | None = None,
                    character_image_artifact_id: str | None = None,
                    character_lora_version: str = "v1.5", turbo_variant: str = "fl2v_turbo_8step",
                    lora_strength: float = 1.0, resolution_preset: str = "768p",
                    profile: str | None = None,
                    grid_mode: str | None = None,
                    seed: int | None = None,
                    workflow_params: dict[str, object] | None = None,
                    upscale: str | None = None,
                    audio_artifact_id: str | None = None,
                    inference_steps: int = 20,
                    guidance_scale: float = 1.5,
                    audio_mix_mode: str = "driver_wav", operation: str | None = None,
                    environment_mode: str = "model_default", environment_image_artifact_id: str | None = None,
                    audio_mode: str = "preserve_source", quality_preset: str = "standard",
                    outfit_image_artifact_id: str | None = None,
                    target_width: StrictInt | None = None, target_height: StrictInt | None = None,
                    quality_mode: str | None = None, backend: str | None = None,
                    reference_artifact_ids: list[str] | None = None, first_frame_artifact_id: str | None = None,
                    target_fps_num: StrictInt | None = None, target_fps_den: StrictInt | None = None,
                    output_format: str | None = None) -> types.CallToolResult:
    """Validate media, parameters and channel admission. Use video.budget for cost estimates.

    Use fixed vfa1_ IDs in references.images. A first_frame can stand alone. Add last_frame only for an end frame.
    For SeedVR2 or video-refvsr use route=sr, source_artifact_id and target_width/target_height. GPU admission is separate.
    For depth use route=depth and MP4 output. For route=interpolate supply the doubled target_fps_num/target_fps_den.
    """
    if "motion_transfer" in (operation, route, mode):
        authorize(executor.client, project_id)
        if image_guides is not None:
            raise ValueError("image_guides_require_h3_fasth3")
        return _result(operator_forward.motion_preflight({
            "source_artifact_id": source_artifact_id, "character_image_artifact_id": character_image_artifact_id,
            "environment_mode": environment_mode, "environment_image_artifact_id": environment_image_artifact_id,
            "outfit_image_artifact_id": outfit_image_artifact_id,
            "audio_mode": audio_mode, "quality_preset": quality_preset, "prompt": prompt, "seed": seed,
        }, project_id=project_id))
    if image_guides is not None and (
        source_artifact_id is not None or character_image_artifact_id is not None
        or route in {"character_swap", "regenerate_2k", "lipsync"}
        or mode in {"character_swap", "lipsync"}
        or model == "latentsync-1.6" or audio_artifact_id is not None
    ):
        raise ValueError("image_guides_require_h3_fasth3")
    if route == "lipsync" or mode == "lipsync" or model == "latentsync-1.6" or audio_artifact_id is not None:
        from .lipsync import prepare_request as prepare_lipsync_request
        authorize(executor.client, project_id)
        if not source_artifact_id or not audio_artifact_id:
            raise ValueError("source video and audio artifact are required")
        request = prepare_lipsync_request(executor.artifacts, project_id, source_artifact_id, {
            "audio_artifact_id": audio_artifact_id,
            "inference_steps": inference_steps,
            "guidance_scale": guidance_scale,
            "seed": 1247 if seed is None else seed,
            "audio_mix_mode": audio_mix_mode,
        })
        # Engine scale state belongs to the video-lipsync operator; Video MCP reads no Deployments.
        readiness = "operator_managed" if operator_forward.operator_url(operator_forward.LIPSYNC) else "wake_on_task"
        return _result({
            **request,
            "business_type": "video_lipsync",
            "model_id": "latentsync-1.6",
            "backend": "latentsync_1_6",
            "readiness": readiness,
            "status": "validated",
            "gpu_verified": False,
        })
    if route == "character_swap" or mode == "character_swap" or character_image_artifact_id is not None:
        from .character_swap import prepare_request
        authorize(executor.client, project_id)
        if not source_artifact_id or not character_image_artifact_id:
            raise ValueError("source video and character image are required")
        request = prepare_request(executor.artifacts, project_id, source_artifact_id, {
            "character_image_artifact_id": character_image_artifact_id, "prompt": prompt,
            "character_lora_version": character_lora_version, "turbo_variant": turbo_variant,
            "lora_strength": lora_strength, "resolution_preset": resolution_preset,
            "seed": 7 if seed is None else seed})
        capability = executor.delivery.character_swap_capability(
            character_lora_version=request["character_lora_version"], turbo_variant=request["turbo_variant"])
        if capability["readiness"] not in {"ready", "scaled_to_zero"}:
            raise ValueError(capability["reason"])
        return _result({**request, **capability, "status": "validated", "gpu_verified": False})
    if source_artifact_id is not None or route == "regenerate_2k":
        if source_artifact_id is None:
            raise ValueError("source_artifact_id is required")
        return _result(executor.processing["regenerate_2k"].preflight(
            project_id=project_id,
            source_artifact_id=source_artifact_id,
            profile=profile,
            grid_mode=grid_mode,
            prompt=prompt if prompt != "" else None,
            seed=seed,
            postprocess=postprocess,
        ))
    references = {} if references is None else references
    selected = explicit_route_for_model(route, model) or executor.runtime_route
    from .singularity import check_audio_guidance, runtime_supports_timeline, check_image_guidance, runtime_supports_first_frame
    check_audio_guidance(audio_guidance, executor._service_for_route(selected))
    check_image_guidance(image_guidance, executor._service_for_route(selected))
    from .image_guides import check_route as check_image_guides, runtime_supports as supports_image_guides
    check_image_guides(image_guides, executor._service_for_route(selected), image_guidance)
    norm_post = normalize_postprocess(postprocess, selected)
    if selected == "apimart":
        if any(val is not None for val in (quality_profile, upscale, audio_guidance, image_guidance,
                                            image_guides, postprocess, seed)):
            raise ValueError("unsupported_parameter")
        return _result(executor.apimart.orders.preflight(
            project_id=project_id, model=model, prompt=prompt, mode=mode, duration_seconds=duration_seconds,
            aspect_ratio=aspect_ratio, resolution=resolution, references=references, workflow_params=workflow_params,
            channel_account_id=channel_account_id))
    if selected not in {"comfyui", "jimeng"} and workflow_params is not None:
        raise ValueError("unsupported_parameter")
    if selected != "google-flow" and upscale is not None:
        raise ValueError("unsupported_upscale")
    if selected not in {'fal', 'grok', 'google', 'google-flow', 'jimeng'} and channel_account_id is not None:
        raise ValueError('channel_account_not_supported')
    if selected == "jimeng":
        return _result(executor.jimeng.preflight(
            project_id=require_project_id(project_id),
            prompt=prompt,
            model=model,
            duration_seconds=duration_seconds,
            aspect_ratio=aspect_ratio,
            references=references,
            mode=mode,
            resolution=resolution,
            quality_profile=quality_profile,
            workflow_params=workflow_params,
        ))
    if selected == "comfyui":
        return _result(executor.comfyui.preflight(
            project_id=require_project_id(project_id),
            prompt=prompt,
            model=model,
            duration_seconds=duration_seconds,
            aspect_ratio=aspect_ratio,
            references=references,
            mode=mode,
            resolution=resolution,
            quality_profile=quality_profile,
            workflow_params=workflow_params,
        ))
    if selected == "google-flow":
        return _result(executor.google_flow.preflight(project_id=require_project_id(project_id),
            prompt=prompt, model=model, duration_seconds=duration_seconds, aspect_ratio=aspect_ratio,
            references=references, mode=mode, resolution=resolution, quality_profile=quality_profile,
            channel_account_id=channel_account_id, upscale=upscale))
    if selected == "higgsfield":
        executor.higgsfield.authorize(project_id)
        request, digest = executor.higgsfield.normalize(project_id=require_project_id(project_id),
            prompt=prompt, model=model, duration_seconds=duration_seconds, aspect_ratio=aspect_ratio,
            references=references, mode=mode, resolution=resolution, quality_profile=quality_profile)
        executor.require_channel('higgsfield', request['model'])
        return _result({"status": "validated", "generation_verified": False, "input_digest": digest,
            "resolved_output": {k: request[k] for k in ("model", "mode", "resolution", "duration_seconds", "aspect_ratio")},
            "reference_mapping": request["references"]})
    from .cloud_inputs import channel_admission
    if selected == "grok":
        request, digest = executor.grok.normalize(project_id=require_project_id(project_id),
            prompt=prompt, model=model, duration_seconds=duration_seconds, aspect_ratio=aspect_ratio,
            references=references, mode=mode, resolution=resolution, quality_profile=quality_profile)
        return _result({"status": "validated", "generation_verified": False, "input_digest": digest,
            "resolved_output": {k: request[k] for k in ("mode", "resolution", "duration_seconds", "aspect_ratio")},
            "reference_mapping": request["references"],
            **channel_admission(executor.grok.preflight(request, channel_account_id=channel_account_id))})
    if selected == "google":
        request, digest = executor.google.normalize(project_id=require_project_id(project_id),
            prompt=prompt, model=model, duration_seconds=duration_seconds, aspect_ratio=aspect_ratio,
            references=references, mode=mode, resolution=resolution, quality_profile=quality_profile)
        return _result({"status": "validated", "generation_verified": False, "input_digest": digest,
            "resolved_output": {k: request[k] for k in ("model", "mode", "resolution", "duration_seconds", "aspect_ratio")},
            "reference_mapping": request["references"],
            **channel_admission(executor.google.preflight(request, channel_account_id=channel_account_id))})
    if selected == 'fal':
        return _result(executor.fal.preflight(project_id=require_project_id(project_id), prompt=prompt,
            model=model, duration_seconds=duration_seconds, aspect_ratio=aspect_ratio, references=references,
            mode=mode, resolution=resolution, quality_profile=quality_profile,
            channel_account_id=channel_account_id))
    if selected not in {"h3-fasth3", "h3-singularity"}:
        raise ValueError("video.preflight currently supports h3-fasth3 and h3-singularity")
    if mode not in {None, "reference_to_video"} or resolution is not None:
        raise ValueError("unsupported_parameter")
    operator_managed = bool(operator_forward.operator_url(operator_forward.ENGINE_CLUSTER))
    runtime_admission = {}
    if operator_managed:
        authorize(executor.client, project_id)
        if audio_guidance is not None:
            raise ValueError("capability_not_supported")
    expected_profile = route_quality_profile(selected)
    effective_profile = quality_profile if quality_profile is not None else expected_profile
    request, digest = executor._normalize(require_project_id(project_id), model or "minimax-h3-ref2va", prompt,
        duration_seconds, aspect_ratio or "16:9", references, selected, effective_profile, audio_guidance, image_guidance,
        image_guides=image_guides)
    if operator_managed:
        runtime_admission = operator_forward.h3_preflight_admission(project_id=project_id, route=selected)
        if "error" in runtime_admission:
            result = _result(runtime_admission)
            result.is_error = True
            return result
    else:
        url, headers, _, _ = executor.runtime(selected)
        try:
            response = executor.client.get(f"{url}/health", headers=headers, timeout=10)
            if response.status_code != 200:
                raise ValueError("runtime_not_ready")
            health = response.json()
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise ValueError("runtime_not_ready") from exc
        if not isinstance(health, dict) or health.get("ready") is not True:
            raise ValueError("runtime_not_ready")
        if "default_quality_profile" in health and health.get("default_quality_profile") != expected_profile:
            raise ValueError("runtime_not_ready")
        caps = health.get("capabilities") or {}
        if isinstance(caps.get("quality_profiles"), list) and effective_profile not in caps["quality_profiles"]:
            raise ValueError("quality_profile_not_available")
        if audio_guidance == "timeline" and not runtime_supports_timeline(health):
            raise ValueError("timeline_audio_not_supported_or_not_ready")
        if image_guidance == "first_frame" and not runtime_supports_first_frame(health):
            raise ValueError("first_frame_not_supported_or_not_ready")
        if image_guides is not None and not supports_image_guides(health):
            raise ValueError("image_guides_not_supported_or_not_ready")
    if norm_post is not None:
        authorize(executor.client, project_id)
    request, digest = executor.delivery.prepare(request, digest, postprocess, check=not operator_managed)
    delivery_output = None
    if norm_post is not None:
        delivery_output = dict(request["resolved_output"])
        if "regenerate_2k" in norm_post:
            g_mode = norm_post["regenerate_2k"]["grid_mode"]
            geo = resolve_2k_target_geometry(
                int(delivery_output["width"]),
                int(delivery_output["height"]),
                g_mode,
            )
            delivery_output.update(
                {
                    "width": geo["target_w"],
                    "height": geo["target_h"],
                    "grid_mode": g_mode,
                    "levels": geo["levels"],
                }
            )
        if "interpolate" in norm_post:
            delivery_output.update({"fps": 48, "frames": int(delivery_output["frames"]) * 2})
    return _result({"status": "validated", "gpu_verified": False, "input_digest": digest,
                    **runtime_admission,
                    "delivery_output": delivery_output, "postprocess": norm_post,
                    "resolved_output": request["resolved_output"], "reference_mapping": request["reference_mapping"],
                    "reference_media": request["reference_media"], "prompt": request["prompt"],
                    **({"image_guidance": request["image_guidance"]} if "image_guidance" in request else {}),
                    **({"image_guides": request["image_guides"]} if "image_guides" in request else {}),
                    **({"audio_guidance": request["audio_guidance"], "timeline_audio": request.get("timeline_audio")}
                       if "audio_guidance" in request else {})})


# Publish the registered parameter schemas instead of maintaining a second
# copy for Studio discovery. MCP is pinned; parity is checked in local tests.
for _name in (
    "video.preflight", "video.motion_transfer", "video.motion_transfer.preview",
):
    _tool = mcp._tool_manager.get_tool(_name)
    VIDEO_TOOLS_SCHEMA.append({"name": _name, "description": _tool.description, "inputSchema": _tool.parameters})


def artifact_import(project_id: str, source_url: str, filename: str, expected_sha256: str) -> types.CallToolResult:
    record = executor.import_asset(project_id=project_id, source_url=source_url, filename=filename, expected_sha256=expected_sha256)
    return _result({"status": "completed", "project_id": project_id, "artifact": record.model_dump(),
                    "download_path": artifacts.download_path(record.artifact_id)})


@mcp.tool(name="video.prepare_first_frame")
@tool_errors
def video_prepare_first_frame(project_id: str, artifact_id: str, source_sha256: str,
                              route: Literal["h3-singularity"], model: Literal["minimax-h3-ref2va"],
                              quality_profile: Literal["du-0"], aspect_ratio: str, duration_seconds: StrictInt,
                              fit: Literal["auto", "center_crop", "pad"] = "auto",
                              plan_digest: str = "", decision_ref: str = "") -> types.CallToolResult:
    """Prepare a pinned H3 first frame, never a video. Auto reuses or proportionally resizes.
    On decision_required review pixel margins, then supply fit, plan_digest and the recorded decision ID.
    Recheck composition and preflight the returned artifact_id as first_frame before submitting."""
    from .first_frame import prepare
    return _result(prepare(executor, _active_ratings(), project_id=project_id, artifact_id=artifact_id,
                           source_sha256=source_sha256, route=route, model=model, quality_profile=quality_profile,
                           aspect_ratio=aspect_ratio, duration_seconds=duration_seconds, fit=fit,
                           plan_digest=plan_digest, decision_ref=decision_ref))


@mcp.tool(name="video.inspect_result")
@tool_errors
def video_inspect_result(project_id: str, task_id: str, artifact_id: str) -> types.CallToolResult:
    """Decode one fixed H3 result on demand. Technical evidence only. No generation, listening,
    attachment, selection or creative approval. Use video.status for polling."""
    from .result_inspection import inspect
    return _result(inspect(executor, _is_task_nsfw, project_id, task_id, artifact_id))


@mcp.tool(name="video.archive_candidate")
@tool_errors
def video_archive_candidate(project_id: str, expected_revision_id: str, operation_id: str, task_id: str,
                            expected_sha256: str,
                            direction: Literal["promo", "advertisement", "brand_film", "music_video"]) -> types.CallToolResult:
    """Explicitly archive one verified H3 result in its original, unstructured creative video project.
    Requires write access, UUIDv7 operation_id and confirmed direction. Never selects, approves or regenerates.
    If the response is lost use project.commit_status with operation_id as commit_id before retrying."""
    from .video_candidate import collect
    return _result(collect(executor, project_id, expected_revision_id, operation_id, task_id,
                           expected_sha256, direction, _is_task_nsfw))


@mcp.tool(name="video.production_shoot")
@tool_errors
def video_production_shoot(project_id: str, attempt: str, input_digest: str, action: str,
                           preflight_digest: str = "") -> types.CallToolResult:
    """Use the current approved project.production_apply attempt (fixed_frame_v1). Preflight does not submit.
    Query video.budget for this tool with action=submit. A free preflight does not price the shot.
    Report unknown costs and confirm the user's approval covers submission. Submit once with the exact
    preflight_digest for automatic project collection. Check status on the original attempt without
    starting work. No prompts or alternate models are accepted."""
    from .film import start
    return _result(start(executor, video_preflight, project_id, attempt, input_digest, action, preflight_digest))


def _shot_plan(shot_yaml, bindings, crew_yaml, preview_digest=None):
    from .channel_errors import ChannelError
    from .crew_shot import ShotMismatch
    from .h3_shot import compile_shot
    from .shot_preflight import verify_delivery
    try:
        plan = compile_shot(shot_yaml, bindings, crew_yaml)
        verify_delivery(shot_yaml, bindings, crew_yaml, plan)
    except ShotMismatch as exc:
        raise ChannelError("shot_crew_mismatch", source="video", accepted=False,
                           message=f"Check the shot against the original handoff at {exc}.") from exc
    if preview_digest is not None:
        if plan["digest"] != preview_digest:
            raise ValueError("shot_preview_changed")
        if plan["unbound_assets"]:
            raise ValueError("shot_unbound_assets")
        if plan.get("handoff", {}).get("blockers"):
            raise ValueError("shot_crew_blocked")
    return plan


@mcp.tool(name="video.shot_preview")
@tool_errors
def video_shot_preview(shot_yaml: str, bindings: dict[str, str] | None = None,
                       crew_yaml: str | None = None) -> types.CallToolResult:
    """Offline FastH3 preview. Bind asset names to fixed vfa1_ image IDs.
    With vf.shot.draft/1 or {draft, returns} in crew_yaml, supply only
    generation in shot_yaml or an exact complete projection. Review assembled_shot_yaml,
    handoff.blockers, request and digest. No provider call or GPU allocation."""
    return _result(_shot_plan(shot_yaml, bindings, crew_yaml))


@mcp.tool(name="video.shot_generate")
@tool_errors
def video_shot_generate(project_id: str, idempotency_key: str, shot_yaml: str,
                        preview_digest: str, bindings: dict[str, str] | None = None,
                        crew_yaml: str | None = None) -> types.CallToolResult:
    """Submit the exact FastH3 preview with fixed vfa1_ image IDs.
    Reuse the original crew_yaml when supplied,
    identical generation settings, bindings and preview digest. Resolve all blockers first."""
    if not preview_digest:
        raise ValueError("shot_preview_changed")
    plan = _shot_plan(shot_yaml, bindings, crew_yaml, preview_digest)
    # The preview binds public versions. The engine verifies the ordered
    # private references it actually receives, after project authorization.
    from .reference_inputs import bind
    from .shot_preflight import delivery_digest
    project_id = require_project_id(project_id)
    request = {"postprocess": None, **plan["request"]}
    bound, _ = bind(executor, authorize, dict(request, project_id=project_id))
    request["references"] = bound["references"]
    if crew_yaml is not None or "image_guides" in request:
        request["shot_delivery_sha256"] = delivery_digest(request)
    answer = _forward_h3_generation("video.generate", project_id=project_id,
                                    idempotency_key=idempotency_key, **request)
    if answer is None:
        raise ValueError("shot_operator_unavailable")
    if answer.is_error:
        return answer
    return _result({**_task_summary(answer.structured_content), "shot_id": plan["shot_id"],
                    "preview_digest": preview_digest, "deferred_second_pass": plan["deferred_second_pass"]})


def _h3_start_receipt(record):
    if record.service != "h3-singularity" or record.request.get("image_guidance") != "first_frame":
        return {}
    return {"project_id": record.project_id, "request_id": record.idempotency_key,
            "route": record.service, "image_guidance": record.request["image_guidance"],
            "reference_mapping": record.request.get("reference_mapping")}


@mcp.tool(name="video.create")
@tool_errors
def video_create(prompt: str,
                 project_id: str,
                 idempotency_key: str,
                 model: str | None = None,
                 duration_seconds: int = 5,
                 aspect_ratio: str | None = None,
                 references: dict[str, list[dict[str, str]]] | None = None,
                 route: str | None = None,
                 quality_profile: str | None = None, mode: str | None = None,
                  resolution: str | None = None, postprocess: dict | None = None, title: object = None,
                  channel_account_id: str | None = None,
                  audio_guidance: str | None = None,
                  image_guidance: Annotated[str | None, Field(default=None, description=IMAGE_GUIDANCE_DESCRIPTION)] = None,
                  image_guides: Annotated[list[dict[str, object]] | None, Field(default=None, description=IMAGE_GUIDES_DESCRIPTION, json_schema_extra=IMAGE_GUIDES_SCHEMA)] = None,
                  workflow_params: dict[str, object] | None = None,
                  upscale: str | None = None) -> types.CallToolResult:
    """Create an asynchronous video generation task.

    Use fixed vfa1_ IDs in references.images. A first_frame can stand alone. Add last_frame only for an end frame.
    """
    forwarded = _forward_h3_generation("video.create", model=model, route=route, project_id=project_id, idempotency_key=idempotency_key,
                                       prompt=prompt, duration_seconds=duration_seconds, aspect_ratio=aspect_ratio,
                                       references=references, quality_profile=quality_profile, postprocess=postprocess,
                                       image_guidance=image_guidance, image_guides=image_guides,
                                       audio_guidance=audio_guidance)
    if forwarded is not None:
        return forwarded
    record, naming = titles.create(executor, title=title, project_id=project_id, idempotency_key=idempotency_key, model=model,
                               prompt=prompt, duration_seconds=duration_seconds,
                               aspect_ratio=aspect_ratio, references=references or {}, route=route,
                               quality_profile=quality_profile, mode=mode, resolution=resolution, postprocess=postprocess,
                               channel_account_id=channel_account_id,
                               audio_guidance=audio_guidance, image_guidance=image_guidance,
                               image_guides=image_guides,
                               workflow_params=workflow_params, upscale=upscale)
    from .generation_orders import receipt
    return _result({**naming, **receipt(record), "task_id": record.video_task_id, "video_task_id": record.video_task_id,
                    "status": record.status, "created_at": record.created_at, "error": record.error, "delivery": record.delivery,
                    "resolved_output": record.request.get("resolved_output"),
                    "reference_mapping": record.request.get("reference_mapping"), **_h3_start_receipt(record)})


@mcp.tool(name="video.generate")
@tool_errors
def video_generate(project_id: str, idempotency_key: str, model: str, prompt: str,
                   duration_seconds: int, aspect_ratio: str,
                   references: dict[str, list[dict[str, str]]], route: str,
                   quality_profile: str | None = None, mode: str | None = None,
                  resolution: str | None = None, postprocess: dict | None = None, title: object = None,
                  channel_account_id: str | None = None,
                  audio_guidance: str | None = None,
                  image_guidance: Annotated[str | None, Field(default=None, description=IMAGE_GUIDANCE_DESCRIPTION)] = None,
                  image_guides: Annotated[list[dict[str, object]] | None, Field(default=None, description=IMAGE_GUIDES_DESCRIPTION, json_schema_extra=IMAGE_GUIDES_SCHEMA)] = None,
                  workflow_params: dict[str, object] | None = None,
                  upscale: str | None = None) -> types.CallToolResult:
    """Generate with a business model and an explicitly selected runtime route.

    Use fixed vfa1_ IDs in references.images. A first_frame can stand alone. Add last_frame only for an end frame.


    `route` selects a configured channel such as h3-sol, h3-vdn, or fal.
    The fal and self-hosted H3 channels use `model=minimax-h3-ref2va`.
    References must be registered project artifacts.
    Routes never fall back; retain the returned task id.
    """
    forwarded = _forward_h3_generation("video.generate", model=model, route=route, project_id=project_id, idempotency_key=idempotency_key,
                                       prompt=prompt, duration_seconds=duration_seconds, aspect_ratio=aspect_ratio,
                                       references=references, quality_profile=quality_profile, postprocess=postprocess,
                                       image_guidance=image_guidance, image_guides=image_guides,
                                       audio_guidance=audio_guidance)
    if forwarded is not None:
        return forwarded
    record, naming = titles.create(executor, title=title, project_id=project_id, idempotency_key=idempotency_key, model=model,
                               prompt=prompt, duration_seconds=duration_seconds,
                               aspect_ratio=aspect_ratio, references=references, route=route,
                               quality_profile=quality_profile, mode=mode, resolution=resolution, postprocess=postprocess,
                               channel_account_id=channel_account_id,
                               audio_guidance=audio_guidance, image_guidance=image_guidance,
                               image_guides=image_guides,
                               workflow_params=workflow_params, upscale=upscale)
    from .generation_orders import receipt
    return _result({**naming, **receipt(record), "task_id": record.video_task_id, "video_task_id": record.video_task_id,
                    "status": record.status, "created_at": record.created_at, "error": record.error, "delivery": record.delivery,
                    **_h3_start_receipt(record)})


@mcp.tool(name="video.cancel")
@tool_errors
def video_cancel(video_task_id: str = "", task_id: str = "") -> types.CallToolResult:
    """Cancel an in-flight asynchronous video generation task."""
    tid = video_task_id or task_id
    if not tid:
        return _result({"error": "task_id is required"})
    if (forwarded := _operator_task(tid, action="cancel")) is not None:
        return forwarded
    t_store = _active_tasks()
    existing = t_store.get(tid)
    _check_task_access(existing, write=True)
    if _is_task_nsfw(existing):
        raise TaskNotFound(f"NOT_FOUND: {tid}")
    if muse.owns_task(existing):
        reply = _result(muse.unavailable())
        reply.is_error = True
        return reply
    if getattr(existing, "order_id", None) and existing.service in {"google", "grok", "fal", "apimart"}:
        from .native_orders import check_actor
        check_actor(executor, existing, write=True)
    if existing.service == "comfyui":
        executor.comfyui.authorize_record(existing, require_write=True)
    if existing.service == "google-flow":
        executor.google_flow.authorize_record(existing)
    if existing.service == "higgsfield":
        executor.higgsfield.authorize_record(existing)
    if existing.service == "jimeng":
        executor.jimeng.authorize_record(existing)
    if existing.service == "fal":
        executor.fal.authorize_record(existing)
    if existing.service in {"google", "grok"}:
        authorize(executor.client, existing.project_id)
    if existing.service == "lipsync" and t_store is executor.tasks:
        authorize(executor.client, existing.project_id)
        record = executor.processing["lipsync"].cancel(tid)
    else:
        record = executor.cancel_generation(existing) if t_store is executor.tasks else existing
    from .generation_orders import receipt
    remote = record.service in {"higgsfield", "google-flow", "fal", "grok", "google", "apimart", "jimeng"}
    confirmed = record.status == "cancelled" or (
        (record.provider_state or {}).get("channel_lifecycle", {}).get("cancellation") == "confirmed")
    cancellation = ("confirmed" if confirmed else "unsupported" if remote else
                    "already_finished" if record.status in {"succeeded", "failed"} else "requested")
    return _result({
        **receipt(record), "cancellation": cancellation,
        **titles.project(t_store, record),
        "task_id": record.video_task_id,
        "video_task_id": record.video_task_id,
        "status": record.status,
        "stage": record.runtime_stage,
        "cancel_pending": record.runtime_stage == "canceling",
        "service": record.service,
        "runtime_route": record.runtime_route,
        "error": record.error,
    })


def _history_images(task, payload, mapping):
    from .reference_inputs import history_images
    if (not mapping or payload.get("error") or payload.get("task_id") != task
            or payload.get("video_task_id", task) != task):
        return {}
    images = history_images(executor.imports, payload.get("project_id"), mapping)
    return {"reference_mapping": images} if images else {}


def _muse_phase(value):
    return value if value in (
        "muse_queued", "muse_acceptance_unknown", "muse_running", "muse_collecting",
        "muse_collection_failed", "muse_awaiting_collection", "muse_awaiting_import",
        "muse_failed", "muse_cancelled", "muse_registered",
    ) else None


@mcp.tool(name="video.status")
@tool_errors
def video_status(video_task_id: str = "", task_id: str = "", project_id: str | None = None,
                 idempotency_key: str | None = None) -> types.CallToolResult:
    if project_id is not None or idempotency_key is not None:
        key = idempotency_key
        if (task_id or video_task_id or not project_id or project_id != require_project_id(project_id)
                or not key or key != key.strip() or len(key) > 128):
            raise ValueError("invalid_submission_lookup")
        actor = authorize(executor.client, project_id, require_write=False)
        try:
            local = _active_tasks().find_idempotency(project_id, key, unique=True)
        except (OSError, ValueError) as exc:
            # An unreadable or ambiguous ledger cannot prove absence.
            raise RuntimeError("submission_lookup_unavailable") from exc
        remote = None if local and muse.owns_task(local) else operator_forward.lookup_h3(project_id, key)
        if remote and local is None:
            return _result(remote)
        if (not local or not local.authority or local.project_id != project_id
                or local.idempotency_key != key or _is_task_nsfw(local)
                or any(not actor.get(k) or local.authority.get(k) != actor[k] for k in ("user_id", "organization_id"))):
            raise TaskNotFound("submission_not_found")
        if remote:
            # Both sources matched. Neither ID can safely resume this submission.
            raise RuntimeError("submission_lookup_unavailable")
        return _result({"task_id": local.video_task_id, "video_task_id": local.video_task_id,
                        "project_id": project_id, "idempotency_key": key, "status": local.status,
                        **({"stage": _muse_phase(local.runtime_stage)} if muse.owns_task(local) else {})})
    if video_task_id and task_id and video_task_id != task_id:
        raise ValueError("invalid_request")
    tid = video_task_id or task_id
    if not tid:
        return _result({"error": "task_id is required"})
    if (forwarded := _operator_task(tid)) is not None:
        data = dict(forwarded.structured_content or {})
        mapping = data.pop("reference_mapping", None)
        return _result({**data, **_history_images(tid, data, mapping)})
    t_store = _active_tasks()
    existing = t_store.get(tid)
    _check_task_access(existing)
    if _is_task_nsfw(existing):
        raise TaskNotFound(f"NOT_FOUND: {tid}")
    if muse.owns_task(existing):
        return _result(dict(task_id=tid, video_task_id=tid, project_id=existing.project_id,
                            status=existing.status, service="muse", stage=_muse_phase(existing.runtime_stage)))
    if getattr(existing, "order_id", None) and existing.service in {"google", "grok", "fal", "apimart"}:
        from .native_orders import check_actor
        check_actor(executor, existing, write=False)
    if existing.service == 'comfyui':
        executor.comfyui.authorize_record(existing, require_write=False)
    if existing.service == 'google-flow':
        executor.google_flow.authorize_record(existing)
    if existing.service == 'higgsfield':
        executor.higgsfield.authorize_record(existing)
    if existing.service == 'jimeng':
        executor.jimeng.authorize_record(existing)
    if existing.service == 'fal':
        executor.fal.authorize_record(existing)
    if existing.service in {'interpolate', 'regenerate_2k', 'character_swap', 'lipsync'} or existing.request.get('postprocess'):
        authorize(executor.client, existing.project_id)
    record = executor.status(tid) if t_store is executor.tasks else existing
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {tid}")
    gpu_queue = public_gpu_queue(record)
    admission_reconciliation = public_admission_reconciliation(record)
    from .generation_orders import receipt
    mapping = record.request.get("reference_mapping")
    refs = record.request.get("references")
    if mapping is None and isinstance(refs, dict) and isinstance(refs.get("images"), list):
        mapping = [dict(role="images", artifact_id=item.get("artifact_id")) if isinstance(item, dict) else None
                   for item in refs["images"]]
    identity = dict(task_id=record.video_task_id, video_task_id=record.video_task_id, project_id=record.project_id)
    return _result({**receipt(record), **titles.project(t_store, record), **identity, "status": record.status,
                    **_history_images(tid, identity, mapping),
                    "created_at": record.created_at, "updated_at": record.updated_at, "error": record.error,
                    "timing": record.timing, "runtime_metrics": record.runtime_metrics, "delivery": record.delivery,
                    "collection": public_collection(record),
                    "service": record.service, "runtime_route": record.runtime_route,
                    "execution_instance_id": record.execution_instance_id, "stage": record.runtime_stage,
                    "needs_attention": record.runtime_stage in {"submission_unknown", "canceling"} or (record.status == "queued" and bool(record.error)),
                    "progress": (record.provider_state or {}).get("progress"),
                    **({"gpu_queue": gpu_queue} if gpu_queue is not None else {}),
                    **({"admission_reconciliation": admission_reconciliation} if admission_reconciliation is not None else {})})


@mcp.tool(name="video.result")
@tool_errors
def video_result(video_task_id: str = "", task_id: str = "", execution_proof_only: bool = False) -> types.CallToolResult:
    """Read the verified final version of one task. Files are collected through Artifact."""
    if video_task_id and task_id and video_task_id != task_id:
        raise ValueError("invalid_request")
    tid = video_task_id or task_id
    if not tid:
        return _result({"error": "task_id is required"})
    if execution_proof_only:
        if operator_forward.operator_for_task(tid):
            raise ValueError("unsupported_result_mode")
    elif any(p.fullmatch(tid) for p in (h3_history._ID, h3_history.LIP_ID, motion_fixed.ID, motion_fixed.SWAP_ID)):
        import sqlite3
        import subprocess
        from .film_archive import h3_result
        try:
            return _result(h3_result(executor, tid, _is_task_nsfw))
        except (sqlite3.Error, OSError, subprocess.SubprocessError, KeyError) as exc:
            raise ValueError("result_not_ready") from exc
    elif (forwarded := _operator_task(tid, "result")) is not None:
        data = forwarded.structured_content or {}
        if data.get("task_id") != tid or data.get("status") in ("completed", "succeeded"):
            raise ValueError("result_not_ready")
        return _result(dict(task_id=tid, video_task_id=tid, status=data.get("status")))
    t_store = _active_tasks()
    a_store = _active_artifacts()
    existing = t_store.get(tid)
    _check_task_access(existing)
    if _is_task_nsfw(existing):
        raise TaskNotFound(f"NOT_FOUND: {tid}")
    if muse.owns_task(existing):
        if not execution_proof_only and existing.runtime_stage == "muse_registered":
            try:
                result = muse.registered_result(existing)
            except (KeyError, ValueError, OSError, httpx.HTTPError):
                raise TaskNotFound("output_not_found") from None
            latest = t_store.get(tid)
            _check_task_access(latest)
            if latest != existing or _is_task_nsfw(latest):
                raise TaskNotFound("output_not_found")
            return _result(result)
        reply = _result(muse.unavailable())
        reply.is_error = True
        return reply
    if getattr(existing, "order_id", None) and existing.service in {"google", "grok", "fal", "apimart"}:
        from .native_orders import check_actor
        check_actor(executor, existing, write=False)
    if execution_proof_only:
        from .execution_proof import proof
        actor = authorize(executor.client, existing.project_id, require_write=False)
        if existing.authority and existing.authority.get('organization_id') != actor['organization_id']:
            raise PermissionError('execution_proof_access_denied')
        if getattr(existing, "order_id", None):
            from .native_orders import order_adapter
            order_adapter(executor, existing).authorize_record(existing)
            if (existing.service not in {"google-flow", "higgsfield"} or existing.status != "succeeded" or
                    (existing.service == "higgsfield" and existing.request.get("model") != "seedance_2_5")):
                return _result({"execution_proof": {"order_id": existing.order_id, "task_id": tid,
                    "input_digest": existing.input_digest, "status": existing.status,
                    "sha256": (existing.media or {}).get("sha256")}})
        return _result({'execution_proof': proof(existing, a_store)})
    if existing.service == "sr":
        return _result(sr_fixed.result(executor, tid, _is_task_nsfw))
    if existing.service == "h3-latent-upscale":
        return video_h3_latent_result(tid)
    if getattr(existing, "order_id", None) and (existing.provider_state or {}).get("content_ref"):
        from .native_orders import fixed_result
        return _result(fixed_result(executor, existing))
    if existing.service == 'comfyui':
        executor.comfyui.authorize_record(existing, require_write=False)
    if existing.service == 'google-flow':
        executor.google_flow.authorize_record(existing)
    if existing.service == 'higgsfield':
        executor.higgsfield.authorize_record(existing)
    if existing.service == 'jimeng':
        executor.jimeng.authorize_record(existing)
    if existing.service == 'fal':
        executor.fal.authorize_record(existing)
    if existing.service in {'interpolate', 'regenerate_2k', 'character_swap', 'lipsync'} or existing.request.get('postprocess'):
        authorize(executor.client, existing.project_id)
    if t_store is executor.tasks:
        record = executor.result(tid)
    else:
        if existing.status not in {"succeeded", "completed"}:
            raise ExecutionError(f"task_not_completed:{existing.status}")
        record = existing
    if _is_task_nsfw(record):
        raise TaskNotFound(f"NOT_FOUND: {tid}")
    if record.service == 'jimeng':
        from .film_archive import jimeng_result
        return _result(jimeng_result(executor, tid, _is_task_nsfw))
    if record.service == 'comfyui':
        return _result(executor.comfyui.public_result(record))
    if getattr(record, "order_id", None) and (record.provider_state or {}).get("content_ref"):
        from .native_orders import fixed_result
        return _result(fixed_result(executor, record))
    raise ValueError("result_not_ready")


@mcp.tool(name="video.list")
def video_list(
    project_id: str | None = None,
    service: str | None = None,
    route: str | None = None,
    status: str | None = None,
    limit: int = 50,
    offset: int = 0,
    view: Literal["tasks", "orders"] = "tasks",
    order_filter: Literal["collection_failed", "mismatch", "partial"] | None = None,
) -> types.CallToolResult:
    """List visible tasks or generation orders. Apply order filters before pagination."""
    if (view not in {"tasks", "orders"} or limit < 1 or offset < 0 or
            order_filter not in {None, "collection_failed", "mismatch", "partial"} or
            (order_filter and view != "orders")):
        raise ValueError("invalid_list_parameters")
    t_store = _active_tasks()
    r_store = _active_ratings()
    _require_history_identity()
    if project_id and _project_auth_enabled():
        authorize(executor.client, project_id, require_write=False)
    candidates, _ = t_store.list_tasks(project_id=project_id, service=service, route=route,
        status=status, limit=None, offset=0, include_nsfw=False, ratings_store=r_store)
    if (view == "tasks" and service in {None, "h3-fasth3", "h3-singularity"}
            and route in {None, "h3-fasth3", "h3-singularity"}):
        candidates = h3_history.merge(candidates, project_id, read_client=executor.client)
        candidates = [item for item in candidates if not item.video_task_id.startswith("vec-") or (
            (not status or status == item.status) and (not service or service == item.service)
            and (not route or route == item.runtime_route) and not t_store.is_record_nsfw(item, r_store))]
    actor = CALLER.get()
    projects = {}
    records = []
    for item in candidates:
        if actor is not None or item.authority or item.service in {"higgsfield", "google-flow"}:
            if not actor or not actor.get("user_id") or not actor.get("organization_id"):
                continue
            org = _record_organization_id(item)
            if (item.authority and item.authority.get("organization_id") != actor["organization_id"]
                    or org and org != actor["organization_id"]):
                continue
            if item.order_id and item.service in {"google", "grok", "fal", "apimart"} and (
                    not item.authority or item.authority.get("user_id") != actor["user_id"]):
                continue
            if item.service in {"higgsfield", "google-flow"}:
                adapter = executor.higgsfield if item.service == "higgsfield" else executor.google_flow
                try:
                    adapter.authorize_member()
                except PermissionError:
                    continue
                if not item.authority:
                    continue
            key = (item.project_id, item.service in {"higgsfield", "google-flow"})
            if key not in projects:
                try:
                    authorize(executor.client, item.project_id, require_write=key[1])
                    projects[key] = True
                except PermissionError:
                    projects[key] = False
            if not projects[key]:
                continue
        records.append(item)
    if view == "orders":
        from .generation_orders import list_orders
        rows = list_orders(records, order_filter)
        return _result({"orders": rows[offset:offset+limit], "total": len(rows), "limit": limit, "offset": offset})
    _ui_only = {"content_rating", "content_rating_detail", "can_clear_rating", "can_mark_rating"}
    tasks = [
        {
            **{k: v for k, v in public_task(r, t_store, r_store).items() if k not in _ui_only},
            "task_id": r.video_task_id,
        }
        for r in records
    ]
    if project_id and service in {None, "tela"} and route in {None, "tela"}:
        seen_ids = {item["task_id"] for item in tasks}
        tela_tasks = [
            item for item in operator_forward.list_tela_tasks(project_id=project_id, status=status)
            if item["task_id"] not in seen_ids
        ]
        if tela_tasks:
            tasks.extend(tela_tasks)
            tasks.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
    total = len(tasks)
    tasks = tasks[offset:offset+limit]
    return _result({
        "tasks": tasks,
        "total": total,
        "limit": limit,
        "offset": offset,
    })


@mcp.tool(name="video.rate_content")
def video_rate_content(
    version_id: str,
    rating: str,
    reason: str,
    rubric_version: str = "rubric v1.0",
    project_id: str | None = None,
) -> types.CallToolResult:
    """Record an add-only content rating (general | nsfw) for a generated video version."""
    resolved_vid, resolved_project_id, resolved_task_id = _resolve_rating_target(
        version_id, project_id=project_id
    )
    try:
        res = _active_ratings().rate_content(
            version_id=resolved_vid,
            project_id=resolved_project_id,
            task_id=resolved_task_id,
            rating=rating,
            reason=reason,
            rubric_version=rubric_version,
            rated_by="mcp:video.rate_content",
        )
    except ContentRatingError as e:
        raise ValueError(f"{e.code}: {e}") from e
    return _result(res)


@mcp.tool(name="video.depth")
def video_depth(source_artifact_id: str, project_id: str, idempotency_key: str = "",
                model: str = "video-depth-anything", output_format: str = "mp4") -> types.CallToolResult:
    import uuid
    actual_idem = idempotency_key or f"idem_{uuid.uuid4().hex[:12]}"
    forwarded = _operator_alias("video.depth", "depth", project_id, actual_idem, {
        "source_artifact_id": source_artifact_id, "output_format": output_format})
    if forwarded is not None:
        return _result(forwarded)
    record = executor.depth.generate(project_id=project_id, idempotency_key=actual_idem,
                                     source_artifact_id=source_artifact_id, model=model, output_format=output_format)
    res = executor.depth.public_status(record)
    res["task_id"] = record.video_task_id
    return _result({**res, **titles.project(executor.tasks, record)})


@mcp.tool(name="video.sr")
@tool_errors
def video_sr(source_artifact_id: str, target_width: int, target_height: int,
             project_id: str, idempotency_key: str = "",
             quality_mode: str = "standard", backend: str = "seedvr2", seed: int | None = None,
             reference_artifact_ids: list[str] | None = None,
             first_frame_artifact_id: str | None = None, prompt: str = "") -> types.CallToolResult:
    """Restore a fixed MP4. Use backend video-refvsr for 720x1280 to 1440x2560, up to four fixed reference images and an optional first frame. Supply a stable idempotency key for safe retries."""
    import uuid
    actual_idem = idempotency_key or f"idem_{uuid.uuid4().hex[:12]}"
    return video_sr_generate(project_id, actual_idem, source_artifact_id, target_width, target_height,
                             quality_mode, backend, seed, reference_artifact_ids, first_frame_artifact_id, prompt)


@mcp.tool(name="video.interpolate")
def video_interpolate(source_artifact_id: str, project_id: str, idempotency_key: str,
                      target_fps_num: int = 48, target_fps_den: int = 1,
                      backend: str = "rife") -> types.CallToolResult:
    authorize(executor.client, project_id)
    forwarded = _operator_alias("video.interpolate", "interpolate", project_id, idempotency_key, {
        "source_artifact_id": source_artifact_id, "target_fps_num": target_fps_num, "target_fps_den": target_fps_den})
    if forwarded is not None:
        return _result(forwarded)
    adapter = executor.processing["interpolate"]
    record = adapter.generate(project_id=project_id, idempotency_key=idempotency_key,
        source_artifact_id=source_artifact_id, target_fps_num=target_fps_num,
        target_fps_den=target_fps_den, backend=backend)
    res = adapter.public_status(record)
    res["task_id"] = record.video_task_id
    return _result({**res, **titles.project(executor.tasks, record)})


@mcp.tool(name="video.regenerate_2k")
@tool_errors
def video_regenerate_2k(
    project_id: str,
    idempotency_key: str,
    source_artifact_id: str,
    profile: str = "open_h3_2k_ic",
    grid_mode: str = "budget_1440p",
    prompt: str | None = None,
    seed: int = 7,
    title: str | None = None,
    postprocess: dict | None = None,
) -> types.CallToolResult:
    """Regenerate a 24 FPS H3 video into strict aspect-preserving 2K via Open-H3-Regenerate-2K-IC."""
    return _result(
        _submit_regenerate_2k(
            source_artifact_id=source_artifact_id,
            project_id=project_id,
            idempotency_key=idempotency_key,
            profile=profile,
            grid_mode=grid_mode,
            prompt=prompt,
            seed=seed,
            title=title,
            postprocess=postprocess,
        )
    )


@mcp.tool(name="video.title_update")
def video_title_update(video_task_id: str, title: str, expected_title_revision: StrictInt) -> types.CallToolResult:
    """Rename an authorized project task with optimistic concurrency; never resubmit generation."""
    try:
        naming = titles.rename(executor, video_task_id, title, expected_title_revision)
        return _result({'video_task_id': video_task_id, **naming})
    except titles.TitleConflict:
        return types.CallToolResult(isError=True, content=[types.TextContent(type='text', text='title_conflict: read the latest task before editing')])


for _name in ('video.prepare_first_frame', 'video.inspect_result',
              'video.archive_candidate', 'video.production_shoot', 'video.shot_preview', 'video.shot_generate',
              'video.generate', 'video.character_swap.preview',
              *(f'video.{service}.{action}' for service in ('depth', 'interpolate', 'regenerate_2k', 'character_swap', 'lipsync')
                for action in ('generate', 'status', 'result')),
              'video.title_update', 'video.list', 'video.rate_content', 'video.cancel',
              'video.sr.generate', 'video.sr.status', 'video.sr.result', 'video.sr.preview',
              'video.h3.latent.upscale.generate', 'video.h3.latent.upscale.status',
              'video.h3.latent.upscale.result', 'video.h3.latent.upscale.preview'):
    _registered_tool = mcp._tool_manager.get_tool(_name)
    VIDEO_TOOLS_SCHEMA.append({'name': _name, 'description': _registered_tool.description,
                               'inputSchema': _registered_tool.parameters})


for _entry in VIDEO_TOOLS_SCHEMA:
    if _entry['name'] in {'video.create', 'video.interpolate', 'video.depth', 'video.sr'}:
        _registered = mcp._tool_manager.get_tool(_entry['name'])
        _entry['inputSchema'] = _registered.parameters
        if _entry['name'] == 'video.sr':
            _entry['description'] = _registered.description


def transport_security_from_environment() -> TransportSecuritySettings:
    hosts = [x.strip() for x in os.environ.get("VIDEO_MCP_ALLOWED_HOSTS", "").split(",") if x.strip()]
    origins = [x.strip() for x in os.environ.get("VIDEO_MCP_ALLOWED_ORIGINS", "").split(",") if x.strip()]
    return TransportSecuritySettings(enable_dns_rebinding_protection=True,
                                     allowed_hosts=hosts or ["127.0.0.1:*", "localhost:*", "[::1]:*"],
                                     allowed_origins=origins or ["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"])


async def health(request: Request) -> JSONResponse:
    artifacts.ensure_ready(); tasks.ensure_ready(); ratings.ensure_ready()
    return JSONResponse({"status": "ok", "contract_version": "v1", "version": __version__,
                         "channels": {"higgsfield": executor.higgsfield.channel_health(), "google-flow": executor.google_flow.channel_health()}})


async def artifact_content(request: Request) -> Response:
    from .native_orders import private_execution_cache, private_order_output

    try:
        artifact_id = request.path_params["artifact_id"]
        a_store = _active_artifacts()
        t_store = _active_tasks()
        r_store = _active_ratings()
        record = a_store.get(artifact_id)
        if private_execution_cache(record.operation):
            raise ArtifactNotFound("private execution cache")
        scoped = _project_auth_enabled() and not request.url.path.startswith("/runtime-artifacts/")
        if scoped:
            try:
                _require_history_identity()
                await asyncio.to_thread(authorize, executor.client, record.project_id, require_write=False)
            except (PermissionError, ValueError):
                return JSONResponse({"code": "FORBIDDEN"}, status_code=403)
            except (ExecutionError, httpx.HTTPError):
                return JSONResponse({"code": "AUTHORITY_UNAVAILABLE"}, status_code=503)
        if record.operation.startswith("videoh3."):
            try:
                linked_task = await asyncio.to_thread(h3_history.output_owner, record, read_client=executor.client)
            except RuntimeError:
                return JSONResponse({"error": "history_unavailable"}, status_code=503)
            if linked_task is None:
                raise ArtifactNotFound("shot_not_found")
        else:
            linked_task = t_store.find_by_artifact_or_task(artifact_id)
        if private_order_output(linked_task, artifact_id):
            return JSONResponse({"error": "artifact_id_required"}, status_code=410,
                                headers={"Cache-Control": "no-store"})
        if not include_nsfw_from_headers(request.headers):
            if r_store.is_nsfw(artifact_id):
                return JSONResponse({"error": "artifact_not_found"}, status_code=404)
            if linked_task is not None and t_store.is_record_nsfw(linked_task, r_store):
                return JSONResponse({"error": "artifact_not_found"}, status_code=404)
        etag = f'"{record.sha256}"'
        cache_headers = {
            "Cache-Control": "private, no-store" if scoped else "private, max-age=2592000, immutable",
            "ETag": etag,
        }
        if _etag_matches(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers=cache_headers)
        return FileResponse(
            a_store.content_path(record),
            media_type=record.media_type,
            filename=record.filename,
            headers=cache_headers,
        )
    except (ValueError, ArtifactNotFound):
        return JSONResponse({"code": "ARTIFACT_NOT_FOUND", "error": "artifact_not_found"}, status_code=404)


async def internal_clear_rating(request: Request) -> JSONResponse:
    version_id = request.path_params["version_id"]
    actor_user_id = (
        request.headers.get("X-User-Id")
        or request.headers.get("X-VF-User-Id")
        or ""
    ).strip()
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not actor_user_id:
        actor_user_id = str(body.get("actor_user_id") or "").strip()
    note = str(body.get("note") or body.get("reason") or "manual_clear").strip()
    project_id = body.get("project_id")
    try:
        resolved_vid, resolved_project_id, resolved_task_id = _resolve_rating_target(
            version_id, project_id=project_id
        )
        res = _active_ratings().clear_rating(
            version_id=resolved_vid,
            project_id=resolved_project_id,
            task_id=resolved_task_id,
            actor_user_id=actor_user_id,
            note=note,
        )
        return JSONResponse(res)
    except TaskNotFound:
        return JSONResponse({"code": "NOT_FOUND", "error": "not_found"}, status_code=404)
    except ContentRatingError as e:
        return JSONResponse({"error": str(e), "code": e.code}, status_code=400)


async def internal_mark_rating(request: Request) -> JSONResponse:
    version_id = request.path_params["version_id"]
    actor_user_id = (
        request.headers.get("X-User-Id")
        or request.headers.get("X-VF-User-Id")
        or ""
    ).strip()
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not actor_user_id:
        actor_user_id = str(body.get("actor_user_id") or "").strip()
    reason = str(body.get("reason") or body.get("note") or "manual_mark_nsfw").strip()
    project_id = body.get("project_id")
    try:
        resolved_vid, resolved_project_id, resolved_task_id = _resolve_rating_target(
            version_id, project_id=project_id
        )
        res = _active_ratings().mark_rating(
            version_id=resolved_vid,
            project_id=resolved_project_id,
            task_id=resolved_task_id,
            actor_user_id=actor_user_id,
            reason=reason,
        )
        return JSONResponse(res)
    except TaskNotFound:
        return JSONResponse({"code": "NOT_FOUND", "error": "not_found"}, status_code=404)
    except ContentRatingError as e:
        return JSONResponse({"error": str(e), "code": e.code}, status_code=400)


def expected_video_bearer_tokens() -> list[str]:
    tokens: list[str] = []
    for env_key in ("STUDIO_APP_VIDEO_MCP_TOKEN", "VIDEO_MCP_BEARER_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val and val not in tokens:
            tokens.append(val)
    return tokens


async def internal_h3_archive(request: Request):
    from .film_archive import h3_result
    from .imports import SHA256
    import subprocess
    import sqlite3

    routes = {"/internal/h3/archive": ("VIDEO_H3_ARCHIVE_TOKEN", h3_history._ID),
              "/internal/lipsync/archive": ("VIDEO_LIPSYNC_ARCHIVE_TOKEN", h3_history.LIP_ID),
              "/internal/charswap/archive": ("VIDEO_CHARSWAP_ARCHIVE_TOKEN", motion_fixed.SWAP_ID),
              "/internal/motion/archive": ("VIDEO_MOTION_ARCHIVE_TOKEN", motion_fixed.ID)}
    env, pattern = routes[request.url.path]
    paired = pattern in (motion_fixed.ID, motion_fixed.SWAP_ID)
    token = os.getenv(env, "")
    others = {os.getenv(key, "") for key, _ in routes.values() if key != env}
    others.update(os.getenv(key.replace("_ARCHIVE_", "_BIND_"), "") for key, _ in routes.values())
    auth = request.headers.getlist("authorization")
    if (len(token) < 32 or not token.isascii() or any(c.isspace() for c in token)
            or token in others or token in expected_video_bearer_tokens() or token == os.getenv("TELA_SUBMIT_TOKEN")
            or len(auth) != 1 or not hmac.compare_digest(auth[0].encode(), ("Bearer " + token).encode())):
        return JSONResponse({"code": "FORBIDDEN"}, status_code=403)
    actor = {}
    for header, key in (("x-user-id", "user_id"), ("x-organization-id", "organization_id")):
        values = request.headers.getlist(header)
        if len(values) != 1 or not values[0]:
            return JSONResponse({"code": "FORBIDDEN"}, status_code=403)
        actor[key] = values[0]
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > 4096:
            return JSONResponse({"code": "INVALID_REQUEST"}, status_code=400)
        data.extend(chunk)
    ctx = CALLER.set(actor)
    try:
        args = json.loads(data)
        fields = {"task_id", "project_id", "sha256"}
        if paired:
            fields.add("comparison_sha256")
        if (not isinstance(args, dict) or set(args) != fields
                or not all(isinstance(v, str) and v for v in args.values())
                or not pattern.fullmatch(args["task_id"]) or not SHA256.fullmatch(args["sha256"])
                or paired and not SHA256.fullmatch(args["comparison_sha256"])):
            raise ValueError("invalid_request")
        result = await asyncio.to_thread(h3_result, executor, args["task_id"], _is_task_nsfw, pending=args)
        receipt = dict(task_id=result["task_id"], project_id=result["project_id"],
                       artifact_id=result["artifact_id"], sha256=result["media"]["sha256"])
        if paired:
            role = "preview" if pattern is motion_fixed.SWAP_ID else "comparison"
            receipt.update(comparison_artifact_id=result[role + "_artifact_id"],
                           comparison_sha256=result[role + "_media"]["sha256"])
        return JSONResponse(receipt, headers={"Cache-Control": "no-store"})
    except (ValueError, KeyError, OSError, RuntimeError, httpx.HTTPError, sqlite3.Error, subprocess.SubprocessError):
        return JSONResponse({"code": "ARCHIVE_UNAVAILABLE"}, status_code=409)
    finally:
        CALLER.reset(ctx)


class BearerAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if request.url.path == "/internal/muse/collect":
            notice = getattr(request.app.state, "muse_notice", None)
            if notice is None:
                from starlette.responses import Response as EmptyResponse
                return EmptyResponse(status_code=404)
            return await notice.handle(request)
        raw_path = request.url.path
        if raw_path in ("/internal/h3/bind", "/internal/lipsync/bind", "/internal/motion/bind",
                        "/internal/charswap/bind") and request.method == "POST":
            from .h3_binding import handle
            return await handle(request)
        if raw_path in ("/internal/h3/archive", "/internal/lipsync/archive", "/internal/motion/archive", "/internal/charswap/archive") and request.method == "POST":
            return await internal_h3_archive(request)
        norm_path = raw_path[len("/video"):] if raw_path.startswith("/video/") else raw_path
        if (norm_path == "/health" or raw_path.startswith("/runtime-artifacts/") or
                (norm_path.startswith("/artifacts/") and not _project_auth_enabled())):
            return await call_next(request)
        if norm_path in {"/dashboard", "/dashboard/"} or norm_path.startswith(("/dashboard/frontend/", "/dashboard/static/", "/dashboard/tasks/")):
            response = await call_next(request)
            response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Referrer-Policy"] = "no-referrer"
            return response
        tokens = expected_video_bearer_tokens()
        if norm_path.startswith(("/api/", "/internal/", "/artifacts/")) and not tokens:
            return JSONResponse({"code": "AUTHENTICATION_NOT_CONFIGURED", "error": "authentication_not_configured"}, status_code=503)
        bridge = os.getenv("TELA_SUBMIT_TOKEN")
        credentials = request.headers.getlist("authorization")
        is_bridge = bool(bridge and len(credentials) == 1 and hmac.compare_digest(credentials[0], "Bearer " + bridge))
        ref_token = os.getenv("REFVSR_SUBMIT_TOKEN", "")
        ref_bridge = bool(ref_token and len(credentials) == 1 and
                          hmac.compare_digest(credentials[0], "Bearer " + ref_token))
        if ref_bridge:
            if (len(ref_token) < 32 or ref_token in tokens or is_bridge or request.method != "POST"
                    or raw_path != "/mcp" or not tokens):
                return JSONResponse({"code": "FORBIDDEN"}, status_code=403)
            try:
                rpc = await request.json()
            except ValueError:
                rpc = None
            if not (isinstance(rpc, dict) and rpc.get("method") == "tools/call"
                    and isinstance(rpc.get("params"), dict)
                    and rpc["params"].get("name") == "video.refvsr.workspace"):
                return JSONResponse({"code": "FORBIDDEN"}, status_code=403)
            tokens = [ref_token]
        if is_bridge:
            # This credential cannot call any other tool or API, even in a batch.
            if norm_path != "/mcp" or request.method != "POST" or request.url.path != "/mcp":
                return JSONResponse({"code": "FORBIDDEN"}, status_code=403)
            try:
                rpc = await request.json()
            except ValueError:
                rpc = None
            if not (isinstance(rpc, dict) and rpc.get("method") == "tools/call"
                    and isinstance(rpc.get("params"), dict) and rpc["params"].get("name") in ("video.tela.render", "video.tela.archive", "video.tela.revalidate")):
                return JSONResponse({"code": "FORBIDDEN"}, status_code=403)
            tokens = [bridge]
        if tokens:
            auth_values = request.headers.getlist("authorization")
            if len(auth_values) != 1:
                return JSONResponse({"code": "UNAUTHORIZED", "error": "unauthorized"}, status_code=401)
            presented = auth_values[0]
            if not any(hmac.compare_digest(presented, f"Bearer {tok}") for tok in tokens):
                return JSONResponse({"code": "UNAUTHORIZED", "error": "unauthorized"}, status_code=401)
        caller = {
            'user_id': request.headers.get('X-User-Id', ''),
            'organization_id': request.headers.get('X-Organization-Id', ''),
            'station_id': request.headers.get('X-Station-Id', ''),
        }
        if ref_bridge:
            caller["refvsr_bridge"] = True
        if is_bridge:
            caller["tela_bridge"] = True
        context_token = CALLER.set(caller if tokens else None)
        try:
            dispatch = getattr(mcp, "muse_execution_dispatch", None)
            if dispatch is not None and tokens and not is_bridge and not ref_bridge:
                response = await dispatch(request, caller, call_next)
            else:
                response = await call_next(request)
        finally:
            CALLER.reset(context_token)
        if norm_path in {"/mcp", "/api/tasks", "/api/artifacts/import"} or norm_path.endswith("/result"):
            dashboard.resources.record_request(response.status_code >= 400)
        return response


def _muse_creation():
    if os.getenv("MUSE_VIDEO_CREATION"):
        from muse_execution import installed_creation
        return installed_creation(mcp, "video", CALLER, expected_video_bearer_tokens())
    if getattr(mcp, "muse_execution_policy", None) is None:
        if getattr(mcp, "muse_host", None) is not None:
            raise ValueError("unmanaged_muse_host")
        return contextlib.nullcontext()
    from muse_installation import creation_session
    return creation_session(mcp, "video", expected_video_bearer_tokens())


@contextlib.asynccontextmanager
async def _muse_collection(app):
    policy = getattr(mcp, "muse_collection_policy", None)
    notice = None
    if os.getenv("MUSE_VIDEO_COLLECT_TOKEN"):
        if policy is not None:
            raise ValueError("ambiguous_collection_policy")
        from muse_notice import Notice
        policy = notice = Notice("video", expected_video_bearer_tokens())
    if policy is None:
        yield
        return
    from muse_collection import collection_session
    async with collection_session("video", policy) as dispatch:
        app.state.muse_collect = dispatch
        if notice is not None:
            app.state.muse_notice = notice
        try:
            yield
        finally:
            if notice is not None:
                del app.state.muse_notice
            del app.state.muse_collect


@contextlib.asynccontextmanager
async def lifespan(app: Starlette):
    async with _muse_collection(app), _service_lifespan(app):
        with _muse_creation():
            yield


@contextlib.asynccontextmanager
async def _service_lifespan(app: Starlette):
    artifacts.ensure_ready(); tasks.ensure_ready(); ratings.ensure_ready()
    await registry.start()
    async def film_poll():
        from .film import sync
        while True:
            try:
                await asyncio.to_thread(sync, executor)
            except Exception as exc:
                logging.getLogger(__name__).warning("Film reconciliation deferred (%s)", type(exc).__name__)
            await asyncio.sleep(5)

    async def delivery_poll():
        while True:
            try:
                await asyncio.to_thread(executor.delivery.sync)
            except Exception:
                logging.getLogger(__name__).warning("Delivery reconciliation deferred")
            await asyncio.sleep(2)
    async def collection_poll():
        while True:
            try:
                await asyncio.to_thread(executor.collector.sync)
            except Exception:
                logging.getLogger(__name__).warning("Result reconciliation deferred")
            await asyncio.sleep(2)
    async def gpu_poll():
        while True:
            try:
                await asyncio.to_thread(executor.reconcile_gpu)
            except Exception:
                logging.getLogger(__name__).warning("GPU lease reconciliation deferred")
            await asyncio.sleep(20)
    async with mcp.session_manager.run():
        dashboard.recover_incomplete_submissions()
        pollers = [asyncio.create_task(coro) for coro in (dashboard.poll(), dashboard.resources.poll_protocol(), delivery_poll(), collection_poll(), gpu_poll(), film_poll())]
        try:
            yield
        finally:
            executor.collector.close()
            await registry.stop()
            for poller in pollers:
                poller.cancel()
            for poller in pollers:
                with contextlib.suppress(asyncio.CancelledError):
                    await poller


async def refvsr_media(request: Request):
    from .refvsr_workspace import media_receipt
    try:
        data = await asyncio.to_thread(media_receipt, executor, _is_task_nsfw, **request.path_params)
        return JSONResponse(data, headers={"Cache-Control": "no-store"})
    except (TaskNotFound, KeyError, TypeError, PermissionError, ValueError):
        return JSONResponse({"code": "FORBIDDEN"}, status_code=403)


app = Starlette(routes=[Route("/api/refvsr/{task:str}/{role:str}", refvsr_media),
                        *dashboard.routes(), Route("/health", health),
                        Route("/artifacts/{artifact_id:str}/content", artifact_content),
                        Route("/video/artifacts/{artifact_id:str}/content", artifact_content),
                        Route("/runtime-artifacts/{artifact_id:str}/content", artifact_content),
                        Route("/internal/content-ratings/{version_id:str}/clear", internal_clear_rating, methods=["POST"]),
                        Route("/video/internal/content-ratings/{version_id:str}/clear", internal_clear_rating, methods=["POST"]),
                        Route("/internal/content-ratings/{version_id:str}/mark", internal_mark_rating, methods=["POST"]),
                        Route("/video/internal/content-ratings/{version_id:str}/mark", internal_mark_rating, methods=["POST"]),
                        Mount("/", app=mcp.streamable_http_app(json_response=True, stateless_http=True,
                                                               transport_security=transport_security_from_environment()))],
                lifespan=lifespan)
app.state.tasks = tasks
app.state.artifacts = artifacts
app.state.ratings = ratings
app.add_middleware(BearerAuthMiddleware)
