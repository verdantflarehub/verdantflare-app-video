"""Jimeng (Dreamina Canvas CLI) video channel adapter for Video MCP."""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any
from urllib.parse import urlsplit

import httpx

from .budget_catalog import budget_response, supports_quote
from ..artifacts import ArtifactNotFound
from ..channel_errors import ChannelError
from ..channel_registry import ChannelRegistry, RegistryUnavailable
from ..channel_tokens import get_channel_token
from ..delivery import authorize
from ..execution_fields import workflow_control
from ..tasks import TaskConflict

MODELS: dict[str, tuple[int, int]] = {
    "seedance_2_6": (4, 30),
    "seedance_2_6_flash": (4, 30),
    "happy_wan": (4, 45),
    "kling_4_5_preview": (4, 45),
    "kling_4_5_preview_draft": (4, 45),
    "kling_4_5_preview_promote": (4, 45),
}

RESOLUTIONS: dict[str, tuple[str, ...]] = {
    "seedance_2_6": ("720p", "1080p", "4k"),
    "seedance_2_6_flash": ("720p", "1080p"),
    "happy_wan": ("480p", "720p", "1080p"),
    "kling_4_5_preview": ("1080p",),
    "kling_4_5_preview_draft": ("480p",),
    "kling_4_5_preview_promote": ("1080p",),
}

DEFAULT_RESOLUTIONS: dict[str, str] = {
    "seedance_2_6": "1080p",
    "seedance_2_6_flash": "720p",
    "happy_wan": "1080p",
    "kling_4_5_preview": "1080p",
    "kling_4_5_preview_draft": "480p",
    "kling_4_5_preview_promote": "1080p",
}

RATIOS = ("16:9", "9:16", "4:3", "3:4", "1:1", "21:9")

REF_LIMITS: dict[str, dict[str, int]] = {
    "seedance_2_6": {"images": 30, "videos": 10, "audios": 10, "total": 50},
    "seedance_2_6_flash": {"images": 30, "videos": 10, "audios": 10, "total": 50},
    "happy_wan": {"images": 50, "videos": 10, "audios": 10, "total": 70},
    "kling_4_5_preview": {"images": 2, "videos": 0, "audios": 0, "total": 2},
    "kling_4_5_preview_draft": {"images": 2, "videos": 0, "audios": 0, "total": 2},
    "kling_4_5_preview_promote": {"images": 0, "videos": 0, "audios": 0, "total": 0},
}

MODES: dict[str, tuple[str, ...]] = {
    "seedance_2_6": ("text_to_video", "image_to_video", "first_last_frame_to_video", "reference_to_video"),
    "seedance_2_6_flash": ("text_to_video", "image_to_video", "first_last_frame_to_video", "reference_to_video"),
    "happy_wan": ("text_to_video", "image_to_video", "first_last_frame_to_video", "reference_to_video"),
    "kling_4_5_preview": ("text_to_video", "image_to_video", "first_last_frame_to_video"),
    "kling_4_5_preview_draft": ("text_to_video", "image_to_video", "first_last_frame_to_video"),
    "kling_4_5_preview_promote": ("sample_promote",),
}


def limits(model: str) -> dict[str, int]:
    return dict(REF_LIMITS.get(model, {"images": 0, "videos": 0, "audios": 0, "total": 0}))


def _valid_origin(url: str) -> bool:
    parsed = urlsplit(url)
    return bool(
        parsed.scheme in {"http", "https"}
        and parsed.hostname
        and not (parsed.username or parsed.password or parsed.query or parsed.fragment)
    )


def _probe_video(path: Path) -> dict[str, Any]:
    try:
        from .apimart_orders import probe
        return probe(path)
    except (FileNotFoundError, subprocess.SubprocessError):
        return {"size": path.stat().st_size}


class JimengAdapter:
    route = "jimeng"

    def __init__(self, executor=None, *, transport=None):
        self.executor = executor
        self.url = os.getenv("JIMENG_GATEWAY_URL", "").rstrip("/")
        self.token = os.getenv("JIMENG_INTERNAL_TOKEN", "")
        self.organization = os.getenv("JIMENG_ORGANIZATION_ID", "")
        self.enabled = os.getenv("JIMENG_ENABLED", "false").lower() == "true"
        self.client = httpx.Client(trust_env=False, follow_redirects=False, timeout=120, transport=transport)

    def configured(self) -> bool:
        return bool(self.organization and len(self.token) >= 32 and _valid_origin(self.url))

    def _resolve_endpoint(self) -> tuple[str, str]:
        if _valid_origin(self.url) and len(self.token) >= 32:
            return self.url.rstrip("/"), self.token
        token = self.token if len(self.token) >= 32 else get_channel_token("jimeng")
        url = self.url.rstrip("/") if _valid_origin(self.url) else ""
        if not url:
            try:
                registrations = ChannelRegistry({}).snapshot()
                reg = registrations.get("jimeng") or {}
                candidate = str(reg.get("execution_url") or "").rstrip("/")
                if _valid_origin(candidate):
                    url = candidate
            except (RegistryUnavailable, httpx.HTTPError, ValueError, TypeError, KeyError, OverflowError):
                url = ""
        if not url or len(token) < 32:
            return "", ""
        return url, token

    def capabilities(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for model, bounds in MODELS.items():
            lim = limits(model)
            result.append(
                {
                    "route": "jimeng",
                    "provider": "jimeng",
                    "model": model,
                    "enabled": self.enabled,
                    "configured": self.configured(),
                    "readiness": "not_checked",
                    "limit_scope": "adapter",
                    "duration_seconds": {"minimum": bounds[0], "maximum": bounds[1]},
                    "resolutions": list(RESOLUTIONS[model]),
                    "aspect_ratios": list(RATIOS),
                    "modes": list(MODES[model]),
                    "reference_limits": {k: lim[k] for k in ("images", "videos", "audios")},
                    "poll": True,
                    "cancel": False,
                    "callback": False,
                    "verification_status": "not_recorded",
                }
            )
        return result

    def normalize(
        self,
        *,
        model: str,
        prompt: str | None = None,
        duration_seconds: int | None = None,
        aspect_ratio: str | None = None,
        mode: str | None = None,
        resolution: str | None = None,
        references: dict[str, Any] | None = None,
        workflow_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if workflow_control(workflow_params):
            raise ValueError("unsupported_parameter")
        if model not in MODELS:
            raise ValueError("unsupported_jimeng_model")
        if model == "kling_4_5_preview_promote":
            wp = workflow_params or {}
            source_task = str(wp.get("source_video_task_id") or "").strip()
            if not source_task:
                raise ValueError("source_video_task_id_required")
            res = (resolution or "1080p").lower()
            if res not in RESOLUTIONS[model]:
                raise ValueError("unsupported_resolution")
            return {
                "model_id": model,
                "operation": "video.promote_sample",
                "source_video_task_id": source_task,
                "parameters": {"resolution": res},
                "references": {"images": [], "videos": [], "audios": []},
            }

        low, high = MODELS[model]
        dur = low if duration_seconds is None else duration_seconds
        if type(dur) is not int or not low <= dur <= high:
            raise ValueError("unsupported_duration")
        ratio = aspect_ratio or "16:9"
        if ratio not in RATIOS:
            raise ValueError("unsupported_ratio")
        res = (resolution or DEFAULT_RESOLUTIONS[model]).lower()
        if res not in RESOLUTIONS[model]:
            raise ValueError("unsupported_resolution")
        refs = references or {}
        if not isinstance(refs, dict) or set(refs) - {"images", "videos", "audios"}:
            raise ValueError("unsupported_references")
        img_n = len(refs.get("images") or [])
        vid_n = len(refs.get("videos") or [])
        aud_n = len(refs.get("audios") or [])
        lim = limits(model)
        if img_n > lim["images"] or vid_n > lim["videos"] or aud_n > lim["audios"] or (img_n + vid_n + aud_n) > lim["total"]:
            raise ValueError("unsupported_references")

        resolved_mode = mode
        if not resolved_mode:
            if vid_n > 0 or aud_n > 0 or img_n > 2:
                resolved_mode = "reference_to_video"
            elif img_n == 2:
                resolved_mode = "first_last_frame_to_video"
            elif img_n == 1:
                resolved_mode = "image_to_video"
            else:
                resolved_mode = "text_to_video"
        if resolved_mode not in MODES[model]:
            raise ValueError("unsupported_mode")
        text = (prompt or "").strip()
        if resolved_mode == "text_to_video" and not text:
            raise ValueError("invalid_prompt")
        if len(text) > 20000:
            raise ValueError("invalid_prompt")

        return {
            "model_id": model,
            "operation": "video.generate",
            "parameters": {
                "prompt": text,
                "mode": resolved_mode,
                "resolution": res,
                "aspect_ratio": ratio,
                "duration_seconds": dur,
            },
            "references": {
                "images": list(refs.get("images") or []),
                "videos": list(refs.get("videos") or []),
                "audios": list(refs.get("audios") or []),
            },
        }

    def _resolve_reference_artifacts(
        self, project_id: str, references: dict[str, list[dict[str, Any]]], *, include_bytes: bool
    ) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
        mapping: list[dict[str, Any]] = []
        payload_refs: dict[str, list[dict[str, Any]]] = {"images": [], "videos": [], "audios": []}
        for kind in ("images", "videos", "audios"):
            for item in references.get(kind) or []:
                if not isinstance(item, dict) or not isinstance(item.get("artifact_id"), str):
                    raise ValueError("invalid_references")
                art_id = item["artifact_id"]
                purpose = str(item.get("purpose") or "")
                record = self.executor.artifacts.get(art_id, project_id)
                mapping.append({
                    "role": kind,
                    "artifact_id": record.artifact_id,
                    "purpose": purpose,
                    "sha256": record.sha256,
                    "size": record.size,
                })
                entry: dict[str, Any] = {"artifact_id": record.artifact_id, "purpose": purpose}
                if include_bytes:
                    raw = self.executor.artifacts.content_path(record).read_bytes()
                    if len(raw) != record.size or hashlib.sha256(raw).hexdigest() != record.sha256:
                        raise ValueError("source_integrity_failed")
                    entry["data_base64"] = base64.b64encode(raw).decode("ascii")
                payload_refs[kind].append(entry)
        return mapping, payload_refs

    @staticmethod
    def _digest(project_id: str, normalized: dict[str, Any], mapping: list[dict[str, Any]],
                *, historical_order=None) -> str:
        canonical = json.dumps(
            {
                "route": "jimeng",
                "project_id": project_id,
                "model_id": normalized["model_id"],
                "operation": normalized["operation"],
                "parameters": normalized["parameters"],
                "source_video_task_id": normalized.get("source_video_task_id"),
                "references": mapping,
                **({"budget_limit": historical_order.request.get("budget_limit")} if historical_order else {}),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def authorize_record(self, record) -> dict[str, Any]:
        actor = authorize(self.executor.client, record.project_id, require_write=False)
        if record.authority and any(
            not actor.get(k) or record.authority.get(k) != actor[k] for k in ("user_id", "organization_id")
        ):
            raise PermissionError("jimeng_task_access_denied")
        return actor

    def budget(self, actor, args, basis):
        from .. import cloud_inputs, reference_inputs
        from ..frame_inputs import frame_mode, frame_pair

        model = args.get("model") or "seedance_2_6"
        refs = args.get("references") or {}
        # Match the public input boundary before local IDs are bound. Two
        # ordinary images are references, not an implicit first/last pair.
        frames = frame_pair(args)
        if frames:
            mode = frame_mode(self.route, args, frames)
        else:
            cloud = cloud_inputs.select(self.executor, dict(args, route=self.route))
            if cloud:
                reference_inputs.validate(refs, limits(model))
            mode = (cloud or args).get("mode")
        normalized = self.normalize(model=model, prompt=args.get("prompt"), duration_seconds=basis["duration_seconds"],
            aspect_ratio=args.get("aspect_ratio"), mode=mode, resolution=args.get("resolution"),
            references=refs, workflow_params=args.get("workflow_params"))
        basis.update(model=model, operation=normalized["operation"])
        basis.update({k: v for k, v in normalized["parameters"].items() if k != "prompt"})
        if normalized["operation"] == "video.promote_sample":
            basis.pop("duration_seconds", None)
        url, token = self._resolve_endpoint()
        if not url or not token:
            return None
        org = actor["organization_id"]
        if self.organization and self.organization != org:
            raise PermissionError("project_access_denied")
        operation = normalized["operation"]
        spec = {k: v for k, v in normalized["parameters"].items()
                if k in ("resolution", "mode", "aspect_ratio", "duration_seconds")}
        if operation == "video.promote_sample":
            spec["mode"] = "sample_promote"

        def read(action, **fields):
            reply = self.client.post(url + "/v1/budget", timeout=3, follow_redirects=False,
                headers={"Authorization": "Bearer " + token, "X-VF-Organization-Id": org},
                json=dict(action=action, operation=operation, **fields))
            if reply.status_code in (401, 403):
                code = "authorization_required" if reply.status_code == 401 else "forbidden"
                raise ChannelError(code, source="jimeng", http_status=reply.status_code)
            return budget_response(reply, "jimeng", action)

        rows = (read("list") or {}).get("models")
        if not supports_quote(rows, model, operation, "credits", spec):
            return None
        value = read("quote", model_id=model, count=1, spec=spec)
        if (value and value.get("model_id") == model and value.get("operation") == operation
                and type(value.get("count")) is int and value["count"] == 1 and value.get("unit") == "credits"
                and value.get("status") == "unknown" and value.get("amount", False) is None
                and value.get("reason") == "rate_unknown" and "items" not in value):
            return dict(unit="credits", amount=None, reason="rate_unknown")
        return None

    def preflight(
        self,
        *,
        project_id: str,
        prompt: str = "",
        model: str | None = None,
        duration_seconds: int | None = None,
        aspect_ratio: str | None = None,
        references: dict[str, Any] | None = None,
        mode: str | None = None,
        resolution: str | None = None,
        quality_profile: str | None = None,
        workflow_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if quality_profile is not None:
            raise ValueError("unsupported_parameter")
        authorize(self.executor.client, project_id)
        selected_model = model or "seedance_2_6"
        normalized = self.normalize(
            model=selected_model,
            prompt=prompt,
            duration_seconds=duration_seconds,
            aspect_ratio=aspect_ratio,
            mode=mode,
            resolution=resolution,
            references=references,
            workflow_params=workflow_params,
        )
        mapping, _ = self._resolve_reference_artifacts(project_id, normalized["references"], include_bytes=False)
        digest = self._digest(project_id, normalized, mapping)
        resolved_output = {
            "model": selected_model,
            "operation": normalized["operation"],
            **{k: v for k, v in normalized["parameters"].items() if k != "prompt"},
        }
        try:
            self.executor.require_channel("jimeng", selected_model)
        except ChannelError as exc:
            return {
                "status": "blocked",
                "route": "jimeng",
                "can_submit": False,
                "blocked_reason": exc.code,
                "reason_code": exc.code,
                "message": f"Jimeng channel is not ready for submission: {exc.code}",
                "input_digest": digest,
                "resolved_output": resolved_output,
                "reference_mapping": mapping,
            }
        url, token = self._resolve_endpoint()
        if not url or not token:
            return {
                "status": "blocked",
                "route": "jimeng",
                "can_submit": False,
                "blocked_reason": "channel_not_configured",
                "reason_code": "channel_not_configured",
                "message": "Jimeng gateway endpoint or execution token is not configured",
                "input_digest": digest,
                "resolved_output": resolved_output,
                "reference_mapping": mapping,
            }
        try:
            health_resp = self.client.get(f"{url}/health", headers={"Authorization": f"Bearer {token}"}, timeout=10)
            if health_resp.status_code != 200:
                return {
                    "status": "blocked",
                    "route": "jimeng",
                    "can_submit": False,
                    "blocked_reason": "channel_unavailable",
                    "reason_code": "channel_unavailable",
                    "message": f"Jimeng gateway health check returned HTTP {health_resp.status_code}",
                    "input_digest": digest,
                    "resolved_output": resolved_output,
                    "reference_mapping": mapping,
                }
            health = health_resp.json()
        except (httpx.HTTPError, ValueError):
            return {
                "status": "blocked",
                "route": "jimeng",
                "can_submit": False,
                "blocked_reason": "channel_unavailable",
                "reason_code": "channel_unavailable",
                "message": "Jimeng gateway is unreachable",
                "input_digest": digest,
                "resolved_output": resolved_output,
                "reference_mapping": mapping,
            }
        if health.get("status") != "ok":
            return {
                "status": "blocked",
                "route": "jimeng",
                "can_submit": False,
                "blocked_reason": "channel_draining",
                "reason_code": "channel_draining",
                "message": "Jimeng gateway is not accepting new work",
                "input_digest": digest,
                "resolved_output": resolved_output,
                "reference_mapping": mapping,
            }
        if health.get("authorized") is False:
            return {
                "status": "blocked",
                "route": "jimeng",
                "can_submit": False,
                "blocked_reason": "authorization_required",
                "reason_code": "authorization_required",
                "message": "Jimeng channel account requires OAuth authorization",
                "input_digest": digest,
                "resolved_output": resolved_output,
                "reference_mapping": mapping,
            }
        return {
            "status": "validated",
            "route": "jimeng",
            "can_submit": True,
            "generation_verified": False,
            "input_digest": digest,
            "resolved_output": resolved_output,
            "reference_mapping": mapping,
        }

    def generate(
        self,
        *,
        project_id: str,
        idempotency_key: str,
        model: str | None = None,
        prompt: str = "",
        duration_seconds: int | None = None,
        aspect_ratio: str | None = None,
        references: dict[str, Any] | None = None,
        quality_profile: str | None = None,
        mode: str | None = None,
        resolution: str | None = None,
        workflow_params: dict[str, Any] | None = None,
    ):
        if quality_profile is not None:
            raise ValueError("unsupported_parameter")
        actor = authorize(self.executor.client, project_id)
        selected_model = model or "seedance_2_6"
        normalized = self.normalize(
            model=selected_model,
            prompt=prompt,
            duration_seconds=duration_seconds,
            aspect_ratio=aspect_ratio,
            mode=mode,
            resolution=resolution,
            references=references,
            workflow_params=workflow_params,
        )
        mapping, payload_refs = self._resolve_reference_artifacts(project_id, normalized["references"], include_bytes=True)
        digest = self._digest(project_id, normalized, mapping)

        with self.executor.tasks.exclusive():
            existing = self.executor.tasks.find_idempotency(project_id, idempotency_key)
            if existing is not None:
                if (
                    existing.input_digest not in {
                        digest, self._digest(project_id, normalized, mapping, historical_order=existing)
                    }
                    or not existing.authority
                    or any(existing.authority.get(k) != actor.get(k) for k in ("user_id", "organization_id"))
                ):
                    raise TaskConflict("idempotency_conflict")
                return existing

            self.executor.require_channel("jimeng", selected_model)
            url, token = self._resolve_endpoint()
            if not url or not token:
                raise ChannelError("channel_not_configured", source="jimeng", accepted=False)

            params = dict(normalized["parameters"])
            if normalized["operation"] == "video.promote_sample":
                source_task_id = normalized["source_video_task_id"]
                parent = self.executor.tasks.get(source_task_id)
                if (
                    parent.service != "jimeng"
                    or parent.project_id != project_id
                    or parent.status != "succeeded"
                    or not parent.runtime_task_id
                    or not parent.authority
                    or parent.authority.get("organization_id") != actor.get("organization_id")
                ):
                    raise ValueError("invalid_source_sample")
                params["source_call_id"] = parent.runtime_task_id

            stored_references = {
                kind: [
                    {"artifact_id": entry["artifact_id"], "purpose": entry["purpose"]}
                    for entry in payload_refs.get(kind, [])
                ]
                for kind in ("images", "videos", "audios")
            }
            request_doc = {
                "route": "jimeng",
                "model": selected_model,
                "operation": normalized["operation"],
                **{k: v for k, v in params.items() if k in {"prompt", "mode", "resolution", "aspect_ratio", "duration_seconds"}},
                "parameters": params,
                "resolved_output": {
                    "model": selected_model,
                    "operation": normalized["operation"],
                    **{k: v for k, v in params.items() if k != "prompt"},
                },
                "references": stored_references,
                "reference_mapping": mapping,
            }
            record = self.executor.tasks.create(
                project_id=project_id,
                idempotency_key=idempotency_key,
                input_digest=digest,
                request=request_doc,
                runtime_task_id="",
                status="queued",
                runtime_route="jimeng",
                authority=actor,
                provider_state={"gateway_url": url, "archive_on_result": True, "auto_archive": True},
            )
            record = self.executor.tasks.update(record, runtime_stage="submitting")

        org_id = str(actor.get("organization_id") or self.organization)
        user_id = str(actor.get("user_id") or "")
        body = {
            "organization_id": org_id,
            "project_id": project_id,
            "user_id": user_id,
            "domain_task_id": record.video_task_id,
            "idempotency_key": idempotency_key,
            "model_id": selected_model,
            "operation": normalized["operation"],
            "parameters": params,
            "references": payload_refs,
        }
        with self.executor.tasks.task_lock(record.video_task_id):
            try:
                call = self.submit_call(body, url=url, token=token)
            except httpx.HTTPStatusError as exc:
                code = self._error_code_from_response(exc.response)
                if exc.response.status_code in {400, 401, 403, 409, 422}:
                    return self.executor.tasks.update(
                        record,
                        status="failed",
                        runtime_stage="rejected",
                        error={"code": code, "message": code, "source": "jimeng", "accepted": False},
                    )
                return self.executor.tasks.update(
                    record,
                    status="running",
                    runtime_stage="submission_unknown",
                    error={"code": code, "message": code, "source": "jimeng", "accepted": None},
                )
            except (httpx.HTTPError, ValueError):
                # Attempt idempotent lookup before settling on submission_unknown.
                recovered = self._lookup_by_idempotency(idempotency_key, org_id, url=url, token=token)
                if recovered is not None:
                    return self._apply_call(record, recovered, defer_collect=True)
                return self.executor.tasks.update(
                    record,
                    status="running",
                    runtime_stage="submission_unknown",
                    error={"code": "submission_unknown", "message": "submission_unknown", "source": "jimeng", "accepted": None},
                )
            return self._apply_call(record, call, defer_collect=True)

    @staticmethod
    def _error_code_from_response(response: httpx.Response) -> str:
        try:
            body = response.json()
            if isinstance(body, dict) and isinstance(body.get("code"), str) and body["code"].strip():
                return body["code"].strip().lower()
        except ValueError:
            pass
        return f"jimeng_http_{response.status_code}"

    def _apply_call(self, record, call: dict[str, Any], *, defer_collect: bool = False):
        call_id = str(call.get("call_id") or record.runtime_task_id or "")
        state = str(call.get("state") or "").lower()
        accepted_raw = call.get("accepted")
        accepted = None if accepted_raw is None else bool(accepted_raw)
        reason = call.get("reason_code")
        pstate = dict(record.provider_state or {})
        pstate.update(
            call_id=call_id,
            jimeng_state=state,
            submit_id=call.get("submit_id"),
            node_id=call.get("node_id"),
            resource_id=call.get("resource_id"),
            budget_credits=call.get("budget_credits"),
            settlement_credits=call.get("settlement_credits"),
            sample_expires_at=call.get("sample_expires_at"),
        )
        if state == "rejected":
            code = str(reason or "provider_rejected").lower()
            return self.executor.tasks.update(
                record,
                runtime_task_id=call_id,
                status="failed",
                runtime_stage="rejected",
                error={"code": code, "message": code, "source": "jimeng", "accepted": False},
                provider_state=pstate,
            )
        if state == "failed":
            code = str(reason or "generation_failed").lower()
            return self.executor.tasks.update(
                record,
                runtime_task_id=call_id,
                status="failed",
                runtime_stage="failed",
                error={"code": code, "message": code, "source": "jimeng", "accepted": True if accepted is not False else False},
                provider_state=pstate,
            )
        if state == "acceptance_unknown":
            code = str(reason or "acceptance_unknown").lower()
            return self.executor.tasks.update(
                record,
                runtime_task_id=call_id,
                status="running",
                runtime_stage="submission_unknown",
                error={"code": code, "message": code, "source": "jimeng", "accepted": None},
                provider_state=pstate,
            )
        if state == "succeeded":
            updated = self.executor.tasks.update(
                record,
                runtime_task_id=call_id,
                status="running",
                runtime_stage="collecting",
                error=None,
                provider_state=pstate,
            )
            return updated if defer_collect else self.collect_media(updated)
        return self.executor.tasks.update(
            record,
            runtime_task_id=call_id,
            status="running",
            runtime_stage="remote_pending",
            error=None,
            provider_state=pstate,
        )

    def status(self, record, *, defer_collect: bool = False):
        if record.runtime_stage == "collecting" and (record.provider_state or {}).get("auto_archive") is True:
            return record if defer_collect else self.collect_media(record)
        if record.status in {"succeeded", "failed", "cancelled"}:
            return record
        url, token = self._resolve_endpoint()
        if not url or not token:
            return record
        org_id = str((record.authority or {}).get("organization_id") or self.organization)
        try:
            if not record.runtime_task_id or record.runtime_stage == "submission_unknown":
                call = self._lookup_by_idempotency(record.idempotency_key, org_id, url=url, token=token)
                if call is None:
                    return record
                if call.get("call_id") and call.get("state") not in {"succeeded", "failed", "rejected"}:
                    call = self.poll_call(str(call["call_id"]), org_id, url=url, token=token)
            else:
                call = self.poll_call(record.runtime_task_id, org_id, url=url, token=token)
            return self._apply_call(record, call, defer_collect=defer_collect)
        except (httpx.HTTPError, ValueError):
            return record

    def collect_media(self, record):
        with self.executor.tasks.task_lock(record.video_task_id):
            latest = self.executor.tasks.get(record.video_task_id)
            if latest.status in {"succeeded", "failed", "cancelled"}:
                return latest
            url, token = self._resolve_endpoint()
            if not url or not token or not latest.runtime_task_id:
                return latest
            org_id = str((latest.authority or {}).get("organization_id") or self.organization)
            try:
                raw = self.download_result(latest.runtime_task_id, org_id, url=url, token=token)
                digest = hashlib.sha256(raw).hexdigest()
                with tempfile.TemporaryDirectory() as tmpdir:
                    target = Path(tmpdir) / f"{latest.video_task_id}.mp4"
                    target.write_bytes(raw)
                    media = _probe_video(target)
                media["sha256"] = digest
                media["size"] = len(raw)
                asset_id = "art_" + hashlib.sha256(latest.video_task_id.encode("utf-8")).hexdigest()[:32]
                try:
                    saved = self.executor.artifacts.get(asset_id, latest.project_id)
                    if saved.sha256 != digest:
                        raise ValueError("jimeng_result_changed")
                except ArtifactNotFound:
                    self.executor.artifacts.create_from_chunks(
                        project_id=latest.project_id,
                        operation="video.result",
                        artifact_id=asset_id,
                        filename=f"{latest.video_task_id}.mp4",
                        media_type="video/mp4",
                        chunks=(raw,),
                        expected_sha256=digest,
                    )
                pstate = dict(latest.provider_state or {})
                pstate["result_sha256"] = digest
                return self.executor.tasks.update(
                    latest,
                    status="succeeded",
                    runtime_stage="completed",
                    artifact_id=asset_id,
                    media=media,
                    error=None,
                    provider_state=pstate,
                )
            except (httpx.HTTPError, OSError, ValueError) as exc:
                if (latest.provider_state or {}).get("auto_archive") is True and isinstance(exc, (httpx.HTTPError, OSError)):
                    # Keep the accepted remote call. The collector owns retry timing.
                    return latest
                return self.executor.tasks.update(
                    latest,
                    status="failed",
                    runtime_stage="collection_failed",
                    error={"code": "result_collection_failed", "message": str(exc), "source": "jimeng", "accepted": True},
                )

    def result(self, record):
        from ..executor import ExecutionError
        record = self.status(record, defer_collect=False)
        if record.status != "succeeded" or not record.artifact_id:
            raise ExecutionError("jimeng_result_not_ready")
        return record

    def submit_call(self, payload: dict[str, Any], *, url: str | None = None, token: str | None = None) -> dict[str, Any]:
        base = (url or self.url).rstrip("/")
        tok = token or self.token
        resp = self.client.post(
            f"{base}/v1/calls",
            json=payload,
            headers={"Authorization": f"Bearer {tok}"},
        )
        resp.raise_for_status()
        return resp.json()

    def _lookup_by_idempotency(
        self, idempotency_key: str, organization_id: str, *, url: str | None = None, token: str | None = None
    ) -> dict[str, Any] | None:
        base = (url or self.url).rstrip("/")
        tok = token or self.token
        try:
            resp = self.client.get(
                f"{base}/v1/calls/by-idempotency/{idempotency_key}",
                headers={"Authorization": f"Bearer {tok}", "X-VF-Organization-Id": organization_id},
            )
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPError, ValueError):
            return None

    def poll_call(
        self, call_id: str, organization_id: str, *, url: str | None = None, token: str | None = None
    ) -> dict[str, Any]:
        base = (url or self.url).rstrip("/")
        tok = token or self.token
        resp = self.client.get(
            f"{base}/v1/calls/{call_id}",
            headers={"Authorization": f"Bearer {tok}", "X-VF-Organization-Id": organization_id},
        )
        resp.raise_for_status()
        return resp.json()

    def download_result(
        self, call_id: str, organization_id: str, *, url: str | None = None, token: str | None = None
    ) -> bytes:
        base = (url or self.url).rstrip("/")
        tok = token or self.token
        resp = self.client.get(
            f"{base}/v1/calls/{call_id}/result",
            headers={"Authorization": f"Bearer {tok}", "X-VF-Organization-Id": organization_id},
            timeout=180,
        )
        resp.raise_for_status()
        if not resp.content:
            raise ValueError("result_download_empty")
        return resp.content
