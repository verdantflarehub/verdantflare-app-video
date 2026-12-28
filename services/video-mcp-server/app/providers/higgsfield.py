"""Higgsfield team route: trusted Studio actor, internal CLI gateway, durable recovery."""
from __future__ import annotations

import base64
from datetime import UTC, datetime
import hashlib
import json
import os
import re
import ssl
import time
from urllib.parse import urlsplit
import uuid

import httpx

from .budget_catalog import budget_response, decode_receipt, supports_quote
from .membership import MembershipAccess
from ..tasks import TaskConflict
from ..media_validation import validate_reference_media
from ..execution_fields import reject_pending, submitted
from ..channel_errors import ChannelError, check_response, channel_error

HAPPY_WAN_LIMITS = {"images": 50, "videos": 10, "audios": 10}
KLING_PREVIEW = "kling_4_5_preview"
MODELS = {"grok_video_v15_lite": (2, 15), "seedance_2_5": (4, 15), "magi_2": (2, 30), "happy_wan": (2, 45), "wan3_0": (2, 15),
          "seedance_2_5_draft": (4, 15), "minimax_h3": (4, 15), KLING_PREVIEW: (3, 45)}
RATIOS = {"16:9", "9:16", "4:3", "3:4", "1:1"}
DEFAULT_RESOLUTIONS = {"magi_2": "1080p", "seedance_2_5_draft": "480p", "minimax_h3": "2K", KLING_PREVIEW: "1080p"}


def ratios(model):
    if model in {"magi_2", "happy_wan", "seedance_2_5", "seedance_2_5_draft", "minimax_h3", KLING_PREVIEW}:
        return RATIOS | {"21:9"}
    return RATIOS


def resolutions(model):
    return {
        "magi_2": ("1080p",),
        "happy_wan": ("480p", "720p", "1080p"),
        KLING_PREVIEW: ("480p", "1080p"),
        "seedance_2_5_draft": ("480p",),
        "minimax_h3": ("2K",),
        "seedance_2_5": ("480p", "720p", "1080p"),
    }.get(model, ("480p", "720p"))


class HiggsfieldAdapter(MembershipAccess):
    route = "higgsfield"
    def __init__(self, executor):
        self.executor = executor
        self.url = os.getenv("HIGGSFIELD_GATEWAY_URL", "").rstrip("/")
        self.token = os.getenv("HIGGSFIELD_INTERNAL_TOKEN", "")
        self.binding = os.getenv("HIGGSFIELD_BINDING_ID", "")
        self.organization = os.getenv("HIGGSFIELD_ORGANIZATION_ID", "")
        self.members = frozenset(filter(None, os.getenv("HIGGSFIELD_ALLOWED_USERS", "").split(",")))
        self.enabled = os.getenv("HIGGSFIELD_ENABLED", "false").lower() == "true"
        trust = ssl.create_default_context()
        if os.getenv("VIDEO_PROJECT_CA_FILE"):
            trust.load_verify_locations(os.environ["VIDEO_PROJECT_CA_FILE"])
        self.client = httpx.Client(trust_env=False, follow_redirects=False, timeout=120, verify=trust)
        self.profile = hashlib.sha256(json.dumps([self.url, self.binding, self.organization]).encode()).hexdigest()

    def configured(self):
        parsed = urlsplit(self.url)
        return bool(self.binding and self.organization and len(self.token) >= 32 and
                    parsed.scheme in {"http", "https"} and parsed.hostname and
                    not (parsed.username or parsed.password or parsed.query or parsed.fragment))

    def capabilities(self):
        return [{"route": "higgsfield", "provider": "higgsfield", "model": model,
                 "enabled": self.enabled, "configured": self.configured(), "readiness": "not_checked",
                 "limit_scope": "adapter", "duration_seconds": {"minimum": bounds[0], "maximum": bounds[1]},
                 "resolutions": list(resolutions(model)),
                 "aspect_ratios": sorted(ratios(model)),
                 "modes": (["text_to_video", "image_to_video", "first_last_frame_to_video"] if model == KLING_PREVIEW else
                           ["reference_to_video"] if model == "seedance_2_5_draft" else
                           ["text_to_video", "image_to_video", "first_last_frame_to_video", "reference_to_video"] if model == "minimax_h3" else
                           ["text_to_video", "reference_to_video"] if model in {"magi_2", "happy_wan", "wan3_0", "seedance_2_5"} else
                           ["text_to_video"]),
                 "reference_limits": ({"images": 2, "videos": 0, "audios": 0} if model == KLING_PREVIEW else
                                      dict(HAPPY_WAN_LIMITS) if model == "happy_wan" else
                                      {"images": 9, "videos": 3, "audios": 0} if model == "minimax_h3" else
                                      {"images": 4, "videos": 1, "audios": 0} if model in {"magi_2", "wan3_0", "seedance_2_5", "seedance_2_5_draft"} else None),
                 "poll": True, "cancel": False, "callback": False, "verification_status": "not_recorded"}
                for model, bounds in MODELS.items()]

    def channel_health(self):
        """Internal, credential-free projection of the actual adapter switches."""
        digest = hashlib.sha256(json.dumps([self.binding, self.organization],
            separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
        return {"enabled": self.enabled, "configured": self.configured(), "binding_digest": digest}


    def normalize(self, *, project_id, model, prompt, duration_seconds, aspect_ratio, references,
                  mode=None, resolution=None, quality_profile=None):
        return self._normalize(project_id=project_id, model=model, prompt=prompt, duration_seconds=duration_seconds,
            aspect_ratio=aspect_ratio, references=references, mode=mode, resolution=resolution,
            quality_profile=quality_profile, metadata_only=False)

    def budget_spec(self, **params):
        from ..imports import UUID7
        for items in params["references"].values():
            for ref in items:
                fixed = ref.get("artifact_id") if isinstance(ref, dict) else None
                if not isinstance(fixed, str) or not fixed.startswith("vfa1_") or not UUID7.fullmatch(fixed[5:]):
                    raise ValueError("invalid_reference")
        return self._normalize(**params, metadata_only=True)

    def _normalize(self, *, project_id, model, prompt, duration_seconds, aspect_ratio, references,
                   metadata_only, mode=None, resolution=None, quality_profile=None):
        model = model or "seedance_2_5"
        if model not in MODELS or quality_profile is not None:
            raise ValueError("unsupported_higgsfield_model_or_parameter")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 10000 or "\x00" in prompt:
            raise ValueError("invalid_prompt")
        low, high = MODELS[model]
        if type(duration_seconds) is not int or not low <= duration_seconds <= high:
            raise ValueError("unsupported_duration")
        if not isinstance(references, dict) or set(references) - {"images", "videos", "audios"}:
            raise ValueError("invalid_references")
        refs = {k: references.get(k, []) for k in ("images", "videos", "audios")}
        if any(not isinstance(v, list) for v in refs.values()):
            raise ValueError("unsupported_references")
        mixed = model in {"magi_2", "happy_wan", "wan3_0", "seedance_2_5", "seedance_2_5_draft", "minimax_h3"}
        frame_capable = model in {"minimax_h3", KLING_PREVIEW}
        max_images = 9 if model == "minimax_h3" else (4 if mixed else 2 if frame_capable else 1)
        max_videos = 3 if model == "minimax_h3" else (1 if mixed else 0)
        limits = HAPPY_WAN_LIMITS if model == "happy_wan" else {
            "images": max_images, "videos": max_videos, "audios": 0}
        if any(len(refs[group]) > limit for group, limit in limits.items()):
            raise ValueError("unsupported_references")
        has_refs = any(refs.values())
        if model == "seedance_2_5_draft" and not has_refs:
            raise ValueError("reference_to_video_required")
        frame_purposes = [ref.get("purpose") for ref in refs["images"] if isinstance(ref, dict) and ref.get("purpose") in {"first_frame", "last_frame"}]
        source = None
        end_source = None
        sources = []
        if frame_purposes:
            if not frame_capable:
                raise ValueError("invalid_reference")
            if refs["videos"] or len(frame_purposes) != len(refs["images"]) or len(refs["images"]) > 2:
                raise ValueError("mode_reference_mismatch")
            by_purpose = {}
            for ref in refs["images"]:
                if not isinstance(ref, dict) or set(ref) != {"artifact_id", "purpose"} or ref["purpose"] in by_purpose:
                    raise ValueError("invalid_reference")
                by_purpose[ref["purpose"]] = ref
            if "first_frame" not in by_purpose:
                raise ValueError("first_frame_reference_required")
            if not metadata_only:
                _, source = self.executor.grok.source(project_id, by_purpose["first_frame"]["artifact_id"])
            if "last_frame" in by_purpose:
                if not metadata_only:
                    _, end_source = self.executor.grok.source(project_id, by_purpose["last_frame"]["artifact_id"])
                resolved_mode = "first_last_frame_to_video"
            else:
                resolved_mode = "image_to_video"
        else:
            resolved_mode = "reference_to_video" if mixed and has_refs else "image_to_video" if has_refs else "text_to_video"
            if mixed:
                for group, kind in (("images", "image"), ("videos", "video"), ("audios", "audio")):
                    for ref in refs[group]:
                        if (not isinstance(ref, dict) or set(ref) != {"artifact_id", "purpose"} or
                                not isinstance(ref["purpose"], str) or not 0 < len(ref["purpose"]) <= 256 or
                                ref["purpose"] in {"first_frame", "last_frame"}):
                            raise ValueError("invalid_reference")
                        if metadata_only:
                            continue
                        path, info = self.reference_source(project_id, ref["artifact_id"], kind)
                        if kind == "video":
                            validate_reference_media(path, "video/mp4", video_limit=high, probe_only=True)
                        elif kind == "audio":
                            mime = "audio/wav" if info["format"] == "wav" else "audio/mpeg"
                            validate_reference_media(path, mime, probe_only=True)
                        sources.append(info)
            elif refs["images"]:
                raise ValueError("unsupported_references")
        if mode is not None and mode != resolved_mode:
            raise ValueError("mode_reference_mismatch")
        if source and aspect_ratio is None:
            aspect_ratio = next((ratio for ratio in sorted(ratios(model)) if
                abs(source["width"] * int(ratio.split(":")[1]) - source["height"] * int(ratio.split(":")[0])) <=
                max(map(int, ratio.split(":")))), None)
            if aspect_ratio is None:
                raise ValueError("unsupported_source_aspect_ratio")
        # Only execution can derive the ratio from the first frame's dimensions.
        if not (metadata_only and frame_purposes and aspect_ratio is None):
            aspect_ratio = aspect_ratio or "16:9"
        if aspect_ratio is not None and aspect_ratio not in ratios(model):
            raise ValueError("unsupported_aspect_ratio")
        for frame_info in (source, end_source):
            if frame_info:
                a, b = map(int, aspect_ratio.split(":"))
                if abs(frame_info["width"] * b - frame_info["height"] * a) > max(a, b):
                    raise ValueError("aspect_ratio_conflict")
        resolution = resolution or DEFAULT_RESOLUTIONS.get(model, "720p")
        allowed_resolutions = resolutions(model)
        if resolution not in allowed_resolutions:
            raise ValueError("unsupported_resolution")
        value = dict(project_id=project_id, model=model, prompt=prompt, duration_seconds=duration_seconds,
                     aspect_ratio=aspect_ratio, references=refs, mode=resolved_mode, resolution=resolution,
                     source=source, route="higgsfield", binding_id=self.binding, gateway_profile=self.profile)
        if end_source is not None:
            value["end_source"] = end_source
        if mixed:
            value["sources"] = sources
        digest = "sha256:" + hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        return value, digest

    def generate(self, *, idempotency_key, **kwargs):
        actor = self.authorize(kwargs["project_id"])
        old = self.executor.tasks.find_idempotency(kwargs["project_id"], idempotency_key)
        if old and (old.service != "higgsfield" or not old.authority or
                    old.authority.get("organization_id") != actor["organization_id"] or
                    old.authority.get("user_id") != actor["user_id"]):
            raise TaskConflict("idempotency_conflict")
        request, digest = self.normalize(**kwargs)
        if old:
            # A changed default binding cannot silently redirect a replay.
            if old.input_digest != digest:
                raise TaskConflict("idempotency_conflict")
            return old
        if not self.enabled or not self.configured():
            raise ValueError("higgsfield_not_configured")
        self.executor.require_channel('higgsfield', request['model'])
        record = self.executor.tasks.create(project_id=request["project_id"], idempotency_key=idempotency_key,
            input_digest=digest, request=request, runtime_task_id="", status="queued", authority=actor,
            runtime_route="higgsfield", runtime_version="higgsfield-cli-1.1.26")
        return self.executor.tasks.update(record, service="higgsfield", runtime_stage="prepared", provider_state={})


    def generation_payload(self, p):
        generation = {k: p[k] for k in ("model", "prompt", "duration_seconds", "aspect_ratio", "resolution", "mode")}
        if p["source"]:
            first_ref = next((ref for ref in p["references"]["images"] if ref.get("purpose") == "first_frame"),
                             p["references"]["images"][0])
            data, source = self.executor.grok.source(p["project_id"], first_ref["artifact_id"])
            if source != p["source"]:
                raise ValueError("source_integrity_failed")
            generation["source"] = {"content_base64": base64.b64encode(data).decode(), "sha256": source["sha256"],
                                    "format": source["mime"].split("/")[1]}
        if p.get("end_source"):
            last_ref = next((ref for ref in p["references"]["images"] if ref.get("purpose") == "last_frame"), None)
            if last_ref is None:
                raise ValueError("source_integrity_failed")
            data, end_source = self.executor.grok.source(p["project_id"], last_ref["artifact_id"])
            if end_source != p["end_source"]:
                raise ValueError("source_integrity_failed")
            generation["end_source"] = {"content_base64": base64.b64encode(data).decode(), "sha256": end_source["sha256"],
                                        "format": end_source["mime"].split("/")[1]}
        if p.get("sources"):
            references = []
            for group, kind in (("images", "image"), ("videos", "video"), ("audios", "audio")):
                for ref in p["references"][group]:
                    path, info = self.reference_source(p["project_id"], ref["artifact_id"], kind)
                    if len(references) >= len(p["sources"]) or info != p["sources"][len(references)]:
                        raise ValueError("source_integrity_failed")
                    with path.open("rb") as stream:
                        response = self.client.put(self.url + "/v1/inputs/" + info["project_id"] + "/" + info["sha256"] + "/" + info["format"],
                            headers={**self.headers(), "Content-Length": str(info["size"]),
                                     "Content-Type": "application/octet-stream", "X-Media-Kind": kind},
                            content=stream, timeout=120)
                    check_response(response, "higgsfield")
                    if response.json() != {"status": "committed", **info}:
                        raise ValueError("input_receipt_mismatch")
                    references.append(info)
            if len(references) != len(p["sources"]):
                raise ValueError("source_integrity_failed")
            generation["references"] = references
        return generation

    def quote(self, request):
        if request["aspect_ratio"] is None:
            # The channel requires an explicit ratio for every quote.
            return None
        model = request["model"]
        mode = request["mode"]
        spec = {k: request[k] for k in ("mode", "resolution", "aspect_ratio", "duration_seconds")}
        spec.update(first_frame=mode in ("image_to_video", "first_last_frame_to_video"),
                    last_frame=mode == "first_last_frame_to_video")
        if mode == "reference_to_video":
            spec.update({k + "_count": len(request["references"].get(k + "s", []))
                         for k in ("image", "video", "audio")})
        headers = self.headers() | {"X-VF-Organization-Id": self.organization}

        def read(action, **fields):
            response = self.client.post(self.url + "/v1/budget", headers=headers, timeout=4,
                follow_redirects=False, json=dict(action=action, operation="video.generate", **fields))
            if response.status_code in (401, 403):
                check_response(response, "higgsfield", accepted=False)
            return budget_response(response, "higgsfield", action)

        rows = (read("list") or {}).get("models")
        if not supports_quote(rows, model, "video.generate", "credits", spec):
            return None
        value = read("quote", model_id=model, count=1, spec=spec)
        if (not value or value.get("model_id") != model or value.get("operation") != "video.generate"
                or type(value.get("count")) is not int or value["count"] != 1 or value.get("unit") != "credits"
                or "reason" not in value or "amount" not in value or "items" in value):
            return None
        if value.get("status") == "unknown" and value["amount"] is None and value["reason"] == "rate_unknown":
            return dict(unit="credits", amount=None, reason="rate_unknown")
        if (value.get("status") == "estimated" and value["reason"] is None and isinstance(value["amount"], str)
                and re.fullmatch(r"[0-9]+(?:[.][0-9]+)?", value["amount"])):
            return dict(unit="credits", amount=value["amount"])
        return None

    def payload(self, record):
        if record.request.get("price_ceiling") is not None:
            raise ValueError("unsupported_parameter")
        p = record.request
        generation = self.generation_payload(p)
        return {"request_id": record.video_task_id, "binding_id": p["binding_id"], "project_id": record.project_id,
                "organization_id": record.authority["organization_id"], "user_id": record.authority["user_id"],
                "generation": generation}

    def headers(self):
        return {"Authorization": "Bearer " + self.token}

    def defer(self, record, code):
        # Collection can persist an upload receipt before a later HTTP failure.
        # Never overwrite that durable progress with the caller's stale record.
        record = self.executor.tasks.get(record.video_task_id)
        state = dict(record.provider_state or {})
        state["next_poll_at"] = time.time() + 15
        return self.executor.tasks.update(record, provider_state=state,
            error=code.public() if isinstance(code, ChannelError) else channel_error({'error': code}, source='higgsfield').public())

    @staticmethod
    def _poll_cooldown(record) -> float:
        ref = record.dispatched_at or record.created_at
        if ref:
            try:
                from datetime import UTC, datetime
                dt = datetime.fromisoformat(ref.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                elapsed = (datetime.now(UTC) - dt.astimezone(UTC)).total_seconds()
                return 2.0 if elapsed < 60.0 else 3.0
            except ValueError:
                pass
        return 3.0

    def status(self, record, *, defer_collect: bool = False):
        if record.status in {"succeeded", "failed", "cancelled"}:
            return record
        if record.runtime_stage == "collecting" and (record.provider_state or {}).get("produced_media"):
            return record if defer_collect else self.collect_media(record)
        if record.request.get("gateway_profile") != self.profile:
            return self.defer(record, "higgsfield_binding_changed")
        if (record.provider_state or {}).get("next_poll_at", 0) > time.time():
            return record
        try:
            self.authorize(record.project_id, record.authority)
            if record.runtime_stage == "prepared" and not submitted(record):
                rejected = reject_pending(self.executor.tasks, record)
                if rejected is not None:
                    return rejected
                if not self.enabled:
                    return record
                payload = self.payload(record)
                # Persist intent before the network boundary. A lost response
                # is recovered by GET using this same domain identity.
                record = self.executor.tasks.update(record, runtime_stage='submission_unknown', status='running')
                response = self.client.post(self.url + "/v1/jobs", headers=self.headers(), json=payload)
            else:
                response = self.client.get(self.url + "/v1/jobs/" + record.video_task_id, headers=self.headers())
            check_response(response, "higgsfield", accepted=True if record.runtime_task_id else None)
            data = decode_receipt(response)
            if not data or data.get("request_id") != record.video_task_id or data.get("binding_id") != self.binding:
                raise ValueError("gateway_identity_mismatch")
            from ..generation_orders import higgsfield_observation
            latest = self.executor.tasks.get(record.video_task_id)
            identity = data.get("remote_id")
            stage, status = data.get("stage"), data.get("status")
            if not isinstance(stage, str) or not stage or status not in ("running", "completed", "failed"):
                raise ValueError("invalid_gateway_status")
            if identity is None:
                if (stage, status) not in (("submission_unknown", "running"), ("submitting", "running"),
                                            ("not_accepted", "failed")):
                    raise ValueError("gateway_identity_mismatch")
            elif (not isinstance(identity, str) or str(uuid.UUID(identity)) != identity
                  or stage in ("submission_unknown", "submitting", "not_accepted")):
                raise ValueError("gateway_identity_mismatch")
            state, events = higgsfield_observation(latest, data)
            if status == "completed" or stage == "original_only":
                if not isinstance(data.get("media"), dict) or not data["media"]:
                    raise ValueError("missing_gateway_media")
                if status == "completed" and stage != "completed":
                    raise ValueError("invalid_gateway_status")
            if (identity and data.get("stage") == "original_only"
                    and (data.get("lifecycle") or {}).get("generation") == "completed"
                    and data["media"].get("integrity") == "passed"
                    and data["media"].get("validation") == "mismatch"):
                data = {**data, "status": "completed"}
            cooldown = 0 if data["status"] == "completed" else self._poll_cooldown(latest)
            state.update(next_poll_at=(0 if cooldown == 0 else time.time() + cooldown))
            if data["status"] == "completed" and not state.get("generation_completed_at"):
                # This is the gateway's durable completed-result observation,
                # not the later Artifact commit or an invented provider timestamp.
                state.update(generation_completed_at=data.get("updated_at"),
                             generation_time_source="gateway_result_collected")
            target_stage = "collecting" if data["status"] == "completed" else data["stage"]
            if data["status"] == "completed":
                state["produced_media"] = data["media"]
            record = self.executor.tasks.update(latest, runtime_task_id=identity or "", status="running",
                runtime_stage=target_stage, provider_state=state, order_events=events,
                media=data["media"] if data["status"] == "completed" else latest.media,
                dispatched_at=data.get("created_at") if identity else None,
                error={"code": "submission_unknown", "message": "submission_unknown"} if data["stage"] == "submission_unknown" else None)
            if data["status"] == "failed":
                if (data.get("lifecycle") or {}).get("cancellation") == "confirmed":
                    return self.executor.tasks.update(record, status="cancelled", runtime_stage="cancelled")
                accepted = True if identity else None
                if not identity and data["stage"] == "not_accepted":
                    accepted = False
                return self.executor.tasks.update(record, status="failed",
                    error=channel_error(data, source='higgsfield', accepted=accepted).public())
            if data["status"] == "completed":
                if defer_collect:
                    return record
                return self.collect_media(record)
            return record
        except ChannelError as exc:
            return self.defer(record, exc)
        except (httpx.HTTPError, ValueError, KeyError, TypeError, OSError, PermissionError):
            return self.defer(record, "higgsfield_recovery_pending")

    def collect_media(self, record):
        with self.executor.tasks.task_lock(record.video_task_id):
            return self._collect_locked(record)

    def _collect_locked(self, record):
        latest = self.executor.tasks.get(record.video_task_id)
        if latest.status in {"succeeded", "failed", "cancelled"}:
            return latest
        if latest.request.get("gateway_profile") != self.profile:
            return self.defer(latest, "higgsfield_binding_changed")
        media = (latest.provider_state or {}).get("produced_media") or latest.media
        if not media:
            return self.status(latest, defer_collect=False)
        try:
            self.authorize(latest.project_id, latest.authority)
            from .higgsfield_artifact import collect
            return collect(self, latest, media)
        except (ChannelError, httpx.HTTPError, ValueError, KeyError, TypeError, OSError, PermissionError):
            from ..generation_orders import failed
            return failed(self.executor.tasks, latest)

    def result(self, record):
        from ..executor import ExecutionError
        record = self.status(record)
        if record.status != "succeeded" or not (record.provider_state or {}).get("content_ref"):
            raise ExecutionError("higgsfield_result_not_ready")
        return record

    def public_result(self, record):
        state = record.provider_state
        return {"task_id": record.video_task_id, "video_task_id": record.video_task_id, "status": record.status,
                "model": record.request["model"], "runtime_route": "higgsfield", "media": record.media,
                "content_ref": state["content_ref"], "download_path": state["download_path"],
                "quoted_credits": state.get("quoted_credits"), "input_digest": record.input_digest}
