"""Google Omni video adapter with explicit legacy Veo task recovery."""
from __future__ import annotations

import base64
from contextlib import closing, contextmanager
from datetime import UTC, datetime
import hashlib
import io
import json
import os
import sqlite3
import subprocess
import time
from urllib.parse import quote, urlsplit

import httpx
from PIL import Image, ImageOps

from .budget_catalog import budget_response, supports_quote
from ..generation_orders import matches_native
from ..native_orders import finish_download, has_download, transfer
from ..artifacts import ArtifactNotFound
from ..execution_fields import reject_pending, submitted
from ..channel_errors import ChannelError, check_response, channel_error
from ..tasks import TaskConflict

RATIOS = ["16:9", "9:16"]
RETIRED_MODELS = {
    "veo-3.1-lite-generate-preview",
    "veo-3.1-fast-generate-preview",
    "veo-3.1-generate-preview",
}
LEGACY_OMNI_MODELS = {
    "gemini-omni-1.1-flash",
}
DEFAULT_MODEL = "gemini-omni-1.2-flash"
MODELS = {DEFAULT_MODEL, *LEGACY_OMNI_MODELS, *RETIRED_MODELS}
VERSION = "google-channel-v1"
MAX_SOURCE_IMAGE_BYTES = 24 * 1024 * 1024
MAX_SOURCE_IMAGE_PIXELS = 16 * 1024 * 1024


class GoogleVideoAdapter:
    def __init__(self, executor):
        self.executor = executor
        self.channel_url = (os.getenv("VIDEO_GOOGLE_CHANNEL_URL") or os.getenv("IMAGE_GOOGLE_CHANNEL_URL") or "").rstrip("/")
        self.channel_token = (os.getenv("VIDEO_GOOGLE_CHANNEL_TOKEN") or os.getenv("IMAGE_GOOGLE_CHANNEL_TOKEN") or "").strip()
        self.model = os.getenv("GOOGLE_VIDEO_MODEL", DEFAULT_MODEL)
        self.enabled = bool(self.channel_url and len(self.channel_token) >= 32)
        self.profile = hashlib.sha256((self.channel_url + "\0" + VERSION).encode()).hexdigest()

    def configured(self):
        p = urlsplit(self.channel_url)
        return bool(
            self.enabled
            and p.scheme in {"http", "https"}
            and p.hostname
            and not (p.username or p.password or p.query or p.fragment)
            and self.model in MODELS
        )

    def capability(self):
        return {
            "route": "google",
            "provider": "google",
            "model": self.model,
            "models": [DEFAULT_MODEL],
            "enabled": self.enabled,
            "configured": self.configured(),
            "readiness": "not_checked",
            "verification_status": "not_recorded",
            "adapter_version": VERSION,
            "modes": ["text_to_video", "image_to_video"],
            "duration_seconds": {"minimum": 3, "maximum": 10},
            "aspect_ratios": RATIOS,
            "resolutions": ["720p"],
            "limit_scope": "team_provisional_admission",
            "poll": True,
            "callback": False,
            "cancel": False,
            "progress": "optional",
            "runtime_metrics": False,
        }

    @contextmanager
    def locked(self):
        self.executor.tasks.ensure_ready()
        with closing(sqlite3.connect(self.executor.tasks.root / "google-lock.db", timeout=120)) as conn:
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                yield

    def source(self, project_id, artifact_id):
        asset = self.executor.artifacts.get(artifact_id, project_id)
        if asset.size > MAX_SOURCE_IMAGE_BYTES:
            raise ValueError("source_size_exceeded")
        data = self.executor.artifacts.content_path(asset).read_bytes()
        if len(data) != asset.size or hashlib.sha256(data).hexdigest() != asset.sha256:
            raise ValueError("source_integrity_failed")
        try:
            with Image.open(io.BytesIO(data)) as im:
                if im.format not in {"PNG", "JPEG", "WEBP"} or getattr(im, "n_frames", 1) != 1:
                    raise ValueError
                if im.width * im.height > MAX_SOURCE_IMAGE_PIXELS:
                    raise ValueError
                mime = Image.MIME[im.format]
                im.verify()
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                width, height = ImageOps.exif_transpose(im).size
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ValueError("source_integrity_failed") from exc
        return data, {"sha256": asset.sha256, "width": width, "height": height, "mime": mime}

    def normalize(self, *, project_id, model, prompt, duration_seconds, aspect_ratio,
                  references, mode=None, resolution=None, quality_profile=None):
        if quality_profile is not None:
            raise ValueError("unsupported_parameter")
        model = model or self.model
        if model not in MODELS:
            raise ValueError("model_route_mismatch")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 16000:
            raise ValueError("invalid_prompt")
        legacy = model in RETIRED_MODELS
        if type(duration_seconds) is not int or not (1 <= duration_seconds <= 15 if legacy else 3 <= duration_seconds <= 10):
            raise ValueError("unsupported_duration")
        resolved_duration = (4 if duration_seconds <= 5 else (6 if duration_seconds <= 6 else 8)) if legacy else duration_seconds
        if not isinstance(references, dict) or set(references) - {"images", "videos", "audios"}:
            raise ValueError("invalid_references")
        refs = {k: references.get(k, []) for k in ("images", "videos", "audios")}
        if any(not isinstance(v, list) for v in refs.values()) or refs["videos"] or refs["audios"] or len(refs["images"]) > 1:
            raise ValueError("unsupported_references")
        resolved_mode = "image_to_video" if refs["images"] else "text_to_video"
        if mode is not None and mode != resolved_mode:
            raise ValueError("mode_reference_mismatch")
        resolution = resolution or "720p"
        if resolution not in ({"480p", "720p", "1080p"} if legacy else {"720p"}):
            raise ValueError("unsupported_resolution")
        resolved_resolution = "720p" if resolution == "480p" else resolution
        info = None
        if refs["images"]:
            ref = refs["images"][0]
            if not isinstance(ref, dict) or set(ref) != {"artifact_id", "purpose"} or ref["purpose"] not in {"first_frame", "reference"}:
                raise ValueError("first_frame_reference_required")
            _, info = self.source(project_id, ref["artifact_id"])
            aspect_ratio = aspect_ratio or ("9:16" if info["height"] > info["width"] else "16:9")
        else:
            aspect_ratio = aspect_ratio or "16:9"
        if aspect_ratio not in RATIOS:
            raise ValueError("unsupported_aspect_ratio")
        request = dict(
            project_id=project_id,
            model=model,
            prompt=prompt.strip(),
            duration_seconds=resolved_duration,
            aspect_ratio=aspect_ratio,
            references=refs,
            mode=resolved_mode,
            resolution=resolved_resolution,
            route="google",
            source=info,
            endpoint_profile_id=self.profile,
        )
        digest = "sha256:" + hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        return request, digest

    def _resolve_actor(self, project_id):
        from ..delivery import CALLER, authorize
        caller = CALLER.get() or {}
        if not caller.get("user_id") or not caller.get("organization_id"):
            raise ChannelError("unauthorized", source="google", accepted=False)
        if not os.environ.get("VIDEO_PROJECT_SERVICE_URL") or not os.environ.get("VIDEO_PROJECT_SERVICE_TOKEN"):
            raise ChannelError("channel_unavailable", source="google", accepted=False)
        try:
            return authorize(self.executor.client, project_id)
        except PermissionError:
            raise ChannelError("project_access_denied", source="google", accepted=False) from None

    def payload(self, request):
        value = {key: request[key] for key in ("prompt", "duration_seconds", "resolution", "aspect_ratio", "mode")}
        if request["mode"] == "image_to_video":
            data, info = self.source(request["project_id"], request["references"]["images"][0]["artifact_id"])
            if info != request["source"]:
                raise ValueError("source_integrity_failed")
            value["image"] = {"mime_type": info["mime"], "data": base64.b64encode(data).decode()}
        return value

    def budget(self, actor, args, basis):
        """Use declared reference counts only. Never open the first frame."""
        refs = args.get("references") or {}
        images = refs.get("images", [])
        if (set(refs) - {"images", "videos", "audios"} or refs.get("videos") or refs.get("audios")
                or len(images) > 1 or args.get("quality_profile") is not None):
            raise ValueError("unsupported_references")
        if len(args["prompt"]) > 16000:
            raise ValueError("invalid_prompt")
        if images and (not isinstance(images[0], dict) or set(images[0]) != {"artifact_id", "purpose"}
                       or images[0]["purpose"] not in ("reference", "first_frame") or not images[0]["artifact_id"]):
            raise ValueError("first_frame_reference_required")
        mode = "image_to_video" if images else "text_to_video"
        model = args.get("model") or self.model
        if (model != DEFAULT_MODEL or args.get("mode") not in (None, mode)
                or args.get("resolution") not in (None, "720p")
                or args.get("aspect_ratio") not in (None, *RATIOS)
                or not 3 <= basis["duration_seconds"] <= 10):
            raise ValueError("unsupported_parameter")
        spec = dict(duration_seconds=basis["duration_seconds"], mode=mode,
                    resolution="720p", reference_count=len(images))
        if args.get("aspect_ratio") or not images:
            spec["aspect_ratio"] = args.get("aspect_ratio") or "16:9"
        basis.update(spec, model=model)
        if not self.configured():
            return None
        def read(data):
            response = self.executor.client.post(self.channel_url + "/v1/budget",
                headers={"Authorization": "Bearer " + self.channel_token,
                         "X-Organization-Id": actor["organization_id"], "X-Caller-Id": "video-mcp"},
                json=data, timeout=3, follow_redirects=False)
            check_response(response, "google", accepted=False)
            return budget_response(response, "google", data["action"])

        catalog = read(dict(action="list", operation="video.generate"))
        rows = catalog.get("models") if isinstance(catalog, dict) else None
        if (not supports_quote(rows, model, "video.generate", "USD", spec)
                or catalog.get("source") != "google"):
            return None
        return read(dict(action="quote", operation="video.generate", model_id=model, count=1, spec=spec))

    def preflight(self, request, channel_account_id=None):
        if not self.configured():
            raise ChannelError("channel_unavailable", source="google", accepted=False)
        actor = self._resolve_actor(request["project_id"])
        response = self.executor.client.post(self.channel_url + "/v1/video-preflight",
            headers={"Authorization": "Bearer " + self.channel_token,
                     "X-Organization-Id": actor["organization_id"], "X-Caller-Id": "video-mcp"},
            json={"model_id": request["model"], "payload": self.payload(request),
                  "account_id": channel_account_id}, timeout=30)
        check_response(response, "google", accepted=False)
        result = response.json()
        if (not isinstance(result, dict) or result.get("schema_version") != 1 or result.get("channel_id") != "google"
                or result.get("model_id") != request["model"] or type(result.get("can_submit")) is not bool):
            raise ChannelError("provider_protocol_error", source="google", accepted=False)
        return result

    def generate(self, *, idempotency_key, channel_account_id=None, **kwargs):
        request, digest = self.normalize(**kwargs)
        provider_state = {}
        if channel_account_id is not None:
            provider_state["channel_account_id"] = str(channel_account_id)
        with self.locked():
            old = self.executor.tasks.find_idempotency(request["project_id"], idempotency_key)
            if old:
                if old.input_digest != digest:
                    raise TaskConflict("idempotency_conflict")
                actor = self._resolve_actor(request["project_id"])
                if not old.authority or any(old.authority.get(k) != actor.get(k) for k in ("user_id", "organization_id")):
                    raise TaskConflict("idempotency_conflict")
                old_state = old.provider_state or {}
                if (old_state.get("channel_account_id") != provider_state.get("channel_account_id")):
                    raise TaskConflict("idempotency_conflict")
                return old
            if request["model"] in RETIRED_MODELS or request["model"] in LEGACY_OMNI_MODELS:
                raise ChannelError("model_retired", source="google", accepted=False)
            if not self.enabled or not self.configured():
                raise ChannelError("channel_unavailable", source="google", accepted=False)
            self.executor.require_channel("google", request["model"])
            actor = self._resolve_actor(request["project_id"])
            provider_state["organization_id"] = actor["organization_id"]
            rec = self.executor.tasks.create(
                project_id=request["project_id"],
                idempotency_key=idempotency_key,
                input_digest=digest,
                request=request,
                runtime_task_id="",
                status="queued",
                authority=actor,
            )
            rec = self.executor.tasks.update(
                rec,
                service="google",
                runtime_route="google",
                runtime_version=VERSION,
                runtime_stage="prepared",
                provider_state=provider_state,
            )
            try:
                return self.submit(rec)
            except ChannelError:
                raise
            except (OSError, ValueError):
                return self.error(rec, "source_integrity_failed", terminal=True)

    def save(self, rec, **values):
        return self.executor.tasks.update(rec, **values)

    @staticmethod
    def call_error(body, fallback="provider_call_failed"):
        if not body.get("error") and not body.get("reason_code"):
            return ChannelError(fallback, source="google", accepted=body.get("accepted"))
        return channel_error(body, source="google", accepted=body.get("accepted"))

    def observe(self, rec, body):
        state = dict(rec.provider_state or {})
        for key in ("pricing", "usage", "settlement", "settlement_details"):
            if isinstance(body.get(key), dict):
                state[key] = body[key]
        return self.save(rec, provider_state=state)

    def error(self, rec, code, *, terminal=False, stage=None, delay=30):
        state = dict(rec.provider_state or {})
        state["next_poll_at"] = time.time() + delay
        return self.save(
            rec,
            status="failed" if terminal else "running",
            error=code.public() if isinstance(code, ChannelError) else ChannelError(code, source="google").public(),
            provider_state=state,
            runtime_stage=stage or ("failed" if terminal else rec.runtime_stage),
        )

    def _headers(self, rec):
        state = rec.provider_state or {}
        org = state.get("organization_id") or (rec.authority or {}).get("organization_id") or ""
        return {
            "Authorization": "Bearer " + self.channel_token,
            "X-Organization-Id": str(org),
            "X-Caller-Id": "video-mcp",
        }

    def submit(self, rec):
        rejected = reject_pending(self.executor.tasks, rec)
        if rejected is not None:
            return rejected
        p = rec.request
        if not self.enabled:
            return rec
        state = dict(rec.provider_state or {})
        if p["model"] in RETIRED_MODELS:
            return self.error(rec, "model_retired", terminal=True)
        payload = self.payload(p)
        rec = self.save(rec, status="running", runtime_stage="submitting")
        try:
            r = self.executor.client.post(
                self.channel_url + "/v1/calls",
                headers=self._headers(rec),
                json={
                    "idempotency_key": rec.video_task_id,
                    "task_id": rec.video_task_id,
                    "model_id": p["model"],
                    "capability": "video",
                    "payload": payload,
                    "account_id": state.get("channel_account_id"),
                },
                timeout=60,
            )
            check_response(r, "google")
            body = r.json()
            call_id = body["call_id"]
            if not isinstance(call_id, str) or not call_id:
                raise ValueError("invalid_call_id")
            rec = self.save(rec, runtime_task_id=call_id, dispatched_at=datetime.now(UTC).isoformat())
            rec = self.observe(rec, body)
            if body.get("accepted") is False or body.get("state") in {"rejected", "failed"}:
                return self.error(rec, self.call_error(body), terminal=True)
            if body.get("accepted") is None or body.get("state") == "acceptance_unknown":
                return self.save(
                    rec,
                    runtime_task_id=call_id,
                    runtime_stage="submission_unknown",
                    dispatched_at=datetime.now(UTC).isoformat(),
                    error=self.call_error(body, "submission_unknown").public(),
                )
        except ChannelError as exc:
            return self.error(rec, exc, terminal=exc.accepted is False or exc.http_status in {400, 401, 403, 404, 409, 422},
                              stage="submission_unknown" if exc.accepted is not False and (exc.http_status or 500) >= 500 else None)
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return self.error(rec, "submission_unknown", stage="submission_unknown")
        return self.save(
            rec,
            runtime_task_id=call_id,
            runtime_stage="remote_pending",
            dispatched_at=datetime.now(UTC).isoformat(),
            error=None,
        )

    def output_path(self, rec):
        return self.executor.tasks.root / (rec.video_task_id + ".google.mp4")

    def status(self, record, *, defer_collect: bool = False):
        with self.locked():
            rec = self.executor.tasks.get(record.video_task_id)
            if rec.status in {"succeeded", "failed", "cancelled"}:
                return rec
            if rec.request.get("endpoint_profile_id") != self.profile:
                return self.error(rec, "provider_configuration_changed", delay=300)
            state = dict(rec.provider_state or {})
            if rec.dispatched_at and (datetime.now(UTC) - datetime.fromisoformat(rec.dispatched_at)).total_seconds() > 86400:
                return self.error(rec, "observation_window_exceeded", terminal=True)
            if time.time() < state.get("next_poll_at", 0):
                return rec
            if rec.runtime_stage == "prepared" and not submitted(rec):
                try:
                    return self.submit(rec)
                except (OSError, ValueError):
                    return self.error(rec, "source_integrity_failed", terminal=True)
            output = self.output_path(rec)
            if output.exists() and state.get("result_sha256"):
                return self.collect(rec, state)
            try:
                path = (
                    "/v1/calls/" + quote(rec.runtime_task_id, safe="")
                    if rec.runtime_task_id
                    else "/v1/calls/by-idempotency/" + quote(rec.video_task_id, safe="")
                )
                r = self.executor.client.get(self.channel_url + path, headers=self._headers(rec), timeout=30)
                if r.status_code == 404 and not rec.runtime_task_id:
                    return self.error(rec, "submission_unknown", stage="submission_unknown", delay=60)
                check_response(r, "google")
                data = r.json()
                if rec.runtime_task_id and data.get("call_id", rec.runtime_task_id) != rec.runtime_task_id:
                    return self.error(rec, "provider_protocol_error")
                rec = self.observe(rec, data)
                state = dict(rec.provider_state or {})
                if not rec.runtime_task_id and isinstance(data.get("call_id"), str):
                    rec = self.save(rec, runtime_task_id=data["call_id"])
                cstate = data.get("state")
                if data.get("accepted") is False or cstate in {"rejected", "failed"}:
                    return self.error(rec, self.call_error(data), terminal=True)
                if cstate in {"acceptance_unknown", "queued", "in_queue", "in_progress"}:
                    state["poll_count"] = int(state.get("poll_count", 0)) + 1
                    delay = min(3, 2 ** min(2, state["poll_count"]))
                    state["next_poll_at"] = time.time() + delay
                    return self.save(rec, provider_state=state, status="running",
                                     error=self.call_error(data).public() if data.get("error") else None,
                                     runtime_stage="submission_unknown" if cstate == "acceptance_unknown" else "remote_pending")
                if cstate != "completed":
                    return self.error(rec, "provider_protocol_error")
                state.update(next_poll_at=0, progress=100)
                saved = self.save(rec, runtime_stage="collecting", provider_state=state)
                if defer_collect:
                    return saved
                return self.collect(saved, state)
            except ChannelError as exc:
                return self.error(rec, exc)
            except (httpx.HTTPError, ValueError, TypeError, KeyError, OSError):
                return self.error(rec, "provider_protocol_error")

    def collect(self, rec, state):
        output = self.output_path(rec)
        try:
            if not has_download(self.executor.tasks, rec):
                pending = output.with_suffix(".part")
                digest, count = hashlib.sha256(), 0
                with self.executor.client.stream(
                    "GET",
                    self.channel_url + "/v1/calls/" + quote(rec.runtime_task_id, safe="") + "/result",
                    headers=self._headers(rec),
                    timeout=180,
                ) as response:
                    check_response(response, "google")
                    with pending.open("wb") as f:
                        for chunk in response.iter_bytes():
                            count += len(chunk)
                            if count > 1024 ** 3:
                                raise ValueError("result_size_exceeded")
                            digest.update(chunk)
                            f.write(chunk)
                        f.flush()
                        os.fsync(f.fileno())
                if not count:
                    raise ValueError("result_integrity_failed")
                rec = finish_download(self.executor.tasks, rec, pending, digest.hexdigest())
                state = dict(rec.provider_state)
            with output.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != state["result_sha256"]:
                    return self.error(rec, "result_integrity_failed", terminal=True)
            media = self.executor.grok.probe(output)
            if not matches_native(rec, media):
                return transfer(self.executor.tasks, rec, media, mismatch=True)
            artifact_id = "art_" + hashlib.sha256(rec.video_task_id.encode()).hexdigest()[:32]
            try:
                asset = self.executor.artifacts.get(artifact_id, rec.project_id)
                if asset.sha256 != state["result_sha256"]:
                    raise ValueError("result_integrity_failed")
            except ArtifactNotFound:
                with output.open("rb") as f:
                    asset = self.executor.artifacts.create_from_chunks(
                        project_id=rec.project_id,
                        operation="google",
                        filename="google.mp4",
                        media_type="video/mp4",
                        artifact_id=artifact_id,
                        chunks=iter(lambda: f.read(1024 * 1024), b""),
                        expected_sha256=state["result_sha256"],
                    )
            state["next_poll_at"] = 0
            rec = self.save(rec, artifact_id=asset.artifact_id, provider_state=state)
            return transfer(self.executor.tasks, rec, media)
        except ChannelError as exc:
            return self.error(self.executor.tasks.get(rec.video_task_id), exc, terminal=True, stage="collection_failed")
        except (OSError, ValueError, KeyError, TypeError, StopIteration, ZeroDivisionError, httpx.HTTPError, subprocess.SubprocessError):
            return self.error(self.executor.tasks.get(rec.video_task_id), "result_collection_failed", terminal=True, stage="collection_failed")

    def collect_media(self, record):
        with self.locked():
            rec = self.executor.tasks.get(record.video_task_id)
            if rec.status in {"succeeded", "failed", "cancelled"}:
                return rec
            return self.collect(rec, dict(rec.provider_state or {}))

    def result(self, record):
        rec = self.status(record)
        if rec.status != "succeeded" or not rec.artifact_id:
            from ..executor import ExecutionError
            raise ExecutionError("video task has not succeeded")
        return rec
