from __future__ import annotations

import base64
import hashlib
import io
import wave
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
import time
import uuid
from contextlib import nullcontext
from datetime import UTC, datetime
from urllib.parse import urlsplit

import httpx
from PIL import Image

from ..artifacts import MAX_ARTIFACT_BYTES, ArtifactError, ArtifactNotFound
from ..generation_orders import matches_native
from ..native_orders import finish_download, has_download, staged_path, transfer
from ..channel_errors import ChannelError, channel_error, check_response
from ..tasks import TaskConflict, TaskRecord


FAL_PUBLIC_MODEL = "minimax-h3-ref2va"
FAL_MODEL_ID = "minimax/h3/reference-to-video"
FAL_SD2_PUBLIC_MODEL = "bytedance-seedance-2.0-reference-to-video"
FAL_SD2_MODEL_ID = "bytedance/seedance-2.0/reference-to-video"
FAL_LIP_PUBLIC_MODEL = "minimax-h3-max-lip-sync"
FAL_LIP_MODEL_ID = "minimax/h3-max/lip-sync/image-to-video"
FAL_QUEUE_MODEL_ID = "minimax/h3"
FAL_RUNTIME_VERSION = "video-fal-adapter-v0.2.2"
FAL_GATEWAY_RUNTIME_VERSION = "video-fal-gateway-v0.1.0"
FAL_CHANNEL_RUNTIME_VERSION = "fal-channel-v1"
FAL_RESOLUTION = "480P"
FAL_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,255}")
MAX_FAL_IMAGE_BYTES = 20 * 1024 * 1024
MAX_FAL_VIDEO_BYTES = 256 * 1024 * 1024
MAX_FAL_AUDIO_BYTES = 15 * 1024 * 1024
FAL_ASPECT_RATIOS = {"adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"}


class FalError(RuntimeError):
    pass


class FalAdapter:
    """Server-side fal Queue adapter; provider credentials never enter public records."""

    def __init__(self, executor) -> None:
        self.executor = executor
        self.key = os.environ.get("FAL_KEY", "").strip()
        self.gateway_url = os.environ.get("FAL_GATEWAY_URL", "").rstrip("/")
        self.gateway_token = os.environ.get("FAL_GATEWAY_TOKEN", "").strip()
        self.base_url = self._origin(
            os.environ.get("FAL_QUEUE_BASE_URL", "https://queue.fal.run")
        )
        self.profile = hashlib.sha256((self.gateway_url or self.base_url).encode()).hexdigest()
        self.model_id = FAL_MODEL_ID
        self.runtime_version = FAL_CHANNEL_RUNTIME_VERSION
        self.resolution = FAL_RESOLUTION

    @staticmethod
    def _origin(value: str) -> str:
        parsed = urlsplit(value.strip())
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("fal origins must be absolute HTTPS origins")
        try:
            port = parsed.port
        except ValueError as error:
            raise ValueError("fal origin has an invalid port") from error
        host = parsed.hostname.lower()
        return f"https://{host}" if port in {None, 443} else f"https://{host}:{port}"

    def connected(self) -> bool:
        return bool(self.gateway_url and self.gateway_token)

    def channel_capabilities(self) -> dict | None:
        """Read the channel's declared directory; never use it to authorize a call."""
        if not self.connected():
            return None
        try:
            with httpx.Client(timeout=3, follow_redirects=False, trust_env=False) as client:
                response = client.get(self.gateway_url + "/v1/capabilities", headers={
                    "Authorization": "Bearer " + self.gateway_token,
                    "X-Caller-Id": "video-mcp",
                })
            if response.status_code != 200 or len(response.content) > 256 * 1024:
                return None
            data = response.json()
        except (httpx.HTTPError, ValueError, TypeError):
            return None
        if (not isinstance(data, dict) or data.get("schema_version") != 1
                or data.get("channel_id") != "fal" or not isinstance(data.get("version"), str)
                or not isinstance(data.get("capabilities"), list)
                or len(data["capabilities"]) > 64):
            return None
        seen = set()
        for item in data["capabilities"]:
            if not isinstance(item, dict):
                return None
            capability_id = item.get("capability_id")
            if (not isinstance(capability_id, str) or capability_id in seen
                    or item.get("type") != "video"
                    or item.get("execution_state") not in {"catalog_only", "adapter_connected_unverified"}
                    or not isinstance(item.get("model_id"), str)
                    or not isinstance(item.get("endpoint_id"), str)
                    or not item["endpoint_id"].startswith(item["model_id"] + "/")
                    or not isinstance(item.get("display_name"), str)
                    or not isinstance(item.get("output_resolutions", []), list)):
                return None
            seen.add(capability_id)
            if (item["model_id"] == "minimax/h3-max" and item["execution_state"] != "catalog_only"
                    and item["endpoint_id"] != FAL_LIP_MODEL_ID):
                # A directory file cannot silently enable a paid adapter.
                return None
            card_fields = ("card_group", "card_title", "input_summary", "output_summary")
            if any(field in item for field in card_fields):
                if (not all(isinstance(item.get(field), str) and item[field] and len(item[field]) <= 160
                            for field in card_fields)
                        or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,127}", item["card_group"])):
                    return None
            source = item.get("source_url")
            if source is not None:
                if not isinstance(source, str):
                    return None
                parsed = urlsplit(source)
                try:
                    source_port = parsed.port
                except ValueError:
                    return None
                expected = {"/models/" + item["endpoint_id"] + "/api"}
                if item["model_id"] == "minimax/h3":
                    expected.add("/minimax-h3")
                if (parsed.scheme != "https" or parsed.hostname != "fal.ai"
                        or source_port not in {None, 443} or parsed.username
                        or parsed.password or parsed.query or parsed.fragment or parsed.path not in expected):
                    return None
        return data

    def _gateway_headers(self, organization_id: str) -> dict[str, str]:
        if not self.gateway_url or not self.gateway_token or not organization_id:
            raise FalError("fal_gateway_not_configured")
        return {"Authorization": "Bearer " + self.gateway_token,
                "X-Organization-Id": organization_id, "X-Caller-Id": "video-mcp", "Content-Type": "application/json"}

    @staticmethod
    def _gateway_record(record: TaskRecord) -> bool:
        return record.runtime_version in {FAL_GATEWAY_RUNTIME_VERSION, FAL_CHANNEL_RUNTIME_VERSION}

    @staticmethod
    def _channel_record(record: TaskRecord) -> bool:
        return record.runtime_version == FAL_CHANNEL_RUNTIME_VERSION

    def _gateway_task_path(self, record: TaskRecord) -> str:
        return ('/v1/calls/' if self._channel_record(record) else '/v1/submissions/') + record.runtime_task_id

    def authorize_record(self, record: TaskRecord) -> None:
        if not self._gateway_record(record):
            return
        from ..delivery import authorize
        actor = authorize(self.executor.client, record.project_id)
        if actor["organization_id"] != record.request.get("organization_id"):
            raise PermissionError("fal_organization_access_denied")

    def _headers(self) -> dict[str, str]:
        if not self.key:
            raise FalError("provider_auth_not_configured")
        return {"Authorization": f"Key {self.key}", "Content-Type": "application/json"}

    def _request_url(self, suffix: str = "") -> str:
        return f"{self.base_url}/{self.model_id}{suffix}"

    def _queue_url(self, request_id: str, suffix: str = "") -> str:
        return f"{self.base_url}/{FAL_QUEUE_MODEL_ID}/requests/{request_id}{suffix}"

    @staticmethod
    def _safe_error(code: str, message: str) -> dict[str, object]:
        return {"code": code, "message": message, 'source': 'fal',
                'retryable': code in {'provider_rate_limited', 'provider_unavailable', 'submission_unconfirmed'}}

    @classmethod
    def _response_error(cls, response: httpx.Response, *, submission: bool = False) -> dict[str, str]:
        if response.status_code in {401, 403}:
            return cls._safe_error("provider_auth_failed", "fal rejected the configured API credential")
        if response.status_code == 429:
            return cls._safe_error("provider_rate_limited", "fal temporarily rate limited the request")
        if response.status_code in {400, 404, 409, 422}:
            return cls._safe_error("provider_rejected", "fal rejected the submitted request")
        return cls._safe_error(
            "submission_unconfirmed" if submission else "provider_failed",
            "fal did not return a confirmed provider response",
        )

    @staticmethod
    def _channel_error(data, *, status=None, accepted=None, fallback='provider_failed'):
        error = channel_error(data, source='fal', http_status=status, accepted=accepted)
        if error.code == 'channel_http_error':
            code = {400: 'provider_invalid_request', 401: 'provider_auth_failed', 402: 'provider_quota_exhausted',
                    403: 'provider_auth_failed', 404: 'provider_model_unavailable', 422: 'provider_invalid_request',
                    429: 'provider_rate_limited'}.get(status, fallback)
            error = ChannelError(code, source='fal', http_status=status, accepted=accepted)
        return error.public()

    @staticmethod
    def _response_body(response):
        try:
            if len(response.content) <= 65536:
                value = response.json()
                if isinstance(value, dict):
                    return value
        except (ValueError, TypeError):
            pass
        return {}

    @staticmethod
    def _data_uri(media_type: str, payload: bytes, maximum: int) -> str:
        if not payload or len(payload) > maximum:
            raise ValueError("fal reference exceeds the approved size limit")
        return f"data:{media_type};base64,{base64.b64encode(payload).decode('ascii')}"

    @staticmethod
    def _reference_duration(payload: bytes, suffix: str) -> float:
        with tempfile.TemporaryDirectory() as directory:
            temp = os.path.join(directory, "reference" + suffix)
            with open(temp, "wb") as output:
                output.write(payload)
            try:
                probe = subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration",
                        "-of",
                        "json",
                        temp,
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                duration = float(json.loads(probe.stdout)["format"]["duration"])
            except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as error:
                raise ArtifactError("timed reference metadata is invalid") from error
        if not 2 <= duration <= 15:
            raise ArtifactError("timed fal references must be between 2 and 15 seconds")
        return duration

    def _artifact_data_uri(self, artifact, maximum: int, *, timed: bool = False) -> tuple[str, float | None]:
        content = self.executor.artifacts.content_path(artifact).read_bytes()
        if len(content) != artifact.size or hashlib.sha256(content).hexdigest() != artifact.sha256:
            raise ArtifactError("artifact content does not match its immutable metadata")
        duration = self._reference_duration(content, os.path.splitext(artifact.filename)[1]) if timed else None
        return self._data_uri(artifact.media_type, content, maximum), duration

    @staticmethod
    def _check_spec(model, prompt, duration_seconds, aspect_ratio, references):
        if model not in {FAL_PUBLIC_MODEL, FAL_SD2_PUBLIC_MODEL, FAL_LIP_PUBLIC_MODEL}:
            raise ValueError("model is not enabled for route fal")
        if not prompt.strip() or not (4 if model == FAL_SD2_PUBLIC_MODEL else 5) <= duration_seconds <= 15:
            raise ValueError("prompt or duration_seconds is invalid for route fal")
        images = references.get("images", [])
        videos = references.get("videos", [])
        audios = references.get("audios", [])
        if len(images) > 9 or len(videos) > 3 or len(audios) > 3:
            raise ValueError("fal supports at most nine images, three videos, and three audio references")
        reference_count = len(images) + len(videos) + len(audios)
        if reference_count > 12:
            raise ValueError("fal supports at most twelve references in total")
        if not reference_count:
            raise ValueError("fal reference-to-video requires at least one reference")
        if aspect_ratio not in FAL_ASPECT_RATIOS:
            raise ValueError("aspect_ratio is invalid for fal reference-to-video")
        if model == FAL_SD2_PUBLIC_MODEL and aspect_ratio == "adaptive":
            raise ValueError("adaptive aspect ratio is not supported for fal Seedance")
        if model == FAL_SD2_PUBLIC_MODEL and not (images or videos):
            raise ValueError("fal Seedance needs an image or video reference")
        if model == FAL_LIP_PUBLIC_MODEL:
            if len(images) != 1 or len(audios) != 1 or videos:
                raise ValueError("lip sync requires exactly one image and one audio, without video references")
            if aspect_ratio != "adaptive":
                raise ValueError("lip sync derives its aspect ratio from the input image; use adaptive")

    def budget(self, actor, args, basis):
        from ..imports import UUID7
        model = args.get("model") or FAL_PUBLIC_MODEL
        lip = model == FAL_LIP_PUBLIC_MODEL
        refs = args.get("references") or {}
        aspect = args.get("aspect_ratio") or ("adaptive" if lip else "16:9")
        mode = "lip_sync" if lip else "reference_to_video"
        if args.get("mode") not in (None, mode) or args.get("quality_profile") not in (None, "du-0"):
            raise ValueError("unsupported_parameter")
        if set(refs) - {"images", "videos", "audios"}:
            raise ValueError("invalid_references")
        self._check_spec(model, args["prompt"], basis["duration_seconds"], aspect, refs)
        for values in refs.values():
            for ref in values:
                if not isinstance(ref, dict) or set(ref) != {"artifact_id", "purpose"}:
                    raise ValueError("invalid_reference")
                fixed = ref["artifact_id"]
                if (not isinstance(fixed, str) or not fixed.startswith("vfa1_") or not UUID7.fullmatch(fixed[5:])
                        or not isinstance(ref["purpose"], str) or not ref["purpose"].strip()):
                    raise ValueError("invalid_reference")
        resolution = args.get("resolution")
        supported = {FAL_PUBLIC_MODEL: (None,), FAL_SD2_PUBLIC_MODEL: (None, "480p", "720p"),
                     FAL_LIP_PUBLIC_MODEL: (None, "480p", "768p")}
        if resolution not in supported[model]:
            raise ValueError("invalid_resolution")
        resolution = resolution or ("768p" if lip else "720p" if model == FAL_SD2_PUBLIC_MODEL else self.resolution)
        basis.update(model=model, mode=mode, aspect_ratio=aspect, resolution=resolution)
        if not self.connected():
            return None
        provider = (FAL_LIP_MODEL_ID if lip else FAL_SD2_MODEL_ID if model == FAL_SD2_PUBLIC_MODEL
                    else self.model_id)
        operation = "video.transform.lip_sync" if lip else "video.generate.reference"
        spec = {kind + "_count": len(refs.get(kind + "s", [])) for kind in ("image", "video", "audio")}
        spec["resolution"] = resolution.upper() if lip else resolution
        # Only measured audio duration is billable for lip sync. Never read the WAV for a quote.
        if not lip:
            spec["duration_seconds"] = basis["duration_seconds"]
        headers = self._gateway_headers(actor["organization_id"])

        def read(action, **fields):
            response = self.executor.client.post(self.gateway_url + "/v1/budget", headers=headers,
                json=dict(action=action, operation=operation, **fields), timeout=3, follow_redirects=False)
            check_response(response, "fal", accepted=False)
            try:
                value = response.json()
            except ValueError:
                return None
            return value if isinstance(value, dict) and value.get("source") == "fal" else None

        rows = (read("list") or {}).get("models")
        if not isinstance(rows, list) or not any(
                isinstance(row, dict) and row.get("model_id") == provider and row.get("operation") == operation
                and row.get("unit") == "USD" and all(isinstance(row.get(k), list) and v in row[k]
                                                    for k, v in spec.items()) for row in rows):
            return None
        value = read("quote", model_id=provider, count=1, spec=spec)
        if (not value or value.get("model_id") != provider or value.get("operation") != operation
                or value.get("unit") != "USD" or type(value.get("count")) is not int or value["count"] != 1
                or "amount" not in value or "reason" not in value or "items" in value):
            return None
        amount = value["amount"]
        if value.get("status") == "unknown" and amount is None and value["reason"] in (
                "pricing_review_required", "provider_usage_required", "audio_duration_unknown"):
            return dict(unit="USD", amount=None, reason_code=value["reason"])
        if (not lip and value.get("status") == "estimated" and value["reason"] is None
                and isinstance(amount, str) and re.fullmatch(r"[0-9]+(?:[.][0-9]+)?", amount)):
            return dict(unit="USD", amount=amount)
        return None

    def normalize(
        self,
        *,
        project_id: str,
        model: str,
        prompt: str,
        duration_seconds: int,
        aspect_ratio: str,
        references: dict[str, list[dict[str, str]]],
    ) -> tuple[dict[str, object], str]:
        self._check_spec(model, prompt, duration_seconds, aspect_ratio, references)
        images, videos, audios = (references.get(key, []) for key in ("images", "videos", "audios"))
        normalized: dict[str, list[dict[str, str]]] = {"images": [], "videos": [], "audios": []}
        for kind, items, prefix in (
            ("images", images, "image/"),
            ("videos", videos, "video/"),
            ("audios", audios, "audio/"),
        ):
            for item in items:
                artifact = self.executor.artifacts.get(item["artifact_id"], project_id)
                purpose = item.get("purpose", "").strip()
                if not artifact.media_type.startswith(prefix) or not purpose:
                    raise ValueError(f"invalid {kind} reference")
                normalized[kind].append(
                    {"artifact_id": artifact.artifact_id, "purpose": purpose}
                )

        request: dict[str, object] = {
            "project_id": project_id,
            "model": model,
            "prompt": prompt.strip(),
            "duration_seconds": duration_seconds,
            "aspect_ratio": aspect_ratio,
            "references": normalized,
            "route": "fal",
        }
        if model == FAL_LIP_PUBLIC_MODEL:
            self._lip_sync_payload(request)
            request.update(mode="lip_sync", endpoint_id=FAL_LIP_MODEL_ID,
                           prompt_usage="task_description_only")
        canonical = json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return request, "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()

    def _lip_sync_payload(self, request: dict) -> dict[str, object]:
        """Validate actual immutable media before task persistence or reservation."""
        refs = request["references"]
        image = self.executor.artifacts.get(refs["images"][0]["artifact_id"], request["project_id"])
        audio = self.executor.artifacts.get(refs["audios"][0]["artifact_id"], request["project_id"])
        if audio.media_type != "audio/wav":
            raise ValueError("lip sync initially requires PCM WAV audio for measured billing")
        image_uri, _ = self._artifact_data_uri(image, MAX_FAL_IMAGE_BYTES)
        with Image.open(io.BytesIO(base64.b64decode(image_uri.split(",", 1)[1]))) as im:
            if not 0.4 <= im.width / im.height <= 2.5:
                raise ValueError("lip sync image aspect ratio must be between 0.4 and 2.5")
            im.verify()
        audio_uri, seconds = self._artifact_data_uri(audio, MAX_FAL_AUDIO_BYTES, timed=True)
        try:
            with wave.open(io.BytesIO(base64.b64decode(audio_uri.split(",", 1)[1])), "rb") as pcm:
                frames = pcm.getnframes()
                if (pcm.getcomptype() != "NONE"
                        or len(pcm.readframes(frames)) != frames * pcm.getnchannels() * pcm.getsampwidth()
                        or abs(frames / pcm.getframerate() - seconds) > 0.001):
                    raise ValueError()
        except (wave.Error, EOFError, ValueError):
            raise ValueError("lip sync requires intact PCM WAV matching decoded duration") from None
        if seconds is None or not 5 <= seconds <= 15 or abs(seconds - request["duration_seconds"]) > 0.05:
            raise ValueError("lip sync audio must be 5-15 seconds and match duration_seconds within 50ms")
        request["source_audio_duration_seconds"] = seconds
        return {"image_url": image_uri, "audio_url": audio_uri,
                "resolution": request.get("resolution", "768p").upper(),
                "enable_transcription": True, "enable_safety_checker": True}

    def lip_sync_declared(self) -> bool:
        directory = self.channel_capabilities()
        return bool(directory and any(item.get("endpoint_id") == FAL_LIP_MODEL_ID
            and item.get("execution_state") == "adapter_connected_unverified"
            for item in directory["capabilities"]))

    def _payload(self, record: TaskRecord) -> dict[str, object]:
        return self._request_payload(record.request)

    def _request_payload(self, request: dict) -> dict[str, object]:
        if request["model"] == FAL_LIP_PUBLIC_MODEL:
            return self._lip_sync_payload(request)
        references = request["references"]
        sd2 = request["model"] == FAL_SD2_PUBLIC_MODEL
        payload: dict[str, object] = {
            "duration": request["duration_seconds"],
            "resolution": request.get("resolution", "720p") if sd2 else self.resolution,
            "aspect_ratio": request["aspect_ratio"],
        }
        if sd2:
            payload["generate_audio"] = True
        else:
            payload.update(enable_safety_checker=True, sync_mode=False, prompt_expansion_mode="disabled")
        tags: list[str] = []
        mapping = (
            ("images", "Image", "image_urls" if sd2 else "reference_image_urls", 30 * 1024 * 1024 if sd2 else MAX_FAL_IMAGE_BYTES, False),
            ("videos", "Video", "video_urls" if sd2 else "reference_video_urls", 50 * 1024 * 1024 - 1 if sd2 else MAX_FAL_VIDEO_BYTES, True),
            ("audios", "Audio", "audio_urls" if sd2 else "reference_audio_urls", MAX_FAL_AUDIO_BYTES, True),
        )
        for kind, label, field, maximum, timed in mapping:
            values: list[str] = []
            combined_duration = 0.0
            for index, item in enumerate(references[kind], start=1):
                artifact = self.executor.artifacts.get(item["artifact_id"], request["project_id"])
                value, reference_duration = self._artifact_data_uri(artifact, maximum, timed=timed)
                values.append(value)
                combined_duration += reference_duration or 0.0
                tags.append(f"@{label}{index} is the approved {item['purpose']} reference" if sd2 else
                            f"{label} {index} is the approved {item['purpose']} reference")
            if timed and combined_duration > 15:
                raise ArtifactError(f"combined fal {kind} duration exceeds 15 seconds")
            if values:
                payload[field] = values
        payload["prompt"] = "; ".join(tags) + ". " + str(request["prompt"])
        return payload

    def _normalize_request(
        self,
        *,
        project_id: str,
        model: str,
        prompt: str,
        duration_seconds: int,
        aspect_ratio: str,
        references: dict[str, list[dict[str, str]]],
        channel_account_id: str | None = None,
        resolution: str | None = None,
        identity=None,
    ) -> tuple[dict, str]:
        request, digest = self.normalize(
            project_id=project_id,
            model=model,
            prompt=prompt,
            duration_seconds=duration_seconds,
            aspect_ratio=aspect_ratio,
            references=references,
        )
        if model == FAL_LIP_PUBLIC_MODEL:
            if resolution not in {None, "480p", "768p"}:
                raise ValueError("unsupported fal lip sync resolution")
            request["resolution"] = resolution or "768p"
        elif model == FAL_SD2_PUBLIC_MODEL:
            if resolution not in {None, "480p", "720p"}:
                raise ValueError("unsupported fal Seedance resolution")
            request["resolution"] = resolution or "720p"
        elif resolution is not None:
            raise ValueError("resolution is not supported for fal H3")
        if channel_account_id is not None:
            try:
                request['channel_account_id'] = str(uuid.UUID(channel_account_id))
            except (ValueError, TypeError, AttributeError):
                raise ValueError('invalid_channel_account') from None
        if self.gateway_url and self.gateway_token:
            from ..delivery import authorize
            actor = authorize(self.executor.client, project_id)
            if identity is not None:
                identity.update(actor)
            request["organization_id"] = actor["organization_id"]
            canonical = json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            digest = "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()
        return request, digest

    def preflight(self, *, project_id, prompt, model=None, duration_seconds=5, aspect_ratio=None,
                  references, mode=None, resolution=None, quality_profile=None,
                  channel_account_id=None):
        selected_model = model or FAL_PUBLIC_MODEL
        expected_mode = 'lip_sync' if selected_model == FAL_LIP_PUBLIC_MODEL else 'reference_to_video'
        if mode not in {None, expected_mode} or quality_profile not in {None, 'du-0'}:
            raise ChannelError('unsupported_parameter', source='fal', accepted=False)
        if not self.connected():
            raise ChannelError('provider_not_configured', source='fal', accepted=False)
        request, digest = self._normalize_request(project_id=project_id, model=selected_model,
            prompt=prompt, duration_seconds=duration_seconds,
            aspect_ratio=aspect_ratio or ('adaptive' if selected_model == FAL_LIP_PUBLIC_MODEL else '16:9'),
            references=references, resolution=resolution, channel_account_id=channel_account_id)
        self.executor.require_channel('fal', request['model'])
        if selected_model == FAL_LIP_PUBLIC_MODEL and not self.lip_sync_declared():
            raise ChannelError('capability_not_supported', source='fal', accepted=False)
        try:
            payload = self._request_payload(request)
        except (ArtifactError, OSError, ValueError):
            raise ChannelError('source_integrity_failed', source='fal', accepted=False) from None
        provider_model = (FAL_LIP_MODEL_ID if selected_model == FAL_LIP_PUBLIC_MODEL else
                          FAL_SD2_MODEL_ID if selected_model == FAL_SD2_PUBLIC_MODEL else self.model_id)
        try:
            response = self.executor.client.post(self.gateway_url + '/v1/video-preflight',
                headers=self._gateway_headers(request['organization_id']),
                json={'model_id': provider_model, 'payload': payload,
                      'account_id': request.get('channel_account_id')}, timeout=30)
        except httpx.HTTPError:
            raise ChannelError('channel_unavailable', source='fal', accepted=False) from None
        check_response(response, 'fal', accepted=False)
        try:
            value = response.json()
            pricing = value.get('pricing', {})
            expected_digest = hashlib.sha256(json.dumps([provider_model, payload], sort_keys=True,
                separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
            if (value.get('schema_version') != 1 or value.get('channel_id') != 'fal'
                    or value.get('model_id') != provider_model or type(value.get('can_submit')) is not bool
                    or pricing.get('model_id') != provider_model or pricing.get('input_digest') != expected_digest):
                raise ValueError()
        except (ValueError, AttributeError, TypeError):
            raise ChannelError('provider_protocol_error', source='fal', accepted=False) from None
        result = {key: value[key] for key in ('schema_version', 'channel_id', 'can_submit', 'blocked_reason',
                  'pricing', 'observed_at', 'account_id', 'admission_scope') if key in value}
        result.update(status='validated', model=request['model'], route='fal', input_digest=digest,
                      reference_mapping=request['references'])
        if not value['can_submit']:
            result['error'] = channel_error({'reason_code': value.get('blocked_reason')}, source='fal', accepted=False).public()
            result['blocked_reason'] = result['error']['code']
        return result

    def generate(self, *, project_id, idempotency_key, model, prompt, duration_seconds, aspect_ratio,
                 references, channel_account_id=None, resolution=None) -> TaskRecord:
        identity = {}
        request, digest = self._normalize_request(identity=identity, project_id=project_id, model=model, prompt=prompt,
            duration_seconds=duration_seconds, aspect_ratio=aspect_ratio, references=references,
            channel_account_id=channel_account_id, resolution=resolution)
        if not identity and os.getenv("VIDEO_PROJECT_SERVICE_URL"):
            from ..delivery import authorize
            identity.update(authorize(self.executor.client, project_id))
        existing = self.executor.tasks.find_idempotency(project_id, idempotency_key)
        if existing:
            if existing.authority and any(existing.authority.get(k) != identity.get(k)
                                          for k in ("organization_id", "user_id")):
                raise TaskConflict("idempotency_conflict")
            legacy = {**request, "budget_limit": existing.request.get("budget_limit")}
            canonical = json.dumps(legacy, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            original = "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()
            if existing.input_digest not in {digest, original}:
                raise TaskConflict("idempotency key already exists with different input")
            return existing
        if self.connected():
            self.executor.require_channel('fal', model)
        if model == FAL_LIP_PUBLIC_MODEL and not self.lip_sync_declared():
            raise ValueError("lip sync channel adapter is not declared available")
        record = self.executor.tasks.create(
            project_id=project_id,
            idempotency_key=idempotency_key,
            input_digest=digest,
            request=request,
            runtime_task_id="",
            authority=identity or None,
            provider_state={"endpoint_profile_id": self.profile},
            status="queued",
        )
        record = self.executor.tasks.update(
            record,
            service="fal",
            runtime_version=self.runtime_version,
            runtime_route="fal",
        )
        if not self.connected():
            return self.executor.tasks.update(
                record,
                status="failed",
                error=self._safe_error(
                    "provider_auth_not_configured", "fal API credentials are not configured"
                ),
            )
        try:
            payload = self._payload(record)
        except (ArtifactError, OSError, ValueError):
            return self.executor.tasks.update(
                record,
                status="failed",
                error=self._safe_error(
                    "source_integrity_failed", "a fal reference artifact could not be read safely"
                ),
            )
        record = self.executor.tasks.update(record, runtime_stage="submission_unknown")
        try:
            response = self.executor.client.post(
                self.gateway_url + "/v1/calls",
                headers=self._gateway_headers(str(request["organization_id"])),
                json={"idempotency_key": record.video_task_id, "task_id": record.video_task_id,
                      "model_id": FAL_LIP_MODEL_ID if model == FAL_LIP_PUBLIC_MODEL else
                                  FAL_SD2_MODEL_ID if model == FAL_SD2_PUBLIC_MODEL else self.model_id,
                      "capability": "video", "payload": payload,
                      "account_id": request.get('channel_account_id')},
                timeout=75,
            )
        except (httpx.ConnectError, httpx.ConnectTimeout):
            if self._channel_record(record):
                return self.executor.tasks.update(record, status='queued', runtime_stage='submission_unknown',
                    error=self._safe_error('submission_unconfirmed', 'query the original channel operation; do not resubmit'))
            return self.executor.tasks.update(
                record,
                status="failed",
                error=self._safe_error("provider_unavailable", "fal is unreachable; generation was not submitted"),
            )
        except httpx.HTTPError:
            if self._channel_record(record):
                return self.executor.tasks.update(record, status='queued', runtime_stage='submission_unknown',
                    error=self._safe_error('submission_unconfirmed', 'query the original channel operation; do not resubmit'))
            return self.executor.tasks.update(
                record,
                status="failed",
                error=self._safe_error(
                    "submission_unconfirmed", "fal submission could not be confirmed; do not resubmit automatically"
                ),
            )
        if not response.is_success:
            data = self._response_body(response)
            accepted = False if response.status_code in {400, 401, 402, 403, 404, 409, 422, 429} else None
            error = self._channel_error(data, status=response.status_code, accepted=accepted, fallback='submission_unknown')
            if error.get('accepted') is not False:
                return self.executor.tasks.update(record, status='queued', runtime_stage='submission_unknown', error=error)
            return self.executor.tasks.update(record, status='failed', runtime_stage='remote_rejected', error=error)
        data = self._response_body(response)
        try:
            request_id = data["call_id" if self._channel_record(record) else "id" if self._gateway_record(record) else "request_id"]
            if not isinstance(request_id, str) or not FAL_REQUEST_ID_PATTERN.fullmatch(request_id):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            if self._channel_record(record):
                return self.executor.tasks.update(record, status='queued', runtime_stage='submission_unknown',
                    error=self._safe_error('submission_unconfirmed', 'channel acceptance is unknown; query the original operation'))
            return self.executor.tasks.update(
                record,
                status="failed",
                error=self._safe_error(
                    "submission_unconfirmed", "fal submission could not be confirmed; do not resubmit automatically"
                ),
            )
        gateway_state = data.get("state") if self._gateway_record(record) else "queued"
        if self._channel_record(record):
            accepted = data.get('accepted')
            if accepted is False:
                return self.executor.tasks.update(record, runtime_task_id=request_id, status='failed',
                    error=self._channel_error(data, accepted=False, fallback='provider_rejected'))
            if accepted is not True:
                gateway_state = 'acceptance_unknown'
        if gateway_state in {"submission_unconfirmed", "acceptance_unknown"}:
            return self.executor.tasks.update(record, runtime_task_id=request_id,
                runtime_stage="submission_unknown", status="queued",
                error=self._channel_error(data, fallback='submission_unknown'))
        if gateway_state in {'failed', 'rejected'} or data.get('failed'):
            return self.executor.tasks.update(record, runtime_task_id=request_id, status='failed',
                error=self._channel_error(data, accepted=accepted))
        if gateway_state not in {'queued', 'in_queue', 'in_progress', 'completed'}:
            return self.executor.tasks.update(record, runtime_task_id=request_id, status='queued', runtime_stage='submission_unknown',
                error=self._channel_error(data, fallback='submission_unknown'))
        return self.executor.tasks.update(record, runtime_task_id=request_id,
            runtime_stage="completed" if gateway_state == "completed" else "remote_pending",
            status='succeeded' if gateway_state == 'completed' else 'running' if gateway_state == 'in_progress' else 'queued',
            dispatched_at=datetime.now(UTC).isoformat())

    def bound(self, record):
        return (record.provider_state or {}).get("endpoint_profile_id") == self.profile

    def status(self, record: TaskRecord) -> TaskRecord:
        if record.status in {"succeeded", "failed", "cancelled"}:
            return record
        if self._gateway_record(record):
            if not record.runtime_task_id and not self._channel_record(record):
                return self.executor.tasks.update(record, status="failed",
                    error=self._safe_error("remote_state_unknown", "fal gateway task identity is unavailable"))
            try:
                path = self._gateway_task_path(record) if record.runtime_task_id else '/v1/calls/by-idempotency/' + record.video_task_id
                response = self.executor.client.get(self.gateway_url + path,
                    headers=self._gateway_headers(str(record.request.get("organization_id", ""))), timeout=20)
                if response.status_code == 404 and self._channel_record(record) and not record.runtime_task_id:
                    return self.executor.tasks.update(record, status='queued', runtime_stage='submission_unknown',
                        error=self._safe_error('submission_unconfirmed', 'original operation is not yet recoverable; do not resubmit'))
                check_response(response, 'fal', accepted=True if record.runtime_task_id else None)
                data = response.json()
                if record.runtime_task_id and data.get("call_id", record.runtime_task_id) != record.runtime_task_id:
                    raise ValueError("invalid_call_id")
                if self._channel_record(record) and not record.runtime_task_id:
                    call_id = data['call_id']
                    if not isinstance(call_id, str) or not FAL_REQUEST_ID_PATTERN.fullmatch(call_id):
                        raise ValueError('invalid_call_id')
                    record = self.executor.tasks.update(record, runtime_task_id=call_id)
            except ChannelError:
                raise
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                raise ChannelError('provider_unavailable', source='fal', accepted=True if record.runtime_task_id else None) from None
            state = data.get("state")
            if self._channel_record(record):
                if data.get('accepted') is False:
                    state = 'rejected'
                elif data.get('accepted') is not True:
                    state = 'acceptance_unknown'
            if state in {"submission_unconfirmed", "acceptance_unknown", "queued", "in_queue"}:
                return self.executor.tasks.update(record, status="queued",
                    error=self._channel_error(data, fallback='submission_unknown') if state in {"submission_unconfirmed", "acceptance_unknown"} else None,
                    runtime_stage="submission_unknown" if state in {"submission_unconfirmed", "acceptance_unknown"} else "remote_queued")
            if state == "in_progress":
                return self.executor.tasks.update(record, status="running", runtime_stage="remote_running", error=None)
            if state == "completed" and not data.get("failed") and not data.get('error') and not data.get('reason_code'):
                return self.executor.tasks.update(record, status="succeeded", runtime_stage="completed", error=None,
                    runtime_metrics={"runtime_total_seconds": data["metrics"]["inference_time"]}
                    if isinstance(data.get("metrics"), dict) and isinstance(data["metrics"].get("inference_time"), (int, float)) else None)
            if state in {"completed", "rejected", "failed"}:
                return self.executor.tasks.update(record, status="failed", runtime_stage="remote_failed",
                    error=self._channel_error(data, accepted=False if state == 'rejected' else True))
            raise FalError("provider_response_invalid")
        if not record.runtime_task_id or not FAL_REQUEST_ID_PATTERN.fullmatch(record.runtime_task_id):
            return self.executor.tasks.update(
                record,
                status="failed",
                error=self._safe_error("remote_state_unknown", "fal request state is unavailable"),
            )
        if not self.key:
            return self.executor.tasks.update(
                record,
                status="failed",
                error=self._safe_error(
                    "provider_auth_not_configured", "fal API credentials are not configured"
                ),
            )
        try:
            response = self.executor.client.get(
                self._queue_url(record.runtime_task_id, "/status"),
                headers=self._headers(),
                timeout=15,
            )
        except httpx.HTTPError as error:
            raise FalError("provider_unavailable") from error
        if response.status_code == 404:
            return self.executor.tasks.update(
                record,
                status="failed",
                error=self._safe_error("runtime_task_lost", "fal no longer recognizes the remote task"),
            )
        if not response.is_success:
            error = self._response_error(response)
            if error["code"] in {"provider_auth_failed", "provider_rejected"}:
                return self.executor.tasks.update(record, status="failed", error=error)
            raise FalError(error["code"])
        try:
            data = response.json()
            remote_status = data["status"]
        except (ValueError, KeyError, TypeError) as error:
            raise FalError("provider_failed") from error
        if remote_status == "IN_QUEUE":
            return self.executor.tasks.update(record, status="queued", runtime_stage="remote_queued")
        if remote_status == "IN_PROGRESS":
            return self.executor.tasks.update(record, status="running", runtime_stage="remote_running")
        if remote_status != "COMPLETED":
            raise FalError("provider_failed")
        if data.get("error") or data.get("error_type"):
            return self.executor.tasks.update(
                record,
                status="failed",
                runtime_stage="remote_failed",
                error=self._safe_error("provider_failed", "fal reported that video generation failed"),
            )
        metrics = data.get("metrics")
        runtime_metrics = None
        if isinstance(metrics, dict) and isinstance(metrics.get("inference_time"), (int, float)):
            runtime_metrics = {"runtime_total_seconds": float(metrics["inference_time"])}
        return self.executor.tasks.update(
            record,
            status="succeeded",
            runtime_stage="completed",
            runtime_metrics=runtime_metrics,
        )

    def _allowed_result_url(self, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.fragment
        ):
            raise FalError("result_download_failed")
        try:
            port = parsed.port
        except ValueError as error:
            raise FalError("result_download_failed") from error
        host = parsed.hostname.lower()
        origin = f"https://{host}" if port in {None, 443} else f"https://{host}:{port}"
        official = host == "fal.media" or host.endswith(".fal.media")
        if not official:
            raise FalError("result_download_failed")
        return value

    @staticmethod
    def _result_proxy_url() -> str | None:
        value = os.environ.get("FAL_RESULT_PROXY_URL", "").strip()
        if not value:
            return None
        parsed = urlsplit(value)
        try:
            port = parsed.port
        except ValueError as error:
            raise FalError("result_download_failed") from error
        if (parsed.scheme != "http" or not parsed.hostname
                or not parsed.hostname.lower().endswith(".svc.cluster.local")
                or port is None or parsed.username or parsed.password
                or parsed.path not in {"", "/"} or parsed.query or parsed.fragment):
            raise FalError("result_download_failed")
        return value

    def _download(self, url: str) -> bytes:
        source = self._allowed_result_url(url)
        proxy = self._result_proxy_url()
        deadline = time.monotonic() + 300
        try:
            # Only fal media uses this managed egress. The shared MCP client and
            # provider submission/status requests retain their existing routes.
            client_scope = (httpx.Client(proxy=proxy, trust_env=False, follow_redirects=False)
                            if proxy else nullcontext(self.executor.client))
            with client_scope as client:
                # Parallel Range transfers stalled on this CDN; use one full GET.
                with client.stream(
                    "GET", source, headers={"Accept": "video/*", "Accept-Encoding": "identity"},
                    timeout=httpx.Timeout(connect=10, read=30, write=10, pool=10),
                ) as response:
                    if response.status_code != 200:
                        raise FalError("result_download_failed")
                    content_type = response.headers.get("content-type", "").split(";", 1)[0].strip()
                    if content_type not in {"video/mp4", "application/octet-stream"}:
                        raise FalError("result_integrity_failed")
                    declared = response.headers.get("content-length")
                    if declared is not None and (not declared.isdecimal() or not 0 < int(declared) <= MAX_ARTIFACT_BYTES):
                        raise FalError("result_integrity_failed")
                    maximum = int(declared) if declared is not None else MAX_ARTIFACT_BYTES
                    data = bytearray()
                    for chunk in response.iter_bytes():
                        if time.monotonic() > deadline:
                            raise FalError("result_download_failed")
                        data.extend(chunk)
                        if len(data) > maximum:
                            raise FalError("result_integrity_failed")
                    if time.monotonic() > deadline:
                        raise FalError("result_download_failed")
                    if not data or (declared is not None and len(data) != maximum):
                        raise FalError("result_integrity_failed")
                    return bytes(data)
        except httpx.HTTPError as error:
            raise FalError("result_download_failed") from error

    @staticmethod
    def _probe(payload: bytes) -> dict[str, object]:
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory) / "payload.mp4"
            temp.write_bytes(payload)
            try:
                probe = subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels",
                        "-of",
                        "json",
                        str(temp),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                data = json.loads(probe.stdout)
                subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(temp), "-f", "null", "-"],
                               check=True, capture_output=True, timeout=180)
            except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
                raise FalError("result_integrity_failed") from error
        video = next((stream for stream in data.get("streams", []) if stream.get("codec_type") == "video"), None)
        audio = next((stream for stream in data.get("streams", []) if stream.get("codec_type") == "audio"), None)
        if not video or not video.get("codec_name") or not video.get("width") or not video.get("height"):
            raise FalError("result_integrity_failed")
        try:
            duration_ms = round(float(data["format"]["duration"]) * 1000)
            numerator, denominator = str(video.get("r_frame_rate", "0/1")).split("/", 1)
            frame_rate = float(numerator) / float(denominator)
        except (ValueError, ZeroDivisionError, KeyError, TypeError) as error:
            raise FalError("result_integrity_failed") from error
        if duration_ms <= 0 or frame_rate <= 0:
            raise FalError("result_integrity_failed")
        return {
            "duration_ms": duration_ms,
            "width": int(video["width"]),
            "height": int(video["height"]),
            "frame_rate": int(frame_rate) if frame_rate.is_integer() else round(frame_rate, 3),
            "video_codec": video["codec_name"],
            "audio_codec": audio.get("codec_name") if audio else None,
            "audio_sample_rate": int(audio["sample_rate"]) if audio and audio.get("sample_rate") else None,
            "audio_channels": audio.get("channels") if audio else None,
        }

    def result(self, record: TaskRecord) -> TaskRecord:
        tasks = self.executor.tasks
        with tasks.task_lock(record.video_task_id):
            record = self.status(tasks.get(record.video_task_id))
            if record.status != "succeeded":
                raise FalError("video_task_not_succeeded")
            if record.artifact_id and (not record.order_id or (record.provider_state or {}).get("produced_media")):
                return record
            result = self.collect_original(record)
            if result.status != "succeeded":
                raise FalError((result.error or {}).get("code", "result_collection_failed"))
            return result

    def _download_original(self, record):
        try:
            if self._gateway_record(record):
                response = self.executor.client.get(
                    self.gateway_url + self._gateway_task_path(record) + "/result",
                    headers=self._gateway_headers(str(record.request.get("organization_id", ""))), timeout=35)
            else:
                response = self.executor.client.get(
                    self._queue_url(record.runtime_task_id), headers=self._headers(), timeout=30)
        except httpx.HTTPError as error:
            raise FalError("provider_unavailable") from error
        if not response.is_success:
            if self._gateway_record(record):
                check_response(response, 'fal', accepted=True)
            raise FalError(self._response_error(response)["code"])
        try:
            video_url = response.json()["video_url"] if self._gateway_record(record) else response.json()["video"]["url"]
            if not isinstance(video_url, str):
                raise ValueError
        except (ValueError, KeyError, TypeError) as error:
            raise FalError("result_integrity_failed") from error
        return self._download(video_url)

    def collect_original(self, record):
        tasks = self.executor.tasks
        try:
            if (record.provider_state or {}).get("endpoint_profile_id") and not self.bound(record):
                raise FalError("provider_configuration_changed")
            path = staged_path(tasks, record)
            if not has_download(tasks, record):
                payload = self._download_original(record)
                pending = path.with_suffix(".part")
                if pending.is_symlink():
                    raise FalError("result_integrity_failed")
                with pending.open("wb") as out:
                    out.write(payload)
                    out.flush()
                    os.fsync(out.fileno())
                record = finish_download(tasks, record, pending, hashlib.sha256(payload).hexdigest())
            else:
                payload = path.read_bytes()
            digest = record.provider_state["result_sha256"]
            if hashlib.sha256(payload).hexdigest() != digest:
                raise FalError("result_integrity_failed")
            media = self._probe(payload)
            if not matches_native(record, media):
                return transfer(tasks, record, media, mismatch=True)
            artifact_id = "art_" + hashlib.sha256(record.video_task_id.encode()).hexdigest()[:32]
            try:
                artifact = self.executor.artifacts.get(artifact_id, record.project_id)
                if artifact.sha256 != digest:
                    raise FalError("result_integrity_failed")
            except ArtifactNotFound:
                artifact = self.executor.artifacts.create_from_chunks(
                    project_id=record.project_id, operation="video.result", artifact_id=artifact_id,
                    filename=f"{record.video_task_id}.mp4", media_type="video/mp4",
                    chunks=(payload,), expected_sha256=digest)
            record = tasks.update(record, artifact_id=artifact.artifact_id)
            return transfer(tasks, record, media)
        except (FalError, httpx.HTTPError, OSError, TypeError, ValueError, KeyError, ArtifactError) as exc:
            code = str(exc) if isinstance(exc, FalError) else "result_collection_failed"
            return tasks.update(tasks.get(record.video_task_id), status="failed", runtime_stage="collection_failed",
                                error=self._safe_error(code, "Original collection failed"))
