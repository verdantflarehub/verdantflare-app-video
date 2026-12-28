"""APIMart integration with Video's task store and native original custody."""
import hashlib
import json
import os
import subprocess
import uuid
from fractions import Fraction

import httpx

from ..artifacts import ArtifactError, ArtifactNotFound
from ..delivery import authorize
from ..generation_orders import event, failed, matches_native
from ..native_orders import finish_download, has_download, staged_path, transfer
from ..tasks import TaskConflict
from .apimart import identifier, MUSE, MODELS
from .apimart_inputs import bind_inputs, resolve_input


def probe(path):
    flags = ["-v", "error", "-protocol_whitelist", "file", "-f", "mov"]
    result = subprocess.run(["ffprobe", *flags, "-show_streams", "-show_format", "-of", "json", str(path)],
                            check=True, capture_output=True, timeout=30)
    info = json.loads(result.stdout)
    videos = [s for s in info["streams"] if s["codec_type"] == "video"]
    audio = [s for s in info["streams"] if s["codec_type"] == "audio"]
    if len(videos) != 1 or len(audio) > 1:
        raise ValueError("invalid_video")
    video = videos[0]
    w, h = video["width"], video["height"]
    duration = round(float(info["format"]["duration"]) * 1000)
    fps = float(Fraction(video["avg_frame_rate"]))
    if not (0 < w <= 8192 and 0 < h <= 8192 and w*h <= 16777216 and 0 < duration <= 120000 and 0 < fps <= 120):
        raise ValueError("invalid_media_bounds")
    subprocess.run(["ffmpeg", *flags, "-nostdin", "-xerror", "-i", str(path), "-map", "0:v:0",
                    "-map", "0:a?", "-f", "null", "-"], check=True, capture_output=True, timeout=300)
    return dict(width=w, height=h, frame_rate=fps, duration_ms=duration, has_audio=bool(audio),
                video_codec=video["codec_name"], audio_codec=audio[0]["codec_name"] if audio else None)


class APIMartOrders:
    def __init__(self, executor):
        self.executor = executor
        self.tasks = executor.tasks

    def _inputs(self, request):
        bound = bind_inputs(self.executor, authorize, request)
        fixed = {}

        def resolve(*key):
            if key not in fixed:
                fixed[key] = resolve_input(self.executor.artifacts, *key, local_id=bound[key])
            return fixed[key]

        return fixed, resolve

    def preflight(self, **request):
        project = request["project_id"]
        actor = authorize(self.executor.client, project)
        self.executor.require_channel("apimart", request["model"])
        _, resolve = self._inputs(request)
        adapter = self.executor.apimart
        params = adapter.prepare(request, resolve)
        result = adapter.exchange(actor["organization_id"], project, "/preflight", {
            "model": request["model"], "parameters": params, "account_id": identifier(request["channel_account_id"])})

        return {key: result[key] for key in ("model", "reserved", "can_submit", "blocked_reason") if isinstance(result.get(key), (str, int, float, bool))}

    def create(self, adapter, *, project_id, idempotency_key, **request):
        actor = authorize(self.executor.client, project_id)
        if request["model"] not in MODELS:
            raise ValueError("unsupported_model")
        identifier(request["channel_account_id"])
        if request.get("workflow_params") is not None and not isinstance(request["workflow_params"], dict):
            raise ValueError("unsupported_parameter")
        request.update(route="apimart", project_id=project_id, endpoint_profile_id=adapter.profile,
                       workflow_params=request.get("workflow_params") or {}, resolution=request.get("resolution") or "720p")
        if request["model"] == MUSE and request["mode"] == "text_to_video" and request["aspect_ratio"] == "auto":
            request["aspect_ratio"] = "16:9"
        digest = hashlib.sha256(json.dumps(request, sort_keys=True, allow_nan=False).encode()).hexdigest()

        def existing():
            old = self.tasks.find_idempotency(project_id, idempotency_key, unique=True)
            if old:
                # Old receipts hashed both limits. Rebuild only from the persisted order.
                historical = {k: old.request[k] for k in ("price_ceiling", "budget_limit") if k in old.request}
                original = hashlib.sha256(json.dumps({**request, **historical}, sort_keys=True,
                                                     allow_nan=False).encode()).hexdigest()
                if old.input_digest not in {digest, original} or not old.authority or any(old.authority.get(k) != actor[k] for k in ("user_id", "organization_id")):
                    raise TaskConflict("idempotency_conflict")
                return old

        # Avoid importing media again on replay. Keep I/O outside the task lock
        # and recheck the key under the lock in case another caller won the race.
        if request.get("references"):
            old = existing()
            if old:
                return old
        fixed, resolve = self._inputs(request)
        with self.tasks.exclusive():
            old = existing()
            if old:
                return old
            self.executor.require_channel("apimart", request["model"])
            params = adapter.prepare(request, resolve)
            source = params.get("source_video_task_id")
            if source:
                parent = self.tasks.get(source)
                if (parent.service != "apimart" or parent.project_id != project_id or parent.status != "succeeded"
                        or parent.request["model"] != MUSE or not parent.authority
                        or parent.authority["organization_id"] != actor["organization_id"]
                        or parent.request["channel_account_id"] != request["channel_account_id"]):
                    raise ValueError("source_unavailable")
            state = {"inputs": [{k: value[k] for k in ("artifact_id", "version")} for value in fixed.values()]}
            record = self.tasks.create(project_id=project_id, idempotency_key=idempotency_key, input_digest=digest,
                request=request, runtime_task_id="", status="queued", runtime_route="apimart",
                authority=actor, provider_state=state)
            record = self.tasks.update(record, runtime_stage="submitting", order_events=[event("intent")])
        with self.tasks.task_lock(record.video_task_id):
            try:
                data = adapter.submit(actor["organization_id"], record.video_task_id, request, resolve)
            except ValueError as exc:
                if str(exc) == "apimart_channel_rejected":
                    return self.tasks.update(record, status="failed", runtime_stage="rejected",
                        error={"code": "apimart_channel_rejected", "accepted": False},
                        provider_state={**state, "channel_lifecycle": {"acceptance": "rejected"}})
                return self.tasks.update(record, runtime_stage="submission_unknown")
            except (httpx.HTTPError, LookupError, TypeError):
                return self.tasks.update(record, runtime_stage="submission_unknown")
            return self.observe(record, data)

    def observe(self, record, data):
        if (data.get("task_id") != record.video_task_id or data.get("model") != record.request["model"]
                or (record.runtime_task_id and record.runtime_task_id != data["call_id"])):
            raise ValueError("gateway_identity_mismatch")
        previous = (record.provider_state or {}).get("channel_lifecycle") or {}
        if previous.get("acceptance") == "accepted" and data["accepted"] != 1:
            raise ValueError("gateway_identity_mismatch")
        status = data["status"]
        generation = {"completed": "completed", "failed": "failed", "rejected": "failed",
                      "acceptance_unknown": "unknown"}.get(status, "pending")
        acceptance = "unknown" if data["accepted"] is None else "accepted" if data["accepted"] else "rejected"
        facts = dict(acceptance=acceptance, generation=generation, collection=data["collection"])
        state = dict(record.provider_state or {})
        events = list(record.order_events)
        if state.get("channel_lifecycle") != facts:
            events.append(event("channel", **facts))
        state.update(channel_lifecycle=facts, estimate_usd=data["estimate_usd"], rate_version=data["rate_version"],
                     settlement=dict(amount=data["settlement_usd"], unit="USD",
                                     source="unknown" if data["settlement_usd"] is None else "channel"))
        stage = {"completed": "collecting", "failed": "failed", "rejected": "rejected",
                 "acceptance_unknown": "submission_unknown"}.get(status, "remote_pending")
        error = None
        if generation == "failed":
            error = {"code": data.get("reason_code") or "upstream_failed", "accepted": bool(data["accepted"])}
        current = self.tasks.update(record, runtime_task_id=data["call_id"], runtime_stage=stage,
            status="failed" if error else "running", error=error, provider_state=state, order_events=events)
        if status == "completed":
            if data["collection"] == "failed":
                return failed(self.tasks, current)
            if data["collection"] == "saved":
                return self.collect(current, receipt=data)
        return current

    def status(self, record):
        if record.status in {"failed", "cancelled", "succeeded"}:
            return record
        adapter = self.executor.apimart
        if record.request["endpoint_profile_id"] != adapter.profile:
            raise TaskConflict("channel_binding_changed")
        org = record.authority["organization_id"]
        try:
            if not record.runtime_task_id or record.runtime_stage == "submission_unknown":
                data = adapter.lookup(org, record.project_id, record.video_task_id)
            else:
                data = adapter.poll(org, record.project_id, record.runtime_task_id)
            return self.observe(record, data)
        except (httpx.HTTPError, LookupError, ValueError, TypeError):
            return record

    def collect(self, record, receipt=None, operation=None):
        adapter = self.executor.apimart
        org = record.authority["organization_id"]
        call = str(uuid.UUID(record.runtime_task_id))
        try:
            path = staged_path(self.tasks, record)
            if not has_download(self.tasks, record):
                if operation:
                    receipt = adapter.exchange(org, record.project_id, "/" + call + "/recover",
                                               {"operation_id": operation})
                if (receipt["call_id"] != call or receipt["task_id"] != record.video_task_id
                        or receipt["model"] != record.request["model"] or receipt["collection"] != "saved"):
                    raise ValueError("original_unavailable")
                payload = adapter.original(org, record.project_id, receipt)
                pending = path.with_suffix(".part")
                if pending.is_symlink():
                    raise ValueError("invalid_original_path")
                with pending.open("wb") as out:
                    out.write(payload)
                    out.flush()
                    os.fsync(out.fileno())
                record = finish_download(self.tasks, record, pending, receipt["sha256"])
            with path.open("rb") as content:
                digest = hashlib.file_digest(content, "sha256").hexdigest()
            if digest != record.provider_state["result_sha256"]:
                raise ValueError("original_changed")
            media = probe(path)
            mismatch = not matches_native(record, media)
            if not mismatch and not os.environ.get("VIDEO_ARTIFACT_SERVICE_URL") and not os.environ.get("VIDEO_ARTIFACT_SERVICE_TOKEN"):
                asset = "art_" + hashlib.sha256(record.video_task_id.encode()).hexdigest()[:32]
                try:
                    saved = self.executor.artifacts.get(asset, record.project_id)
                    if saved.sha256 != digest:
                        raise ValueError("original_changed")
                except ArtifactNotFound:
                    self.executor.artifacts.create_from_chunks(project_id=record.project_id, operation="video.result",
                        artifact_id=asset, filename=path.name, media_type="video/mp4",
                        chunks=(path.read_bytes(),), expected_sha256=digest)
                record = self.tasks.update(record, artifact_id=asset)
            result = transfer(self.tasks, record, media, mismatch=mismatch)
        except (OSError, subprocess.SubprocessError, httpx.HTTPError, ArtifactError, LookupError,
                ValueError, TypeError, ArithmeticError):
            return failed(self.tasks, record)
        return self.acknowledge(result)

    def acknowledge(self, result):
        ref = result.provider_state.get("content_ref")
        if ref:
            try:
                self.executor.apimart.acknowledge(result.authority["organization_id"], result.project_id,
                    result.runtime_task_id, dict(sha256=result.media["sha256"], size=result.media["size"],
                         duration=result.media["duration_ms"]/1000,
                         artifact_version=ref["version_id"]))
            except (httpx.HTTPError, LookupError, ValueError):
                return self.tasks.update(result, order_events=[*result.order_events, event("handoff_pending")])
        return result
