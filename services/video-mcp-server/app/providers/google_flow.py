"""Video member adapter for the Google Flow jobs mapping."""
import hashlib
import json
import os
import re
import ssl
from urllib.parse import urlsplit

import httpx

from .quote_identity import budget_token
from .budget_catalog import budget_response, decode_receipt, supports_quote
from ..execution_fields import reject_pending, submitted
from ..channel_errors import ChannelError, channel_error
from ..tasks import TaskConflict
from .membership import MembershipAccess


def valid_job_state(state, accepted):
    # A timeout is not a refusal. Only a definite receipt can close the order.
    if state in ("dispatching", "submission_unknown"):
        return accepted is None
    if state in ("pending", "rejected"):
        return accepted is False
    if state in ("running", "succeeded"):
        return accepted is True
    return state == "failed" and type(accepted) is bool


FLOW_MODEL_HELP = "https://support.google.com/flow/answer/16352836?hl=en"

# Official Flow web modes, independent of the gateway's request schema.
VEO_FRAME_MODES = {
    "text_to_video": (4, 6, 8),
    "image_to_video": (4, 6, 8),
    "first_last_frame_to_video": (4, 6, 8),
}
OMNI_DURATIONS = tuple(range(3, 16))

MODEL_SPECS = {
    "veo-lite": {
        "display_name": "Veo 3.1 Lite",
        "modes": ["text_to_video", "reference_to_video"],
        "durations": (4, 6, 8),
        "max_reference_images": 3,
        "upscales": (),
        "supplier_modes": {**VEO_FRAME_MODES, "reference_to_video": (8,)},
        "input_summary": "Flow 官网支持首帧、首尾帧及 8 秒素材参考。当前接口支持文本及最多 3 张参考图。",
        "output_summary": "4 / 6 / 8s · 16:9 / 9:16",
    },
    "veo-fast": {
        "display_name": "Veo 3.1 Fast",
        "modes": ["text_to_video", "reference_to_video"],
        "durations": (4, 6, 8),
        "max_reference_images": 3,
        "upscales": ("1080p",),
        "supplier_modes": {**VEO_FRAME_MODES, "reference_to_video": (8,)},
        "input_summary": "Flow 官网支持首帧、首尾帧及 8 秒素材参考。当前接口支持文本及最多 3 张参考图。",
        "output_summary": "4 / 6 / 8s · 16:9 / 9:16 · 可选超分导出 1080p",
    },
    "veo-quality": {
        "display_name": "Veo 3.1 Quality",
        "modes": ["text_to_video"],
        "durations": (4, 6, 8),
        "max_reference_images": 0,
        "upscales": ("1080p",),
        "supplier_modes": VEO_FRAME_MODES,
        "input_summary": "Flow 官网支持首帧及首尾帧。当前接口仅文生视频（ref_cap=0）。",
        "output_summary": "4 / 6 / 8s · 16:9 / 9:16 · 可选超分导出 1080p",
    },
    "omni-1.2-flash": {
        "display_name": "Omni 1.2 Flash",
        "modes": ["text_to_video", "reference_to_video", "video_editing"],
        "durations": (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
        "max_reference_images": 7,
        "max_reference_videos": 1,
        "upscales": ("1080p",),
        "supplier_modes": dict.fromkeys(("text_to_video", "image_to_video", "first_last_frame_to_video",
                                     "reference_to_video", "video_editing"), OMNI_DURATIONS),
        "input_summary": "Flow 网页支持首帧、首尾帧、图片或视频参考、原片编辑时追加素材。当前接口支持文本、最多 7 张参考图及 1 段原片视频编辑。",
        "output_summary": "3–10s，Google AI Plus / Pro / Ultra 可达 15s · 16:9 / 9:16 · 可选超分导出 1080p",
    },
}
MODELS = tuple(MODEL_SPECS)
ROUTE = "google-flow"


def validate_account(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", value):
        raise ValueError("invalid_channel_account_id")


def catalog_models(rows, operation):
    """Return the model IDs only for a complete, unambiguous Flow listing."""
    dimensions = dict(duration_seconds=int, video_count=int, aspect_ratio=str, reference_count=int, upscale=str)
    fields = {"operation", "unit", "model_id", *dimensions}
    option = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./:+-]{0,159}")
    seen = set()
    for row in rows:
        if (not isinstance(row, dict) or row.keys() != fields
                or row.get("operation") != operation
                or row.get("unit") != "credits"):
            return None
        name = row.get("model_id")
        if (not isinstance(name, str) or not option.fullmatch(name) or name in seen):
            return None
        seen.add(name)
        for key, kind in dimensions.items():
            values = row.get(key)
            if (not isinstance(values, list) or (not values and key != "upscale")
                    or any(type(v) is not kind for v in values)
                    or len(set(values)) != len(values)
                    or (kind is str and not all(option.fullmatch(v) for v in values))
                    or (kind is int and min(values) < (1 if key == "duration_seconds" else 0))):
                return None
    return seen or None


class GoogleFlowAdapter(MembershipAccess):
    route = ROUTE

    def __init__(self, executor):
        self.executor = executor
        self.url = os.getenv("GOOGLE_FLOW_GATEWAY_URL", "").rstrip("/")
        self.token = os.getenv("GOOGLE_FLOW_INTERNAL_TOKEN", "")
        self.organization = os.getenv("GOOGLE_FLOW_ORGANIZATION_ID", "")
        self.members = frozenset()
        self.enabled = os.getenv("GOOGLE_FLOW_ENABLED", "true").lower() == "true"
        self.profile = hashlib.sha256(json.dumps([self.url, self.organization]).encode()).hexdigest()
        self.client = httpx.Client(trust_env=False, follow_redirects=False, timeout=120,
                                   verify=ssl.create_default_context(cafile=os.getenv("VIDEO_PROJECT_CA_FILE") or None))

    def configured(self):
        url = urlsplit(self.url)
        return bool(self.organization and len(self.token) >= 32 and url.scheme in {"http", "https"}
                    and url.hostname and not (url.username or url.password or url.query or url.fragment))

    def channel_health(self):
        return {"configured": self.configured(), "enabled": self.enabled}

    def capabilities(self):
        result = []
        for model, spec in MODEL_SPECS.items():
            durations = list(spec["durations"])
            max_refs = spec["max_reference_images"]
            max_vrefs = spec.get("max_reference_videos", 0)
            limits_by_mode = {"text_to_video": {"images": 0, "videos": 0, "audio_files": 0}}
            if max_refs > 0:
                limits_by_mode["reference_to_video"] = {"images": max_refs, "videos": max_vrefs, "audio_files": 0}
            if max_vrefs > 0:
                limits_by_mode["video_editing"] = {"images": max_refs, "videos": max_vrefs, "audio_files": 0}
            result.append(dict(
                route=ROUTE, provider=ROUTE, model=model, modes=list(spec["modes"]),
                aspect_ratios=["16:9", "9:16"],
                upscales=list(spec.get("upscales", ())),
                duration_seconds={"minimum": min(durations), "maximum": max(durations), "enum": durations},
                input_limits_by_mode=limits_by_mode,
                poll=True, cancel=False, readiness="not_checked", **self.channel_health(),
            ))
        return result

    def _spec(self, project_id, prompt, model, duration_seconds, aspect_ratio, references,
                  mode=None, resolution=None, quality_profile=None, channel_account_id=None,
                  upscale=None):
        if model not in MODEL_SPECS or quality_profile is not None or resolution is not None:
            raise ValueError("unsupported_parameter")
        if channel_account_id is not None:
            validate_account(channel_account_id)
        spec = MODEL_SPECS[model]
        if upscale is not None:
            if not isinstance(upscale, str) or upscale not in spec.get("upscales", ()):
                raise ValueError("unsupported_upscale")
        if type(duration_seconds) is not int or duration_seconds not in spec["durations"]:
            raise ValueError("unsupported_duration")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt.strip()) > 5000:
            raise ValueError("invalid_prompt")
        if aspect_ratio is not None and aspect_ratio not in ("16:9", "9:16"):
            raise ValueError("unsupported_aspect_ratio")
        if not isinstance(references, dict) or set(references) - {"images", "videos", "audios"}:
            raise ValueError("invalid_references")
        images = references.get("images", [])
        videos = references.get("videos", [])
        max_vrefs = spec.get("max_reference_videos", 0)
        if (references.get("audios") or not isinstance(images, list) or not isinstance(videos, list)
                or len(images) > spec["max_reference_images"] or len(videos) > max_vrefs):
            raise ValueError("unsupported_references")
        sources = []
        for ref in images:
            if (not isinstance(ref, dict) or set(ref) != {"artifact_id", "purpose"}
                    or not isinstance(ref["purpose"], str) or not ref["purpose"].strip()
                    or ref["purpose"] in {"first_frame", "last_frame"}):
                raise ValueError("invalid_reference")
        video_sources = []
        for ref in videos:
            if (not isinstance(ref, dict) or set(ref) != {"artifact_id", "purpose"}
                    or not isinstance(ref["purpose"], str) or not ref["purpose"].strip()):
                raise ValueError("invalid_reference")
        if videos:
            allowed_modes = {"video_editing", "reference_to_video"}
            resolved_mode = mode if mode in allowed_modes else "video_editing"
        elif images:
            resolved_mode = "reference_to_video"
        else:
            resolved_mode = "text_to_video"
        if resolved_mode not in spec["modes"] or (mode is not None and mode != resolved_mode):
            raise ValueError("mode_reference_mismatch")
        request = dict(route=ROUTE, model=model, gateway_profile=self.profile, project_id=project_id,
                       duration_seconds=duration_seconds, aspect_ratio=aspect_ratio or "16:9", mode=resolved_mode,
                       prompt=prompt, references={"images":images, "videos":videos, "audios":[]}, sources=sources,
                       video_sources=video_sources)
        if upscale is not None:
            request["upscale"] = upscale
        if channel_account_id is not None:
            request["channel_account_id"] = channel_account_id
        return request

    def budget_spec(self, **params):
        from ..imports import UUID7
        request = self._spec(**params)
        for kind in ("images", "videos"):
            for ref in request["references"][kind]:
                fixed = ref["artifact_id"]
                if not isinstance(fixed, str) or not fixed.startswith("vfa1_") or not UUID7.fullmatch(fixed[5:]):
                    raise ValueError("invalid_reference")
        # The gateway prices by model. Do not resolve, upload or transmit project media.
        return dict(request, prompt="budget")

    def normalize(self, *args, **kwargs):
        request = self._spec(*args, **kwargs)
        for kind, field in (("image", "sources"), ("video", "video_sources")):
            for ref in request["references"][kind + "s"]:
                _, info = self.reference_source(request["project_id"], ref["artifact_id"], kind)
                request[field].append(info)
        return request, "sha256:" + hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()

    def headers(self, project, actor):
        return {"Authorization":"Bearer "+self.token, "X-User-Id":actor["user_id"],
                "X-Organization-Id":actor["organization_id"], "X-Project-Id":project, "X-Project-Write":"true"}

    def response(self, response):
        if not response.is_success:
            try:
                code = response.json().get("code")
            except (ValueError, AttributeError):
                code = None
            raise ChannelError(code or "channel_http_error", source=ROUTE, http_status=response.status_code)
        data = decode_receipt(response)
        if data is None:
            raise ValueError("invalid_gateway_response")
        return data

    def payload(self, request):
        args = {"prompt":request["prompt"], "duration":request["duration_seconds"], "aspect":request["aspect_ratio"]}
        if request["sources"]:
            args["reference_images"] = [i["sha256"] for i in request["sources"]]
        if request.get("video_sources"):
            args["reference_videos"] = [v["sha256"] for v in request["video_sources"]]
        if request.get("upscale"):
            args["upscale"] = request["upscale"]
        result = dict(model=request["model"], capability="video", parameters=args)
        if request.get("channel_account_id"):
            result["channel_account_id"] = request["channel_account_id"]
        return result

    def quote(self, request, actor):
        if not self.enabled or not self.configured():
            return None
        headers = self.headers(request["project_id"], self.authorize_member(actor))
        headers["Authorization"] = "Bearer " + budget_token("google-flow", self.token)
        headers["X-Caller-Id"] = "video-mcp"
        operation = "video.generate"

        def read(action, **fields):
            response = self.client.post(self.url + "/v1/budget", headers=headers, timeout=3,
                                        follow_redirects=False, json=dict(action=action, operation=operation, **fields))
            if response.status_code in (401, 403):
                code = "authorization_required" if response.status_code == 401 else "forbidden"
                raise ChannelError(code, source=ROUTE, http_status=response.status_code)
            if (action == "quote" and response.status_code == 422
                    and decode_receipt(response) == {"error": {"code": "capability_not_supported"}}):
                raise ChannelError("capability_not_supported", source=ROUTE, http_status=422)
            return budget_response(response, "google-flow", action)

        catalog = read("list")
        if not catalog or not isinstance(catalog.get("models"), list):
            return None
        model = request["model"]
        spec = dict(duration_seconds=request["duration_seconds"], aspect_ratio=request["aspect_ratio"],
                    reference_count=len(request["references"]["images"]),
                    video_count=len(request["references"]["videos"]))
        if request.get("upscale"):
            spec["upscale"] = request["upscale"]
        models = catalog_models(catalog["models"], operation)
        if models is None:
            return None
        if model not in models:
            raise ChannelError("capability_not_supported", source=ROUTE, http_status=422)
        if not supports_quote(catalog["models"], model, operation, "credits", spec):
            return None
        return read("quote", model_id=model, count=1, spec=spec)

    def check(self, request, actor):
        if not self.enabled or not self.configured():
            raise ValueError("channel_not_configured")
        self.executor.require_channel(ROUTE, request["model"])
        headers = self.headers(request["project_id"],actor)
        catalog = self.response(self.client.get(self.url+"/v1/capabilities",headers=headers))
        if request["model"] not in catalog["models"]["video"]:
            raise ValueError("capability_not_supported")
        account = self.response(self.client.get(self.url+"/v1/account",headers=headers))
        if account.get("authorized") is not True:
            raise ChannelError("authorization_required", source=ROUTE, accepted=False)

    def preflight(self, **kwargs):
        actor = self.authorize(kwargs["project_id"])
        request,digest = self.normalize(**kwargs)
        self.check(request,actor)
        resolved = {k:request[k] for k in ("route","model","mode","duration_seconds","aspect_ratio")}
        if request.get("upscale"):
            resolved["upscale"] = request["upscale"]
        return dict(status="validated", can_submit=True, generation_verified=False, input_digest=digest,
                    resolved_output=resolved,
                    reference_mapping=request["references"])

    def generate(self, idempotency_key, **kwargs):
        actor = self.authorize(kwargs["project_id"])
        request,digest = self.normalize(**kwargs)
        tasks = self.executor.tasks
        old = tasks.find_idempotency(request["project_id"],idempotency_key)
        if old:
            legacy = {**request, "budget_limit": old.request.get("budget_limit")}
            original = "sha256:" + hashlib.sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest()
            if old.input_digest not in {digest, original} or old.authority != actor:
                raise TaskConflict("idempotency_conflict")
            return old
        self.check(request,actor)
        return tasks.create(project_id=request["project_id"], idempotency_key=idempotency_key,
                            input_digest=digest, request=request, runtime_task_id="", status="queued",
                            authority=actor, runtime_route=ROUTE, provider_state={})

    def status(self, record, *, defer_collect: bool = False):
        tasks = self.executor.tasks
        with tasks.task_lock(record.video_task_id):
            record = tasks.get(record.video_task_id)
            if record.status in {"succeeded","failed","cancelled"}:
                return record
            try:
                if record.request.get("gateway_profile") != self.profile:
                    raise ValueError("binding_changed")
                actor = self.authorize(record.project_id, record.authority)
                headers = self.headers(record.project_id,actor)
                if not submitted(record):
                    rejected = reject_pending(tasks, record)
                    if rejected is not None:
                        return rejected
                    self.check(record.request,actor)
                    for ref, expected in zip(record.request["references"]["images"],record.request["sources"],strict=True):
                        path, info = self.reference_source(record.project_id, ref["artifact_id"],"image")
                        if info != expected:
                            raise ValueError("source_integrity_failed")
                        with path.open("rb") as stream:
                            receipt = self.response(self.client.put(self.url+"/v1/inputs", content=stream, headers={
                                **headers,"Content-Type":"image/"+info["format"],"X-Content-SHA256":info["sha256"]}))
                        if receipt.get("sha256") != info["sha256"] or receipt.get("size") != info["size"]:
                            raise ValueError("input_receipt_mismatch")
                    for ref, expected in zip(record.request["references"].get("videos", []),record.request.get("video_sources", []),strict=True):
                        path, info = self.reference_source(record.project_id, ref["artifact_id"],"video")
                        if info != expected:
                            raise ValueError("source_integrity_failed")
                        with path.open("rb") as stream:
                            receipt = self.response(self.client.put(self.url+"/v1/inputs", content=stream, headers={
                                **headers,"Content-Type":"video/"+info["format"],"X-Content-SHA256":info["sha256"]}))
                        if receipt.get("sha256") != info["sha256"] or receipt.get("size") != info["size"]:
                            raise ValueError("input_receipt_mismatch")
                    record = tasks.update(record, status="running", runtime_stage="submission_unknown",
                                          provider_state={**record.provider_state, "submission_intent":True})
                    data = self.response(self.client.post(self.url+"/v1/jobs",headers=headers,
                                         json=self.payload(record.request) | {"request_id":record.video_task_id}))
                else:
                    data = self.response(self.client.get(self.url+"/v1/jobs/"+record.video_task_id,headers=headers))
                identity = data.get("call_id")
                if (data.get("request_id") != record.video_task_id or not isinstance(identity,str)
                        or not re.fullmatch("[a-f0-9]{32}",identity) or record.runtime_task_id not in ("",identity)):
                    raise ValueError("gateway_identity_mismatch")
                accepted = data["accepted"]
                stage = data["state"]
                if (data.get("model", record.request["model"]) != record.request["model"]
                        or data.get("capability", "video") != "video"
                        or not valid_job_state(stage, accepted)):
                    raise ValueError("invalid_gateway_state")
                from ..generation_orders import flow_observation
                state = flow_observation(record, data)
                if data.get("upscale_status"):
                    state["upscale_status"] = data["upscale_status"]
                    state["upscale_target"] = data.get("upscale_target")
                if accepted is None:
                    stage = "submission_unknown"
                elif stage == "rejected":
                    stage = "failed"
                persisted_stage = "collecting" if (stage == "succeeded" and accepted is True) else stage
                record = tasks.update(record,runtime_task_id=identity,runtime_stage=persisted_stage,provider_state=state,
                                      status="failed" if stage=="failed" else "running",
                                      error=channel_error(data,source=ROUTE,accepted=accepted).public() if stage=="failed" else None)
                if stage == "succeeded" and accepted is True:
                    if defer_collect:
                        return record
                    return self.collect_media(record)
                return record
            except (httpx.HTTPError,ValueError,KeyError,TypeError,OSError,PermissionError) as exc:
                record = tasks.get(record.video_task_id)
                err = exc if isinstance(exc,ChannelError) else ChannelError("channel_unavailable",source=ROUTE)
                return tasks.update(record,error=err.public())

    def collect_media(self, record):
        tasks = self.executor.tasks
        with tasks.task_lock(record.video_task_id):
            record = tasks.get(record.video_task_id)
            if record.status in {"succeeded", "failed", "cancelled"}:
                return record
            try:
                if record.request.get("gateway_profile") != self.profile:
                    raise ValueError("binding_changed")
                actor = self.authorize(record.project_id, record.authority)
                headers = self.headers(record.project_id, actor)
                from .google_flow_artifact import collect
                return collect(self, record, headers)
            except (httpx.HTTPError, ValueError, KeyError, TypeError, OSError, PermissionError):
                from ..generation_orders import failed
                return failed(tasks, record)

    def result(self, record):
        from ..executor import ExecutionError
        record = self.status(record)
        if record.status != "succeeded" or not (record.provider_state or {}).get("content_ref"):
            raise ExecutionError("result_not_ready")
        return record

    def public_result(self, record):
        from ..generation_orders import flow_charge
        state = record.provider_state
        res = dict(task_id=record.video_task_id, video_task_id=record.video_task_id, status=record.status,
                   model=record.request["model"], runtime_route=ROUTE, media=record.media, content_ref=state["content_ref"],
                   download_path=state["download_path"], quoted_credits=state.get("quoted_credits"),
                   actual_credits=flow_charge(record),input_digest=record.input_digest)
        if state.get("upscale_status"):
            res["upscale_status"] = state["upscale_status"]
            res["upscale_target"] = state.get("upscale_target")
        return res
