"""APIMart-specific adapter. The order owner supplies authorized, versioned inputs."""
import hashlib
import os
import re
import uuid
from urllib.parse import urlsplit

import httpx

from ..channel_errors import ChannelError
from .budget_catalog import budget_response, decode_receipt, supports_quote

PIX = "pixverse-v7"
MUSE = "muse-video-2-ext"
MODELS = (PIX, MUSE)
RATIOS = ["16:9", "4:3", "3:2", "21:9", "1:1", "9:16", "3:4", "2:3", "auto"]
ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._:-]{0,127}")


def limits(model):
    mib = 1024 * 1024
    if model == PIX:
        return dict(images=30, videos=5, audios=5, documents=0, total=40,
                    max_bytes=dict(images=20*mib, videos=50*mib, audios=15*mib),
                    duration_seconds={k: {"minimum": 3, "maximum": 30} for k in ("videos", "audios")},
                    combined_duration_seconds=dict(videos=30, audios=30))
    return dict(images=10, videos=10, audios=10, documents=10, total=10,
                max_total_bytes=100*mib, max_bytes=dict(videos=40*mib, audios=40*mib, documents=40*mib),
                duration_seconds={"videos": {"maximum": 120}})


def validate_references(model, mode, refs):
    """Shared local input limits. No lookup, download or signed URL."""
    from ..imports import UUID7

    if model not in MODELS or not isinstance(refs, dict):
        raise ValueError("invalid_references")
    cap = limits(model)
    total = 0
    for kind, items in refs.items():
        if (kind not in ("images", "videos", "audios", "documents")
                or not isinstance(items, list) or len(items) > cap[kind]):
            raise ValueError("invalid_references")
        total += len(items)
        if kind == "documents" and items:
            raise ValueError("document_resolution_unavailable")
        for item in items:
            if not isinstance(item, dict) or set(item) - {"artifact_id", "ref_name"}:
                raise ValueError("invalid_reference")
            asset = item.get("artifact_id")
            if not isinstance(asset, str) or not asset.startswith("vfa1_") or not UUID7.fullmatch(asset[5:]):
                raise ValueError("invalid_reference")
            if "ref_name" in item and (model != PIX or mode != "reference"
                                       or not isinstance(item["ref_name"], str) or not item["ref_name"].strip()):
                raise ValueError("invalid_reference")
    if total > cap["total"]:
        raise ValueError("invalid_references")


def identifier(value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise ValueError("invalid_identity")
    return value


class APIMartAdapter:
    def __init__(self, client, *, env=None, orders=None):
        env = os.environ if env is None else env
        self.client = client
        self.orders = orders
        self.url = env.get("APIMART_VIDEO_CHANNEL_URL", "").rstrip("/")
        self.token = env.get("APIMART_VIDEO_EXECUTION_TOKEN", "")
        self.profile = hashlib.sha256(self.url.encode()).hexdigest()
        parsed = urlsplit(self.url)
        if self.url and (parsed.scheme not in ("http", "https") or not parsed.hostname
                         or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path):
            raise ValueError("invalid_apimart_channel_url")

    def capabilities(self):
        for model in MODELS:
            pix = model == PIX
            yield dict(route="apimart", model=model, configured=bool(self.url and len(self.token) >= 32),
                       enabled=self.orders is not None, readiness="not_checked", limit_scope="adapter",
                       modes=["text_to_video", "frame", "reference"] + ([] if pix else [
                           "first_last", "image_to_video", "video_to_video", "edit", "extend"]),
                       aspect_ratios=RATIOS.copy(), resolutions=["480p", "720p", "1080p", "2k"]
                       if pix else ["720p", "auto"], duration_seconds={"minimum": 3 if pix else 4,
                                                                       "maximum": 60 if pix else 30})

    def create(self, **request):
        if self.orders is None:
            raise ValueError("apimart_order_adapter_unavailable")
        if any(request.get(k) is not None for k in ("quality_profile", "postprocess", "audio_guidance",
                                                    "image_guidance", "image_guides", "upscale")):
            raise ValueError("unsupported_parameter")
        return self.orders.create(self, **request)

    def budget(self, actor, args, basis):
        """Only pricing dimensions leave Video. Do not call the artifact resolver."""
        model = args.get("model")
        if model not in MODELS:
            return None
        # Match video_models.wire without resolving files or forwarding names.
        mode, ratio = args.get("mode"), args.get("aspect_ratio")
        if not mode or ratio not in RATIOS:
            raise ValueError("invalid_video_parameters")
        options = args.get("workflow_params")
        if options is None:
            options = {}
        allowed = {"generate_audio"} | ({"source_video_task_id"} if model == MUSE else set())
        if (not isinstance(options, dict) or set(options) - allowed or any(args.get(key) is not None
                for key in ("quality_profile", "upscale", "audio_guidance", "image_guidance", "seed"))):
            raise ValueError("unsupported_parameter")
        refs = args.get("references") or {}
        kinds = ("images", "videos", "audios", "documents")
        validate_references(model, mode, refs)
        spec = dict(duration_seconds=basis["duration_seconds"], resolution=args.get("resolution") or "720p",
                    generation_type=mode, audio=options.get("generate_audio", model == MUSE),
                    extend="source_video_task_id" in options)
        if spec["extend"]:
            identifier(options["source_video_task_id"])
        names = set()
        for kind in kinds:
            group = refs.get(kind, [])
            for ref in group:
                if "ref_name" in ref:
                    name = ref["ref_name"]
                    if not re.fullmatch(r"[^@\s]+", name) or name in names:
                        raise ValueError("invalid_reference_name")
                    names.add(name)
            spec[kind[:-1] + "_count"] = len(group)
        images, videos = spec["image_count"], spec["video_count"]
        prompt = args["prompt"]
        if model == PIX:
            if mode == "frame":
                if ratio != "auto":
                    raise ValueError("invalid_aspect_ratio")
            elif ratio == "auto" and not (images or videos):
                raise ValueError("invalid_aspect_ratio")
            if mode == "reference":
                for match in re.finditer(r"@([^@\s]+)", prompt):
                    if match[1] not in names or prompt[match.end():match.end()+1] != " ":
                        raise ValueError("invalid_reference_name")
            if not prompt.strip() and not (mode == "frame" or (
                    mode == "reference" and spec["audio_count"] and not images and not videos)):
                raise ValueError("prompt_required")
        else:
            if not prompt.strip():
                raise ValueError("prompt_required")
            if ratio == "auto" and mode == "text_to_video":
                basis["aspect_ratio"] = "16:9"
            elif ratio == "auto" and not images:
                raise ValueError("invalid_aspect_ratio")
            names = dict(zip(("Image", "Video", "Audio", "File"), kinds))
            for label, idx in re.findall(r"@(Image|Video|Audio|File)([0-9]+)", args["prompt"]):
                if not 1 <= int(idx) <= len(refs.get(names[label], [])):
                    raise ValueError("invalid_reference_index")
        basis.update(model=model, resolution=spec["resolution"], mode=spec["generation_type"])
        if not self.url or len(self.token) < 32:
            return None
        headers = self.headers(actor["organization_id"], args["project_id"])

        def read(data):
            reply = self.client.post(self.url + "/v1/budget", headers=headers, json=data,
                                     timeout=3, follow_redirects=False)
            if reply.status_code in (401, 403):
                code = "authorization_required" if reply.status_code == 401 else "forbidden"
                raise ChannelError(code, source="apimart", http_status=reply.status_code)
            return budget_response(reply, "apimart", data["action"])

        catalog = read(dict(action="list", operation="video.generate"))
        rows = catalog.get("models") if isinstance(catalog, dict) else None
        if (not supports_quote(rows, model, "video.generate", "USD", spec)
                or catalog.get("source") != "apimart"):
            return None
        return read(dict(action="quote", operation="video.generate", model_id=model, count=1, spec=spec))

    def prepare(self, request, resolve):
        model = request["model"]
        options = request.get("workflow_params")
        if options is None:
            options = {}
        allowed = {"generate_audio"} | ({"source_video_task_id"} if model == MUSE else set())
        if model not in MODELS or not isinstance(options, dict) or set(options) - allowed:
            raise ValueError("unsupported_parameter")
        if "source_video_task_id" in options:
            identifier(options["source_video_task_id"])
        params = {k: request[k] for k in ("mode", "prompt", "duration_seconds", "aspect_ratio")}
        if request.get("resolution") is not None:
            params["resolution"] = request["resolution"]
        params.update(options)
        refs = params["references"] = {}
        raw = request["references"]
        if not isinstance(raw, dict) or set(raw) - {"images", "audios", "videos", "documents"}:
            raise ValueError("invalid_references")
        for kind, items in raw.items():
            if not isinstance(items, list) or len(items) > limits(model)[kind]:
                raise ValueError("invalid_references")
            refs[kind] = []
            for item in items:
                if not isinstance(item, dict) or set(item) - {"artifact_id", "ref_name"} or not resolve:
                    raise ValueError("authorized_artifact_required")
                asset = identifier(item.get("artifact_id"))
                fixed = dict(resolve(request["project_id"], kind, asset))
                if fixed.get("artifact_id") != asset or not fixed.get("version") or not fixed.get("url"):
                    raise ValueError("artifact_identity_mismatch")
                if "ref_name" in item:
                    fixed["ref_name"] = item["ref_name"]
                refs[kind].append(fixed)
        return params

    def headers(self, org, project):
        if not self.url or len(self.token) < 32:
            raise ValueError("channel_unavailable")
        return {"Authorization": "Bearer " + self.token, "X-Caller-Id": "video-mcp",
                "X-Organization-Id": identifier(org), "X-Project-Id": identifier(project)}

    def exchange(self, org, project, path, body=None):
        res = self.client.request("GET" if body is None else "POST", self.url + "/v1/calls" + path,
                                  headers=self.headers(org, project), json=body, follow_redirects=False)
        if res.status_code == 404:
            raise LookupError("call_not_found")
        if res.status_code in (400, 401, 403, 409, 413, 422):
            raise ValueError("apimart_channel_rejected")
        if res.status_code != 200:
            raise ValueError("apimart_response_unknown")
        result = decode_receipt(res)
        if not isinstance(result, dict) or result.get("model") not in MODELS:
            raise ValueError("gateway_identity_mismatch")
        if path == "/preflight":
            if result["model"] != body["model"] or result.get("reserved") is not False:
                raise ValueError("gateway_identity_mismatch")
            return result
        if not isinstance(result.get("call_id"), str) or str(uuid.UUID(result["call_id"])) != result["call_id"]:
            raise ValueError("gateway_identity_mismatch")
        required = {"task_id", "status", "accepted", "collection", "estimate_usd", "rate_version", "settlement_usd"}
        if not required.issubset(result):
            raise ValueError("apimart_response_unknown")
        status, accepted = result["status"], result["accepted"]
        if status == "acceptance_unknown":
            consistent = accepted is None
        elif status == "rejected":
            consistent = type(accepted) in (int, bool) and accepted == 0
        else:
            consistent = (status in ("queued", "in_queue", "in_progress", "completed", "failed")
                          and type(accepted) in (int, bool) and accepted == 1)
        collections = ("collecting", "saved", "failed") if status == "completed" else ("pending",)
        if not consistent or result["collection"] not in collections:
            raise ValueError("apimart_response_unknown")
        if result["collection"] == "saved" and (
                type(result.get("size")) is not int or result["size"] <= 0
                or not isinstance(result.get("sha256"), str) or not re.fullmatch("[0-9a-f]{64}", result["sha256"])):
            raise ValueError("apimart_response_unknown")
        return result

    def submit(self, org, task, request, resolve=None):
        project = request["project_id"]
        body = dict(task_id=identifier(task), operation_id=task, model=request["model"],
                    account_id=identifier(request["channel_account_id"]), parameters=self.prepare(request, resolve))
        try:
            result = self.exchange(org, project, "", body)
        except httpx.TransportError:
            # A rejected lookup says nothing about acceptance of the earlier POST.
            try:
                result = self.lookup(org, project, task)
            except ValueError as exc:
                raise ValueError("apimart_response_unknown") from exc
        if result["task_id"] != task or result["model"] != request["model"]:
            raise ValueError("gateway_identity_mismatch")
        return result

    def lookup(self, org, project, task):
        result = self.exchange(org, project, "/by-idempotency/" + identifier(task))
        if result["task_id"] != task:
            raise ValueError("gateway_identity_mismatch")
        return result

    def poll(self, org, project, call):
        result = self.exchange(org, project, "/" + str(uuid.UUID(call)))
        if result["call_id"] != call:
            raise ValueError("gateway_identity_mismatch")
        return result

    def original(self, org, project, receipt):
        call = str(uuid.UUID(receipt["call_id"]))
        res = self.client.get(self.url + "/v1/calls/" + call + "/result",
                              headers=self.headers(org, project), follow_redirects=False)
        if (res.status_code != 200 or len(res.content) != receipt["size"]
                or hashlib.sha256(res.content).hexdigest() != receipt["sha256"]):
            raise ValueError("original_unavailable")
        return res.content

    def acknowledge(self, org, project, call, proof):
        return self.exchange(org, project, "/" + str(uuid.UUID(call)) + "/artifact-receipt", proof)
