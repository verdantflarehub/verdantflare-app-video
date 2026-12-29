"""Price queries must never call a task or upload handler."""
from datetime import datetime, timezone
import math
import os
import re

import httpx
from jsonschema import Draft202012Validator

from . import muse, muse_budget

from . import operator_forward
from .channel_errors import ChannelError
from .execution_fields import LIMITS, UPGRADE, unsupported_h3_option, workflow_control
from .generation_route import H3_LIMITS, H3_ROUTES, MODERN_H3_SERVICES, direct_h3_error, explicit_route_for_model


SCHEMA = {
    "name": "video.budget",
    "description": "Estimate native costs without uploading media, reserving funds or starting a job.",
    "inputSchema": {"type": "object", "required": ["tool", "arguments"], "additionalProperties": False,
                    "properties": {"tool": {"type": "string"}, "arguments": {"type": "object"}}},
}
UNITS = {"google": "USD", "grok": "USD", "fal": "USD", "apimart": "USD",
         "google-flow": "credits", "higgsfield": "credits", "jimeng": "credits"}
GENERATORS = {"video.create", "video.generate"}
PROCESSING = {"interpolate", "regenerate_2k", "depth", "lipsync", "motion_transfer",
              "character_swap", "tela.render", "sr", "h3.latent.upscale"}
SHOTS = {"video.production_shoot", "video.shot_generate"}


def invalid(key):
    return {"error": {"code": "invalid_argument", "field": "arguments." + key}}


def decimal_amount(value):
    # Amounts are native decimal strings. Arithmetic would round long quotes.
    if isinstance(value, str) and re.fullmatch(r"[0-9]+(?:[.][0-9]+)?", value):
        return value
    return None


def price(executor, actor, route, args, basis):
    # Some provider preflights stage reference files. Do not enter those paths.
    params = {k: args.get(k) for k in ("project_id", "prompt", "model", "aspect_ratio", "resolution",
                                      "mode", "quality_profile")}
    params.update(duration_seconds=basis["duration_seconds"], references={})
    if route == "google":
        return executor.google.budget(actor, args, basis)
    if route == "jimeng":
        return executor.jimeng.budget(actor, args, basis)
    if route == "fal":
        return executor.fal.budget(actor, args, basis)
    if route == "apimart":
        return executor.apimart.budget(actor, args, basis)
    if route not in {"grok", "google-flow", "higgsfield"}:
        return None
    adapter = getattr(executor, route.replace("-", "_"))
    if route == "grok":
        params["references"] = args.get("references") or {}
        request = adapter.budget_spec(**params)
    elif route == "google-flow":
        params.update(upscale=args.get("upscale"), references=args.get("references") or {})
        request = adapter.budget_spec(**params)
    else:
        params["references"] = args.get("references") or {}
        request, _ = adapter.budget_spec(**params)
    for key in ("model", "aspect_ratio", "resolution", "mode"):
        if request.get(key):
            basis[key] = request[key]
    if route == "google-flow":
        return adapter.quote(request, actor)
    if route == "higgsfield":
        if not adapter.enabled or not adapter.configured():
            return None
        adapter.authorize_member(actor)
        return adapter.quote(request)
    return adapter.budget(request)


def workflow_quote(result, workflow, quote):
    """Accept only a single pinned invocation. Never copy raw provider metadata."""
    basis = quote.get("basis") if isinstance(quote, dict) else None
    if (not isinstance(basis, dict) or quote.get("tool") != "api.invoke"
            or basis.get("operation") != "api.invoke"
            or type(basis.get("count")) is not int or basis["count"] != 1
            or basis.get("output_modality") != "video"
            or any(basis.get(k) != workflow[k] for k in ("endpoint_slug", "version"))):
        return result
    specs = basis.get("specifications", [])
    if not isinstance(specs, list) or any(not isinstance(row, dict) for row in specs):
        return result
    keys = ("width", "height", "batch_size", "frames", "num_frames", "steps", "length")
    details = {k: workflow[k] for k in ("endpoint_slug", "version")}
    details["specifications"] = [{k: row[k] for k in keys if type(row.get(k)) is int and row[k] > 0}
                                 for row in specs]
    for key in ("node_count", "output_nodes", "media_count"):
        if type(basis.get(key)) is int:
            details[key] = basis[key]
    result["basis"]["workflow"] = details
    items = quote.get("items")
    if basis.get("local_only") is True:
        if (quote.get("status") == "free" and items == []
                and quote.get("points", False) is None and quote.get("reason", False) is None):
            result.update(status="free", items=[], points=None, reason=None)
        return result
    if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
        return result
    item = items[0]
    amount, unit = item.get("amount"), item.get("unit")
    if (item.get("source") != "comfyui" or "amount" not in item
            or (amount is not None and (not isinstance(amount, str)
                                        or not re.fullmatch(r"[0-9]+(?:[.][0-9]+)?", amount)))
            or (unit is not None and (not isinstance(unit, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,40}", unit)))
            or (amount is not None and not unit)):
        return result
    status = "estimated" if amount is not None else "unknown"
    reason = quote.get("reason")
    if quote.get("status") != status or (amount is not None and reason is not None):
        return result
    if status == "unknown" and reason not in (
        "worker_image_digest_unknown", "worker_image_digest_mismatch", "workflow_source_unverified",
    ):
        reason = "rate_unknown"
    # Only platform pricing can assign points. Keep the provider's native unit.
    result.update(status=status, items=[dict(source="comfyui", amount=amount, unit=unit)],
                  points=None, reason=reason)
    return result


def internal_gpu(executor, service, *, operator_only=False):
    owner = operator_forward.TELA if service == "tela.render" else operator_forward.OPERATOR_FOR_SERVICE.get(service)
    endpoint = operator_forward.operator_url(owner) if owner else ""
    if endpoint or operator_only:
        return endpoint in (f"http://{owner}-control:8080/mcp",
                            f"http://{owner}-control.verdantflare-app.svc.cluster.local:8080/mcp")
    # Direct workers can be configured independently of their operator aliases.
    if service in operator_forward.ROUTE_WORKLOAD or service in ("h3", "local", "h3-sol", "h3-vdn"):
        name = operator_forward.ROUTE_WORKLOAD.get(service) or {
            "h3": "video-minimax-h3", "local": "video-minimax-h3",
            "h3-sol": "video-minimax-h3-sol", "h3-vdn": "video-minimax-h3-vdn",
        }[service]
        routes = getattr(executor, "runtime_routes", None)
        if not isinstance(routes, dict):
            return False
        if service in routes:
            origin = routes[service].get("url")
        elif service == "h3-sol":
            origin = executor.sol_url
        elif service == "h3" or (service in ("h3-fasth3", "local") and service == executor.runtime_route):
            origin = executor.runtime_url
        else:
            return False
    elif service == "video-refvsr":
        name, origin = service, os.environ.get("VIDEO_REFVSR_RUNTIME_URL", "").strip().rstrip("/")
    elif service == "depth":
        name, origin = "video-depth-anything", executor.depth.url
    else:
        name = {"sr": "video-super-resolution", "interpolate": "video-frame-interpolation",
                "h3.latent.upscale": "video-h3-latent-upscaler", "lipsync": "video-lipsync",
                "regenerate_2k": "video-minimax-h3-regenerate-2k",
                "character_swap": "video-minimax-h3-character-swap"}.get(service)
        workers = getattr(executor, "processing", None)
        if not name or not isinstance(workers, dict):
            return False
        origin = getattr(workers.get(service.replace(".", "-")), "url", None)
        if service in {"character_swap", "regenerate_2k", "lipsync"}:
            override = os.environ.get(f"VIDEO_{service.upper()}_RUNTIME_URL", "").strip()
            origin = override.rstrip("/") if override else origin
    return origin in (f"http://{name}:8000", f"http://{name}.verdantflare-app.svc.cluster.local:8000")


def gpu_quote(result, executor, service, source, stages=None):
    # A local generator does not establish the provenance of its delivery steps.
    steps = []
    unknown = []
    for name in (service, *(stages or ())):
        # Fixed shots require the operator. Only ordinary generation can use direct workers.
        local = internal_gpu(executor, name, operator_only=result["tool"] in SHOTS)
        steps.append(dict(operation=name, status="free" if local else "unknown"))
        if not local:
            unknown.append(dict(source=source if name == service else name, unit=None, amount=None))
    if stages:
        result["basis"]["steps"] = steps
    if unknown:
        result.update(status="unknown", reason="rate_unknown", items=unknown)
    else:
        result.update(status="free", items=[], reason=None)
    return result


def direct_h3_invalid_field(route, args, duration, refs):
    from . import image_guides, singularity
    from .regenerate import ROUTE_QUALITY_PROFILE

    if args.get("mode") is not None and (route not in MODERN_H3_SERVICES or args["mode"] != "reference_to_video"):
        return "mode"
    if args.get("quality_profile") not in (None, ROUTE_QUALITY_PROFILE.get(route, "du-0")):
        return "quality_profile"
    for key, check in (("audio_guidance", singularity.check_audio_guidance),
                       ("image_guidance", singularity.check_image_guidance)):
        try:
            check(args.get(key), route)
        except ValueError:
            return key
    try:
        image_guides.check_route(args.get("image_guides"), route, args.get("image_guidance"))
    except ValueError:
        return "image_guides"
    ratio = args.get("aspect_ratio") or "16:9"
    error = direct_h3_error(route, args.get("model") or "minimax-h3-ref2va", args["prompt"],
                            duration, ratio, refs, args.get("audio_guidance"))
    if error:
        return error[0]
    if any(len(refs.get(kind, [])) > limit for kind, limit in H3_LIMITS.items()):
        return "references"
    if ratio == "adaptive" and not (refs.get("images") or refs.get("videos")):
        return "aspect_ratio"
    if args.get("image_guidance") == "first_frame" and not refs.get("images"):
        return "references"
    if args.get("image_guides") is not None:
        try:
            image_guides.validate_indices(args["image_guides"], len(refs.get("images", [])),
                                          h3_basis(route, duration)["base_frames"])
        except ValueError:
            return "image_guides"
    return None


def h3_basis(route, seconds):
    # Both H3 engines use the 24 fps, 17k+5 base grid before optional interpolation.
    return dict(route=route, duration_seconds=seconds, base_frames=5 + ((seconds * 24 - 5 + 16) // 17) * 17,
                inference_steps=4 if route == "h3-singularity" else 8)


def tela_basis(args):
    # Project only declared geometry. The operator owns inventory, weights and media validation.
    spec = args["arguments"]
    if args.get("source", "mcp") not in ("ui", "mcp"):
        raise ValueError("source")
    if spec.get("project_id", args["project_id"]) != args["project_id"]:
        raise ValueError("project_id")
    mode = spec.get("mode")
    if mode not in ("T2VA", "I2VA", "FL2VA", "REF2VA", "Extend", "Dub", "Inpaint", "FaceFix"):
        raise ValueError("mode")
    required = {"I2VA": ("first",), "FL2VA": ("first", "last"), "Extend": ("source",),
                "Dub": ("source",), "FaceFix": ("source", "mask"), "Inpaint": ("source", "mask")}
    for key in required.get(mode, ()):
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            raise ValueError(key)
    if mode == "REF2VA" and not any(spec.get(k) for k in ("source", "reference", "audio")):
        raise ValueError("reference")
    if mode in ("Inpaint", "FaceFix"):
        strength = spec.get("denoise")
        if type(strength) not in (int, float) or not 0 < strength <= 1:
            raise ValueError("denoise")
    if not all(isinstance(spec.get(k), str) and spec[k].strip() for k in ("prompt", "revision", "version")):
        raise ValueError("parameters")
    if type(spec.get("seed")) is not int or not 0 <= spec["seed"] <= 2147483647:
        raise ValueError("seed")
    basis = {"mode": mode}
    follow = mode == "REF2VA" and spec.get("source") is not None
    if mode in ("Dub", "Inpaint", "FaceFix"):
        if any(k in spec for k in ("width", "height", "seconds")):
            raise ValueError("geometry")
    else:
        if not follow or "width" in spec or "height" in spec:
            for k in ("width", "height"):
                value = spec.get(k)
                if type(value) is not int or not 32 <= value <= 2147483647 or value % 32:
                    raise ValueError(k)
                basis[k] = value
        if not follow or "seconds" in spec:
            seconds = spec.get("seconds")
            if type(seconds) not in (int, float) or not 0 < seconds <= (2147483647 - 17) / 24:
                raise ValueError("seconds")
            basis.update(seconds=seconds, frames=5 + 17 * math.ceil((math.ceil(seconds * 24) - 5) / 17))
    if "window_frames" in spec:
        if (spec["window_frames"] not in (124, 209) or "example" in spec
                or mode not in ("I2VA", "REF2VA", "FaceFix")):
            raise ValueError("window_frames")
        basis["window_frames"] = spec["window_frames"]
    if "example" in spec:
        if (spec["example"] != "crush" or not follow or not spec.get("reference")
                or spec["seed"] != 1489 or "width" in basis or "seconds" in basis):
            raise ValueError("example")
        basis["frames"] = 73
    return basis


def processing_basis(service, args):
    # Only report normalized cost drivers. No source ID, prompt or unverified media duration.
    if service == "tela.render":
        return tela_basis(args)
    if any(k.endswith("_artifact_id") and isinstance(v, str) and not v.strip() for k, v in args.items()):
        raise ValueError("media")
    if service in ("depth", "interpolate"):
        from .processing_fixed import parameters
        return parameters(service, args)
    if service in ("motion_transfer", "character_swap", "lipsync"):
        seed = args.get("seed", 0)
        if type(seed) is not int or not 0 <= seed <= 0x7fffffff:
            raise ValueError("seed")
    if service in ("lipsync", "character_swap"):
        from .character_swap import validate_swap_options
        from .lipsync import validate_lipsync_options
        try:
            if service == "lipsync":
                return dict(inference_steps=validate_lipsync_options(args)["inference_steps"])
            return dict(resolution_preset=validate_swap_options(args)["resolution_preset"])
        except ValueError as exc:
            field = str(exc).removeprefix("invalid_").removeprefix("unsupported_")
            raise ValueError(field if field in args else "prompt") from None
    if service == "motion_transfer":
        if args.get("audio_mode", "preserve_source") not in ("preserve_source", "mute"):
            raise ValueError("audio_mode")
        mode = args.get("environment_mode", "model_default")
        if mode not in ("model_default", "reference_image") or (mode == "reference_image") != bool(args.get("environment_image_artifact_id")):
            raise ValueError("environment_mode")
    fields = {
        "regenerate_2k": ("grid_mode", ("budget_1440p", "exact_2x")),
        "motion_transfer": ("quality_preset", ("standard", "draft")),
    }
    key, choices = fields[service]
    value = args.get(key, choices[0])
    if value not in choices:
        raise ValueError(key)
    return {key: value}


def estimate(executor, authorize, tool, args, schema):
    from .delivery import BUDGET_ACCESS, BudgetAccessError
    token = BUDGET_ACCESS.set(True)
    try:
        return _estimate(executor, authorize, tool, args, schema)
    except BudgetAccessError as exc:
        return {"error": {"code": str(exc)}}
    finally:
        BUDGET_ACCESS.reset(token)


def _estimate(executor, authorize, tool, args, schema):
    if not schema or not tool.startswith("video.") or tool == "video.budget":
        return {"error": {"code": "tool_not_found"}}
    for key in LIMITS:
        if key in args:
            return {"error": {"code": "unsupported_parameter", "field": key,
                              "message": "Update the client and use video.budget."}}
    execution_key = "operation_id" if tool == "video.archive_candidate" else "idempotency_key"
    required = [k for k in schema.get("required", []) if k != execution_key]
    for key in required:
        if key not in args:
            return invalid(key)
    validator = Draft202012Validator({**schema, "required": required, "additionalProperties": False})
    problem = next(validator.iter_errors(args), None)
    if problem:
        return invalid(str(next(iter(problem.path), "parameters")))
    if tool in {"video.status", "video.result", "video.cancel"}:
        # The generated schema has optional aliases. Do not quote an empty
        # lookup or resolve an operator task just to validate its locator.
        if tool == "video.status" and ("project_id" in args or "idempotency_key" in args):
            from .artifacts import PROJECT_ID_PATTERN
            if "task_id" in args or "video_task_id" in args:
                return invalid("task_id" if "task_id" in args else "video_task_id")
            if not PROJECT_ID_PATTERN.fullmatch(args.get("project_id") or ""):
                return invalid("project_id")
            key = args.get("idempotency_key")
            if not key or key != key.strip() or len(key) > 128:
                return invalid("idempotency_key")
        else:
            tid, alias = args.get("task_id"), args.get("video_task_id")
            if tid and alias and tid != alias:
                return invalid("video_task_id")
            if not (alias or tid or "").strip():
                return invalid("video_task_id" if "video_task_id" in args else "task_id")
    project = args.get("project_id")
    if "project_id" in required and not (project or "").strip():
        return invalid("project_id")
    access = {}
    if tool == "video.production_shoot":
        from .imports import UUID7
        if not UUID7.fullmatch(project):
            return invalid("project_id")
        if not UUID7.fullmatch(args["attempt"]):
            return invalid("attempt")
        action = args["action"]
        if action not in ("preflight", "status", "submit"):
            return invalid("action")
        # Project snapshots use bare hex. Only Video preflight adds the algorithm prefix.
        if not re.fullmatch(r"[0-9a-f]{64}", args["input_digest"]):
            return invalid("input_digest")
        native = args.get("preflight_digest")
        if native and not re.fullmatch(r"sha256:[0-9a-f]{64}", native):
            return invalid("preflight_digest")
    elif tool == "video.archive_candidate":
        from .video_candidate import invalid_candidate
        field = invalid_candidate(project, args["expected_revision_id"], args["task_id"],
                                  args["expected_sha256"], args["direction"], args.get("operation_id"))
        if field:
            return invalid(field)
        access["budget_revision"] = args["expected_revision_id"]
    elif tool == "video.prepare_first_frame":
        from .first_frame import invalid_frame
        field = invalid_frame(project, args["artifact_id"], args["source_sha256"], args["route"],
                              args["model"], args["quality_profile"], args["aspect_ratio"], args["duration_seconds"])
        if field:
            return invalid(field)
    elif tool == "video.inspect_result":
        from .result_inspection import invalid_target
        field = invalid_target(project, args["task_id"], args["artifact_id"])
        if field:
            return invalid(field)
    service = tool.removesuffix(".generate").removeprefix("video.")
    processing = service in PROCESSING
    actor = None
    if project and service != "h3.latent.upscale":
        try:
            write = processing or tool in GENERATORS | SHOTS | {"video.prepare_first_frame", "video.archive_candidate"}
            actor = authorize(executor.client, project, require_write=write, **access)
        except (ValueError, PermissionError, httpx.HTTPError):
            return {"error": {"code": "project_access_denied"}}
    if tool in GENERATORS or tool == "video.preflight":
        field = workflow_control(args.get("workflow_params"))
        if field:
            return {"error": {"code": "unsupported_parameter", "field": field, "message": UPGRADE}}
    basis = {"count": 1}
    result = dict(tool=tool, estimated_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                  basis=basis, status="free", items=[], reason=None, points=None)
    if tool == "video.production_shoot":
        action = args["action"]
        basis["action"] = action
        if action == "submit":
            from .film import FIXED
            basis["route"] = FIXED["route"]
            return gpu_quote(result, executor, FIXED["route"], operator_forward.ENGINE_CLUSTER)
        return result
    if tool == "video.shot_generate":
        from .h3_shot import compile_shot
        from .shot_preflight import verify_delivery
        inputs = (args["shot_yaml"], args.get("bindings"), args.get("crew_yaml"))
        try:
            plan = compile_shot(*inputs)
            verify_delivery(*inputs, plan)
        except ValueError:
            return invalid("shot_yaml")
        if plan["digest"] != args["preview_digest"]:
            return invalid("preview_digest")
        if plan["unbound_assets"] or plan.get("handoff", {}).get("blockers"):
            return invalid("bindings")
        spec = plan["request"]
        seconds = spec["duration_seconds"]
        basis.update(h3_basis("h3-fasth3", seconds), aspect_ratio=spec["aspect_ratio"])
        return gpu_quote(result, executor, "h3-fasth3", operator_forward.ENGINE_CLUSTER, spec.get("postprocess"))
    if not processing and tool not in GENERATORS and not tool.endswith(".generate"):
        return result
    result.update(status="unknown", reason="estimate_unavailable")
    if processing:
        if service == "tela.render":
            for key in LIMITS:
                if key in args["arguments"]:
                    return {"error": {"code": "unsupported_parameter", "field": key,
                                      "message": "Update the client and use video.budget."}}
        try:
            if service == "h3.latent.upscale":
                from .h3_latent import quote_dimensions
                basis.update(quote_dimensions(executor.tasks, executor.client, authorize, args))
            elif service == "sr":
                from .sr_fixed import budget_basis
                basis.update(budget_basis(executor, args))
                if basis["backend"] == "video-refvsr":
                    return gpu_quote(result, executor, "video-refvsr", "video-refvsr")
            else:
                basis.update(processing_basis(service, args))
        except ValueError as exc:
            return invalid(str(exc))
        owner = operator_forward.OPERATOR_FOR_SERVICE.get(service)
        source = owner if owner and (service == "motion_transfer" or operator_forward.operator_url(owner)) else service
        if service == "tela.render":
            source = operator_forward.TELA
        stages = None
        if service == "regenerate_2k":
            from .delivery import normalize_regenerate_postprocess
            try:
                stages = normalize_regenerate_postprocess(args.get("postprocess"))
            except ValueError:
                return invalid("postprocess")
        return gpu_quote(result, executor, service, source, stages)
    if tool not in GENERATORS:
        result["items"] = [dict(source=None, unit=None, amount=None)]
        return result
    route = explicit_route_for_model(args.get("route"), args.get("model"))
    if muse.apimart_only(args.get("model")) and args.get("route") != "apimart":
        return invalid("route")
    if muse.selected(route, args.get("model")):
        route = "muse"
    route = route or executor.runtime_route
    personal = route == "muse"
    # Only H3 can include a delivery pipeline in the generation request.
    if args.get("postprocess") is not None and route not in {"h3", "local", "h3-fasth3", "h3-singularity"}:
        return invalid("postprocess")
    if not personal and route not in UNITS and route != "comfyui" and route not in H3_ROUTES:
        return invalid("route")
    if route in UNITS or route == "comfyui":
        # Match generate() before discarding options to build a channel's pricing spec.
        for field in ("audio_guidance", "image_guidance", "image_guides"):
            if args.get(field) is not None:
                return invalid(field)
        if route == "jimeng" and args.get("quality_profile") is not None:
            return invalid("quality_profile")
        if args.get("channel_account_id") is not None:
            if route in {"higgsfield", "comfyui"}:
                return invalid("channel_account_id")
            if route in {"fal", "google-flow", "apimart"}:
                from .providers import apimart, fal, google_flow
                validate = {"fal": fal.normalize_account, "google-flow": google_flow.validate_account,
                            "apimart": apimart.identifier}[route]
                args = args.copy()
                try:
                    validate(args.pop("channel_account_id"))
                except ValueError:
                    return invalid("channel_account_id")
        if route not in {"comfyui", "jimeng", "apimart"} and args.get("workflow_params") is not None:
            return invalid("workflow_params")
        if route != "google-flow" and args.get("upscale") is not None:
            return invalid("upscale")
    duration = args.get("duration_seconds", 5)
    if type(duration) is not int or duration < 1:
        return invalid("duration_seconds")
    if not args.get("prompt", "").strip() and route not in {"jimeng", "apimart"}:
        return invalid("prompt")
    refs = args.get("references") or {}
    if not isinstance(refs, dict) or any(not isinstance(values, list) for values in refs.values()):
        return invalid("references")
    basis.update(route=route, duration_seconds=duration,
                 reference_count=sum(len(values) for values in refs.values()))
    for key in ("model", "aspect_ratio", "resolution", "mode", "quality_profile", "upscale"):
        if args.get(key) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", args[key]):
            basis[key] = args[key]
    if personal:
        return muse_budget.quote(result, actor, project, args)
    item = dict(source=route, unit=UNITS.get(route), amount=None)
    result["items"] = [item]
    if route in H3_ROUTES:
        field = unsupported_h3_option(args)
        if field:
            return invalid(field)
    h3_operator = route in {*MODERN_H3_SERVICES, "h3", "local"} and operator_forward.operator_url(
        operator_forward.ENGINE_CLUSTER)
    if route in H3_ROUTES and not h3_operator:
        field = direct_h3_invalid_field(route, args, duration, refs)
        if field:
            return invalid(field)
    if route in MODERN_H3_SERVICES or (route in {"h3", "local"} and h3_operator):
        if route in {"h3", "local"} and args.get("model") not in (None, "", "minimax-h3-ref2va", "MiniMaxAI/MiniMax-H3"):
            return result
        if duration > 20:
            return invalid("duration_seconds")
        service = "h3-singularity" if route == "h3-singularity" else "h3-fasth3"
        basis.update(h3_basis(service, duration))
        if h3_operator:
            if args.get("audio_guidance") is not None:
                return invalid("audio_guidance")
            # Guided requests run the direct worker validator before forwarding.
            if args.get("image_guides") is not None:
                field = direct_h3_invalid_field(service, args, duration, refs)
                if field:
                    return invalid(field)
            item["source"] = operator_forward.ENGINE_CLUSTER
        from .delivery import normalize
        try:
            stages = normalize(args.get("postprocess"), service)
        except ValueError:
            return invalid("postprocess")
        return gpu_quote(result, executor, service, item["source"], stages)
    if route in ("h3", "local", "h3-sol", "h3-vdn"):
        if args.get("postprocess") is not None:
            return invalid("postprocess")
        return gpu_quote(result, executor, route, route)
    try:
        if route == "comfyui":
            workflow, quote = executor.comfyui.quote(args)
            return workflow_quote(result, workflow, quote)
        quote = price(executor, actor, route, args, basis)
        if route in {"google", "grok", "fal", "jimeng", "apimart", "higgsfield", "google-flow"}:
            if not isinstance(quote, dict) or quote.get("unit") != UNITS[route]:
                return result
            if route in {"google", "grok", "apimart", "google-flow"}:
                if (quote.get("source") != route or quote.get("operation") != "video.generate"
                        or not basis.get("model") or quote.get("model_id") != basis["model"]
                        or type(quote.get("count")) is not int or quote["count"] != 1
                        or "amount" not in quote or "reason" not in quote):
                    return result
                if quote.get("status") in ("unknown", "partial"):
                    reason = quote["reason"]
                    if quote["amount"] is not None or not isinstance(reason, str) or not re.fullmatch("[a-z][a-z0-9_]*", reason):
                        return result
                    if quote["status"] == "unknown" and "items" in quote:
                        return result
                    if quote["status"] == "partial":
                        parts = quote.get("items")
                        if not isinstance(parts, list) or len(parts) != 1 or not isinstance(parts[0], dict):
                            return result
                        subtotal = decimal_amount(parts[0].get("amount"))
                        if subtotal is None or parts[0].get("unit") != UNITS[route]:
                            return result
                        result["items"].insert(0, dict(source=route, unit=UNITS[route], amount=subtotal))
                        result["status"] = "partial"
                    result["reason"] = reason
                    return result
                if quote.get("status") != "estimated" or quote["reason"] is not None or "items" in quote:
                    return result
            reason = quote.get("reason_code") or quote.get("reason")
            if route == "fal" and reason == "budget_catalog_empty":
                result["reason"] = reason
                return result
            if reason in ("price_table_expired", "price_unknown", "rate_unknown", "pricing_review_required",
                          "provider_usage_required", "audio_duration_unknown"):
                result["reason"] = reason
                return result
            quote = quote.get("amount")
        item["amount"] = decimal_amount(quote)
    except ChannelError as exc:
        if route == "google-flow" and exc.code == "capability_not_supported" and exc.http_status == 422:
            return {"error": {"code": exc.code, "field": "arguments.model"}}
        if route == "google" and exc.code == "model_retired":
            return {"error": {"code": "model_retired", "field": "arguments.model"}}
        if exc.code in {"project_access_denied", "authorization_required", "forbidden"}:
            return {"error": {"code": exc.code}}
        if exc.http_status in (401, 403):
            code = "authorization_required" if exc.http_status == 401 else "forbidden"
            return {"error": {"code": code}}
    except PermissionError:
        return {"error": {"code": "project_access_denied"}}
    except (httpx.HTTPError, OSError):
        pass
    except ValueError as exc:
        if route == "apimart" and str(exc) == "document_resolution_unavailable":
            return {"error": {"code": "document_resolution_unavailable", "field": "arguments.references.documents"}}
        return invalid("parameters")
    if item["amount"] is not None:
        result.update(status="estimated", reason=None)
    return result
