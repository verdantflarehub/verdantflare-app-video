"""Price queries must never call a task or upload handler."""
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import re

import httpx
from jsonschema import Draft202012Validator

from .channel_errors import ChannelError


LIMITS = ("budget_limit", "budget_unit", "price_ceiling", "budget_per_call", "total_budget",
          "points", "platform_points")
SCHEMA = {
    "name": "video.budget",
    "description": "Estimate native costs without uploading media, reserving funds or starting a job.",
    "inputSchema": {"type": "object", "required": ["tool", "arguments"], "additionalProperties": False,
                    "properties": {"tool": {"type": "string"}, "arguments": {"type": "object"}}},
}
UNITS = {"google": "USD", "grok": "USD", "fal": "USD", "apimart": "USD",
         "google-flow": "credits", "higgsfield": "credits", "jimeng": "credits"}
GENERATORS = {"video.create", "video.generate"}
OTHER_WORK = {"video.character_swap", "video.motion_transfer", "video.lipsync", "video.depth",
              "video.sr", "video.interpolate", "video.regenerate_2k", "video.tela.render",
              "video.production_shoot", "video.shot_generate"}


def invalid(key):
    return {"error": {"code": "invalid_argument", "field": "arguments." + key}}


def decimal_amount(value):
    if not isinstance(value, (int, float, str)) or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value))
        if number.is_finite() and number >= 0 and abs(number.as_tuple().exponent) <= 32:
            return format(abs(number), "f")
    except InvalidOperation:
        pass
    return None


def price(executor, actor, route, args, basis):
    # Some provider preflights stage reference files. Do not enter those paths.
    if (basis["reference_count"] and route not in {"google-flow", "fal", "jimeng"}) or args.get("image_guides") or args.get("postprocess"):
        return None
    params = {k: args.get(k) for k in ("project_id", "prompt", "model", "aspect_ratio", "resolution",
                                      "mode", "quality_profile")}
    params.update(duration_seconds=basis["duration_seconds"], references={})
    if route == "jimeng":
        return executor.jimeng.budget(actor, args, basis)
    if route == "fal":
        return executor.fal.budget(actor, args, basis)
    if route == "apimart":
        if not args.get("channel_account_id"):
            return None
        result = executor.apimart.orders.preflight(**params, workflow_params=args.get("workflow_params"),
                                                  channel_account_id=args["channel_account_id"])
        return result.get("estimate_usd")
    if route not in {"google", "grok", "google-flow", "higgsfield"}:
        return None
    adapter = getattr(executor, route.replace("-", "_"))
    if route == "google-flow":
        params.update(upscale=args.get("upscale"), references=args.get("references") or {})
        request = adapter.budget_spec(**params)
    else:
        request, _ = adapter.normalize(**params)
    for key in ("model", "aspect_ratio", "resolution", "mode"):
        if request.get(key):
            basis[key] = request[key]
    if route == "google-flow":
        if not adapter.enabled or not adapter.configured():
            return None
        headers = adapter.headers(request["project_id"], adapter.authorize_member(actor))
        result = adapter.response(adapter.client.post(adapter.url + "/v1/cost", headers=headers,
                                                      json=adapter.payload(request), timeout=3))
        return result.get("credits")
    if route == "higgsfield":
        if not adapter.enabled or not adapter.configured() or request.get("sources"):
            return None
        adapter.authorize_member(actor)
        return adapter.quote(dict(request, prompt="budget")).get("credits")
    if route == "grok":
        return adapter.budget(request)
    # Omni prices video output by duration and resolution. Text charges remain unknown.
    return adapter.preflight(dict(request, prompt="budget"), channel_account_id=args.get("channel_account_id")).get("quote")


def workflow_quote(result, workflow, quote):
    """Accept only a single pinned invocation. Never copy raw provider metadata."""
    basis = quote.get("basis") if isinstance(quote, dict) else None
    if (not isinstance(basis, dict) or quote.get("tool") != "api.invoke"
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
    items, points = quote.get("items"), quote.get("points")
    if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
        return result
    item = items[0]
    amount, unit = item.get("amount"), item.get("unit")
    if (item.get("source") != "comfyui" or "amount" not in item
            or any(x is not None and (not isinstance(x, str) or not re.fullmatch(r"[0-9]+(?:[.][0-9]+)?", x))
                   for x in (amount, points))
            or (unit is not None and (not isinstance(unit, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,40}", unit)))
            or (amount is not None and not unit)):
        return result
    status = "estimated" if amount is not None else "unknown"
    if quote.get("status") == status:
        result.update(status=status, items=[dict(source="comfyui", amount=amount, unit=unit)],
                      points=points, reason=None if amount is not None else "rate_unknown")
    return result


def estimate(executor, authorize, tool, args, schema):
    if not schema or not tool.startswith("video.") or tool == "video.budget":
        return {"error": {"code": "tool_not_found"}}
    for key in LIMITS:
        if key in args:
            return {"error": {"code": "unsupported_parameter", "field": key,
                              "message": "Update the client and use video.budget."}}
    required = [k for k in schema.get("required", []) if k != "idempotency_key"]
    for key in required:
        if key not in args:
            return invalid(key)
    validator = Draft202012Validator({**schema, "required": required, "additionalProperties": False})
    problem = next(validator.iter_errors(args), None)
    if problem:
        return invalid(str(next(iter(problem.path), "parameters")))
    project = args.get("project_id")
    if "project_id" in required and not (project or "").strip():
        return invalid("project_id")
    actor = None
    if project:
        try:
            actor = authorize(executor.client, project, require_write=tool in GENERATORS)
        except (ValueError, PermissionError, httpx.HTTPError):
            return {"error": {"code": "project_access_denied"}}
    basis = {"count": 1}
    result = dict(tool=tool, estimated_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                  basis=basis, status="free", items=[], reason=None, points=None)
    if tool not in GENERATORS | OTHER_WORK and not tool.endswith(".generate"):
        return result
    result.update(status="unknown", reason="estimate_unavailable")
    if tool not in GENERATORS:
        result["items"] = [dict(source=None, unit=None, amount=None)]
        return result
    route = args.get("route") or executor.runtime_route
    if route not in UNITS and route not in {"local", "comfyui", "h3", "h3-fasth3", "h3-vdn",
                                          "h3-sol", "h3-singularity"}:
        return invalid("route")
    duration = args.get("duration_seconds", 5)
    if type(duration) is not int or duration < 1:
        return invalid("duration_seconds")
    if not args.get("prompt", "").strip() and route != "jimeng":
        return invalid("prompt")
    refs = args.get("references") or {}
    if not isinstance(refs, dict) or any(not isinstance(values, list) for values in refs.values()):
        return invalid("references")
    basis.update(route=route, duration_seconds=duration,
                 reference_count=sum(len(values) for values in refs.values()))
    for key in ("model", "aspect_ratio", "resolution", "mode", "quality_profile", "upscale"):
        if args.get(key) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", args[key]):
            basis[key] = args[key]
    item = dict(source=route, unit=UNITS.get(route), amount=None)
    result["items"] = [item]
    try:
        if route == "comfyui":
            if args.get("image_guides") or args.get("postprocess"):
                return result
            workflow, quote = executor.comfyui.quote(args)
            return workflow_quote(result, workflow, quote)
        quote = price(executor, actor, route, args, basis)
        if route in {"google", "grok", "fal", "jimeng"}:
            if not isinstance(quote, dict) or quote.get("unit") != UNITS[route]:
                return result
            reason = quote.get("reason_code") or quote.get("reason")
            if reason in ("price_table_expired", "price_unknown", "rate_unknown", "pricing_review_required",
                          "provider_usage_required", "audio_duration_unknown"):
                result["reason"] = reason
                return result
            if route == "google" and quote.get("complete") is False:
                subtotal = decimal_amount(quote.get("known_amount"))
                if subtotal is not None:
                    item.update(source="google.video_output", amount=subtotal)
                    result["items"].append(dict(source="google.other_tokens", unit="USD", amount=None))
                    result.update(status="partial", reason="token_usage_unknown")
                return result
            quote = quote.get("amount")
        item["amount"] = decimal_amount(quote)
    except ChannelError as exc:
        if exc.code in {"project_access_denied", "authorization_required", "forbidden"}:
            return {"error": {"code": exc.code}}
    except PermissionError:
        return {"error": {"code": "project_access_denied"}}
    except (httpx.HTTPError, OSError):
        pass
    except ValueError:
        return invalid("parameters")
    if item["amount"] is not None:
        result.update(status="estimated", reason=None)
    return result
