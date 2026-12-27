"""Project fixed references across adapters without exposing their local transport."""
import re

from .reference_inputs import KINDS

ROUTES = {"jimeng", "google-flow", "higgsfield", "google", "grok", "fal"}


def limits(executor, args):
    route, model = args["route"], args.get("model")
    if model is not None and not isinstance(model, str):
        raise ValueError("invalid_reference")
    if route == "jimeng":
        from .providers.jimeng import limits as jimeng_limits
        return jimeng_limits(model or "seedance_2_6")
    if route == "google-flow":
        from .providers.google_flow import MODEL_SPECS
        spec = MODEL_SPECS.get(model, {})
        return dict(images=spec.get("max_reference_images", 0), videos=spec.get("max_reference_videos", 0), audios=0)
    if route == "higgsfield":
        cap = next((c for c in executor.higgsfield.capabilities() if c["model"] == (model or "seedance_2_5")), {})
        return cap.get("reference_limits") or dict(images=0, videos=0, audios=0)
    if route in ("google", "grok"):
        return dict(images=1, videos=0, audios=0)
    if route == "fal":
        return dict(images=9, videos=3, audios=3, total=12)
    raise ValueError("invalid_reference")


def select(executor, args):
    refs = args.get("references")
    route = args.get("route") or executor.runtime_route
    if not isinstance(route, str) or route not in ROUTES or refs is None or refs == {}:
        return None
    if not args.get("route") and str(args.get("model")).strip().startswith("comfyui:"):
        return None
    if isinstance(refs, dict) and all(k in KINDS and v == [] for k, v in refs.items()):
        return None
    bound = dict(args, route=route)
    if route == "jimeng" and not args.get("mode") and isinstance(refs, dict):
        images = refs.get("images")
        if isinstance(images, list) and len(images) == 2 and not refs.get("videos") and not refs.get("audios"):
            # Frame roles were handled before this boundary. Two references are not a frame pair.
            bound["mode"] = "reference_to_video"
    return bound


def _scalars(record, keys):
    return {k: record[k] for k in keys if isinstance(record.get(k), (str, int, float, bool))
            and (k != "input_digest" or isinstance(record[k], str) and re.fullmatch("(?:sha256:)?[0-9a-f]{64}", record[k]))}


def channel_admission(payload):
    """Preserve provider admission and quota facts without forwarding a price or replacing local inputs."""
    def fields(record, keys):
        return {k: record[k] for k in keys if k in record and
                (record[k] is None or isinstance(record[k], (str, int, float, bool)))}

    result = fields(payload, ("schema_version", "channel_id", "model_id", "status", "can_submit",
                              "blocked_reason", "reason_code", "message"))
    for key, names in (("parameters", ("mode", "duration", "resolution", "aspect_ratio")),
                       ("model_status", ("state", "retired_on", "source_url", "checked_on"))):
        if isinstance(payload.get(key), dict):
            result[key] = fields(payload[key], names)
    quota = payload.get("video_quota")
    if isinstance(quota, dict):
        public = fields(quota, ("status", "scope", "usage_source", "source", "timezone", "observed_at",
                                "checked_at", "valid_until", "count_policy", "period", "reason_code",
                                "reset_at", "provider_remaining"))
        for key in ("daily", "monthly", "concurrent"):
            if key in quota and quota[key] is None:
                public[key] = None
            elif isinstance(quota.get(key), dict):
                public[key] = fields(quota[key], ("limit", "used", "reserved", "remaining", "starts_at", "resets_at"))
        result["video_quota"] = public
    return result


def project_reply(payload, expected, route, preflight):
    data = _scalars(payload, ("status", "project_id", "task_id", "video_task_id", "order_id", "request_id",
                              "route", "model", "model_id", "channel_id", "created_at", "can_submit", "paid",
                              "generation_verified", "blocked_reason", "reason_code", "input_digest", "observed_at"))
    if not preflight:
        data.update(_scalars(payload, ("quoted_credits", "credits", "quote_source", "price", "unit", "currency")))
    if preflight and isinstance(payload.get("resolved_output"), dict):
        data["resolved_output"] = _scalars(payload["resolved_output"], (
            "model", "route", "operation", "mode", "duration_seconds", "resolution", "aspect_ratio", "upscale"))
    mapping = payload.get("reference_mapping")
    if mapping is None and not preflight:
        return data
    public = {k: [] for k in KINDS}
    local = {k: [] for k in KINDS}
    for asset, item in expected:
        role = item["role"]
        public[role].append(dict(artifact_id=item["artifact_id"], purpose=item["purpose"]))
        local[role].append(dict(artifact_id=asset, purpose=item["purpose"]))
    if route == "jimeng":
        if not isinstance(mapping, list) or len(mapping) != len(expected):
            raise ValueError("reference_mapping_mismatch")
        for row, (asset, item) in zip(mapping, expected):
            if not isinstance(row, dict) or any(row.get(k) != v for k, v in dict(item, artifact_id=asset).items()):
                raise ValueError("reference_mapping_mismatch")
    elif (not isinstance(mapping, dict) or set(mapping) - KINDS.keys()
          or any(mapping.get(k, []) != local[k] for k in KINDS)):
        raise ValueError("reference_mapping_mismatch")
    return dict(data, reference_mapping=public)
