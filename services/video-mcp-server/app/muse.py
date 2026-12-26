"""Personal Muse is catalog-only. Never infer a different execution channel."""
import re


def apimart_only(model):
    return isinstance(model, str) and model.strip().lower() == "muse-video-2-ext"


def selected(channel, model):
    if isinstance(channel, str) and channel.strip().lower() == "muse":
        return True
    if not isinstance(model, str):
        return False
    name = model.strip().lower()
    if channel == "apimart" and apimart_only(name):
        return False
    return bool(re.fullmatch(r"muse(?:[-_ .:]+(?:image|video)(?:[-_ .:]+[a-z0-9]+)*)?", name))


def unavailable():
    return {"error": {"code": "channel_unavailable", "channel": "muse",
                      "reason_code": "website_only", "retryable": False}}


def quote(result):
    """No pricing authority yet. Never imply free or query another adapter."""
    result["basis"]["route"] = "muse"
    result.update(status="unknown", reason="estimate_unavailable", points=None,
                  items=[{"source": "muse", "amount": None, "unit": None}])
    return result


def submit_intent(orders, *, task, key, account, model, operation, parameters):
    """Private host adapter only. No public MCP tool admits live Muse jobs."""
    if orders.media != "video" or operation not in ("generate",):
        raise ValueError("wrong_domain")
    if not isinstance(parameters, dict) or parameters.get("route") != "muse":
        raise ValueError("wrong_channel")
    if (not isinstance(model, str) or model != parameters.get("model")
            or not re.fullmatch(r"muse-video(?:-[a-z0-9]+)*", model) or apimart_only(model)):
        raise ValueError("wrong_model")
    if parameters.keys() & {"budget", "points", "budget_limit", "approval", "approved", "approval_id"}:
        raise ValueError("unsupported_parameter")
    return orders.submit(task=task, key=key, account=account, model=model,
                         operation=operation, parameters=parameters)
