"""Route selection before runtime defaults or idempotent order lookup."""


def explicit_route_for_model(route, model):
    # Local published workflows own their fixed media and pricing, even on H3 hosts.
    if route in (None, "local") and isinstance(model, str) and model.strip().startswith("comfyui:"):
        return "comfyui"
    return route
