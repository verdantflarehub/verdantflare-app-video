"""Route selection before runtime defaults or idempotent order lookup."""


def explicit_route_for_model(route, model):
    # Local published workflows own their fixed media and pricing, even on H3 hosts.
    if route in (None, "local") and isinstance(model, str) and model.strip().startswith("comfyui:"):
        return "comfyui"
    return route


MODERN_H3_SERVICES = {"h3-fasth3", "h3-singularity"}
H3_ROUTES = MODERN_H3_SERVICES | {"h3", "local", "h3-sol", "h3-vdn"}
H3_LIMITS = {"images": 9, "videos": 3, "audios": 3}


def direct_h3_error(service, model, prompt, duration_seconds, aspect_ratio, references, audio_guidance):
    """Check the direct worker contract without resolving any reference media."""
    if service in {"h3-sol", "h3-vdn"} and not 5 <= duration_seconds <= 15:
        return ("duration_seconds", "Selected channel duration must be an integer from 5 to 15 seconds")
    if model != "minimax-h3-ref2va":
        return ("model", "model must be minimax-h3-ref2va")
    if type(duration_seconds) is not int or not 4 <= duration_seconds <= 15 or not prompt.strip():
        return ("duration_seconds", "duration_seconds must be an integer from 4 to 15 and prompt must not be empty")
    from .singularity import ASPECT_RATIOS
    if service in MODERN_H3_SERVICES and aspect_ratio not in ASPECT_RATIOS:
        return ("aspect_ratio", "Unsupported Singularity aspect_ratio")
    if service not in MODERN_H3_SERVICES and aspect_ratio != "9:16":
        return ("aspect_ratio", "Selected local H3 channel supports only 9:16; query video.capabilities before submission")
    limits = H3_LIMITS
    if not isinstance(references, dict) or set(references) - limits.keys() or any(not isinstance(v, list) for v in references.values()):
        return ("references", "references must contain only images, videos and audios arrays")
    if service in MODERN_H3_SERVICES and not any(references.values()):
        return ("references", "at least one reference is required")
    if service not in MODERN_H3_SERVICES and not references.get("images") and not references.get("videos"):
        return ("references", "at least one image or video reference is required")
    if service in {"h3-vdn", *MODERN_H3_SERVICES} and sum(len(references.get(k, [])) for k in limits) > 12:
        return ("references", "Selected route supports at most 12 references")
    if audio_guidance == "timeline" and (len(references.get("audios", [])) != 1 or references.get("videos")):
        return ("audio_guidance", "timeline_requires_one_audio_and_no_video")
    if audio_guidance == "timeline" and duration_seconds > 14:
        return ("duration_seconds", "timeline_audio_requested_seconds_must_be_4_to_14")
    return None
