"""Personal Muse is catalog-only. Never infer a different execution channel."""
import re

from .execution_fields import LIMITS


_ORDER_CONTROLS = frozenset(LIMITS)


def apimart_only(model):
    return isinstance(model, str) and model.strip().lower() == "muse-video-2-ext"


def owns_task(record):
    # Early records may have inherited the default H3 service.
    return getattr(record, "service", None) == "muse" or (getattr(record, "request", None) or {}).get("route") == "muse"


def matches_owner(record, actor):
    authority = getattr(record, "authority", None)
    return (isinstance(actor, dict) and isinstance(authority, dict)
            and all(isinstance(actor.get(k), str) and actor[k].strip() and actor[k] == authority.get(k)
                    for k in ("user_id", "organization_id")))


def check_generation_key(store, project_id, key):
    """A stored personal order cannot be replayed through a different provider."""
    from .tasks import TaskConflict
    existing = store.find_idempotency(project_id, key, unique=True)
    if existing is not None and owns_task(existing):
        raise TaskConflict("idempotency_conflict")
    return existing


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


def _measured_specs(media, info):
    """Only expose fields measured by the local decoder on the pinned original."""
    keys = ("aspect_ratio", "rotation", "codec", "audio_tracks")
    if not any(k in source for source in (media, info) for k in keys):
        return {}  # No measurement on legacy records. Do not infer silence.

    def codec(value):
        return isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", value)

    def valid(source):
        ratio = source.get("aspect_ratio")
        tracks = source.get("audio_tracks")
        return (isinstance(ratio, str) and re.fullmatch(r"[1-9][0-9]*:[1-9][0-9]*", ratio)
                and type(source.get("rotation")) is int and source["rotation"] in (0, 90, 180, 270)
                and codec(source.get("codec")) and isinstance(tracks, list)
                and all(isinstance(track, dict) and codec(track.get("codec"))
                        and all(type(track.get(k)) is int and track[k] > 0 for k in ("channels", "frames"))
                        for track in tracks))

    if not valid(media) or not valid(info) or any(media[k] != info[k] for k in keys):
        raise ValueError("result_not_ready")
    return dict(aspect_ratio=media["aspect_ratio"], rotation=media["rotation"], codec=media["codec"],
                audio_tracks=[{k: track[k] for k in ("codec", "channels", "frames")}
                              for track in media["audio_tracks"]])


def registered_result(record):
    """Only the fixed primary film. Reuse the same Station checks as Tela."""
    from .film_archive import _resolve_version
    from .imports import SHA256

    state, media = record.provider_state or {}, record.media or {}
    ref, outputs = state.get("content_ref"), state.get("muse_outputs")
    if (record.service != "muse" or record.request.get("route") != "muse"
            or record.status != "succeeded" or record.runtime_stage != "muse_registered"
            or record.delivery or record.request.get("postprocess")
            or not isinstance(ref, dict) or set(ref) != {"store_id", "artifact_id", "version_id"}
            or not isinstance(ref["version_id"], str) or record.artifact_id != "vfa1_" + ref["version_id"]
            or not isinstance(outputs, list) or not outputs or not isinstance(outputs[0], dict)
            or not isinstance(outputs[0].get("info"), dict)
            or outputs[0].get("content_ref") != ref or outputs[0].get("sha256") != media.get("sha256")
            or not isinstance(media.get("sha256"), str) or not SHA256.fullmatch(media["sha256"])
            or media.get("mime") != "video/mp4" or media.get("output_count") != len(outputs)
            or media.get("integrity", "passed") != "passed" or media.get("validation", "passed") != "passed"):
        raise ValueError("result_not_ready")
    keys = ("size", "width", "height", "duration_ms", "frames")
    info = outputs[0]["info"]
    if any(type(media.get(k)) is not int or media[k] <= 0
           or type(info.get(k)) is not int or info[k] != media[k] for k in (*keys, "output_count")):
        raise ValueError("result_not_ready")
    specs = _measured_specs(media, info)
    _resolve_version(record.authority, record.authority, record.project_id, record.video_task_id,
                     ref, media["sha256"], media["size"])
    return dict(task_id=record.video_task_id, video_task_id=record.video_task_id, project_id=record.project_id,
                status="succeeded", service="muse", artifact_id=record.artifact_id,
                media={key: media[key] for key in (*keys, "mime", "sha256")} | specs)


def submit_intent(orders, *, task, key, account, model, operation, parameters):
    """Private host adapter only. No public MCP tool admits live Muse jobs."""
    if orders.media != "video" or operation not in ("generate",):
        raise ValueError("wrong_domain")
    if not isinstance(parameters, dict) or parameters.get("route") != "muse":
        raise ValueError("wrong_channel")
    if (not isinstance(model, str) or model != parameters.get("model")
            or not re.fullmatch(r"muse-video(?:-[a-z0-9]+)*", model) or apimart_only(model)):
        raise ValueError("wrong_model")
    if not _ORDER_CONTROLS.isdisjoint(parameters):
        raise ValueError("unsupported_parameter")
    return orders.submit(task=task, key=key, account=account, model=model,
                         operation=operation, parameters=parameters)
