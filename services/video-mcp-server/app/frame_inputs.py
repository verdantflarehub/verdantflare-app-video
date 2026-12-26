"""Video MCP frame input boundary. Provider adapters receive private local IDs."""
import hashlib
import json

from .imports import UUID7
from .image_source import import_station

MODE = "first_last_frame_to_video"
ROLES = ("first_frame", "last_frame")
TOOLS = {"video.preflight", "video.generate", "video.create"}


def h3_start(args):
    return (args.get("route") == "h3-singularity" and args.get("mode") == "reference_to_video"
            and args.get("image_guidance") == "first_frame")


def frame_pair(args):
    refs = args.get("references") or {}
    images = refs.get("images") if isinstance(refs, dict) else None
    frames = images if isinstance(images, list) else []
    purposes = [item.get("purpose") for item in frames if isinstance(item, dict)]
    # Seedance FL2VA accepts a start frame alone. Keep the declared mode.
    single = (purposes == ["first_frame"] and len(frames) == 1 and
              (args.get("mode") == MODE or (
                  (args.get("mode") in (None, "image_to_video") or h3_start(args)) and
                  str(frames[0].get("artifact_id", "")).startswith("vfa1_") and
                  not refs.get("videos") and not refs.get("audios"))))
    implicit_pair = args.get("route") == "jimeng" and not args.get("mode") and len(frames) == 2 and not (
        refs.get("videos") or refs.get("audios"))
    if (not single and not implicit_pair and args.get("mode") != MODE and "last_frame" not in purposes
            and not (len(frames) > 1 and "first_frame" in purposes)):
        return None
    if (len(frames) != (1 if single else 2) or set(refs) - {"images", "videos", "audios"}
            or any(k != "images" and v != [] for k, v in refs.items())
            or not single and args.get("mode") not in (None, MODE) or args.get("operation") is not None
            or any(v is not None for k, v in args.items()
                   if k.endswith("_artifact_id") or k in ("image_guides", "workflow_params"))):
        raise ValueError("invalid_frame_pair")
    by_role = {}
    for frame in frames:
        if not isinstance(frame, dict) or set(frame) != {"artifact_id", "purpose"}:
            raise ValueError("invalid_frame_pair")
        role, fixed = frame["purpose"], frame["artifact_id"]
        if (role not in ROLES or role in by_role or not isinstance(fixed, str)
                or not fixed.startswith("vfa1_") or not UUID7.fullmatch(fixed[5:])):
            raise ValueError("invalid_frame_pair")
        by_role[role] = fixed
    return [{"purpose": role, "artifact_id": by_role[role]} for role in ROLES if role in by_role]


def bind_pair(executor, authorize, args, frames):
    from .providers.higgsfield import KLING_PREVIEW
    from .providers.jimeng import MODES

    project, route, model = args.get("project_id"), args.get("route") or executor.runtime_route, args.get("model")
    supported = (route == "higgsfield" and model in ("minimax_h3", KLING_PREVIEW)
                 or route == "jimeng" and isinstance(model, str) and MODE in MODES.get(model, ()))
    mode = MODE
    if len(frames) == 1:
        mode = args.get("mode") or "image_to_video"
        if mode == MODE:
            supported = route == "jimeng" and model in ("seedance_2_6", "seedance_2_6_flash")
        else:
            # The provider validates its own single-image model capabilities.
            supported = mode == "image_to_video" or h3_start(args)
    if not supported:
        raise ValueError("dual_frame_not_supported")
    local = []
    for frame in frames:
        role, fixed = frame["purpose"], frame["artifact_id"]
        key = hashlib.sha256(json.dumps([project, fixed, role]).encode()).hexdigest()
        receipt = import_station(executor, authorize, project_id=project, artifact_id=fixed,
                                 image_task_id=None, source_content_ref=None, filename=None, size=None,
                                 sha256=None, purpose=role, idempotency_key="video-frame-" + key)
        if receipt["status"] != "committed" or receipt.get("artifact_id") != fixed:
            raise ValueError("image_source_mismatch")
        local.append(dict(purpose=role, artifact_id=receipt["artifact"]["artifact_id"]))
    return dict(args, mode=mode, route=route, references={"images": local})
