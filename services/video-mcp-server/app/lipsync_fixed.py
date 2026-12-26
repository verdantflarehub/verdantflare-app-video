"""Fixed inputs for Video lip synchronization, including source rating checks."""
from . import operator_forward, tela_inputs
from .artifacts import require_project_id
from .lipsync import prepare_request


def check_ratings(ratings, versions):
    for version in versions:
        run = version["source"].get("run_id")
        if (ratings.is_nsfw(version["version_id"]) or
                isinstance(run, str) and run and ratings.is_nsfw(None, task_id=run)):
            raise PermissionError("restricted_source")


def invoke(executor, authorize, ratings, args, preflight):
    project = require_project_id(args.get("project_id"))
    source_key = "source_artifact_id" if preflight else "source_video_artifact_id"
    params = {"inference_steps", "guidance_scale", "seed", "audio_mix_mode"}
    allowed = {"project_id", source_key, "audio_artifact_id"} | params
    allowed.update(("route", "mode", "model", "operation", "prompt") if preflight else ("idempotency_key", "title"))
    if (set(args) - allowed or args.get("route") not in (None, "lipsync")
            or args.get("mode") not in (None, "lipsync") or args.get("operation") not in (None, "lipsync")
            or args.get("model") not in (None, "latentsync-1.6") or args.get("prompt")):
        raise ValueError("invalid_lipsync")
    if not preflight and (not operator_forward.operator_url(operator_forward.LIPSYNC)
                          or not isinstance(args.get("idempotency_key"), str) or not args["idempotency_key"].strip()):
        raise ValueError("invalid_lipsync")
    actor = authorize(executor.client, project)
    versions = []
    fixed = dict(source=args.get(source_key), audio=args.get("audio_artifact_id"))
    local = tela_inputs.resolve(executor.artifacts, actor, project, fixed, resolved_versions=versions)
    check_ratings(ratings, versions)
    options = {k: args[k] for k in params if k in args}
    checked = prepare_request(executor.artifacts, project, local["source"],
                              dict(options, audio_artifact_id=local["audio"]))
    if authorize(executor.client, project) != actor:
        raise PermissionError("project access denied")
    options = {k: checked[k] for k in params}
    if options["seed"] > 0x7fffffff:
        raise ValueError("invalid_seed")
    if preflight:
        return dict(options, project_id=project, source_artifact_id=fixed["source"],
                    source_video_artifact_id=fixed["source"], audio_artifact_id=fixed["audio"],
                    status="validated", gpu_verified=False, model_id="latentsync-1.6", service="lipsync",
                    business_type="video_lipsync", backend="latentsync_1_6",
                    readiness="operator_managed" if operator_forward.operator_url(operator_forward.LIPSYNC)
                    else "wake_on_task")
    payload = dict(options, source_video_artifact_id=local["source"], audio_artifact_id=local["audio"],
                   fixed_source_id=fixed["source"], fixed_audio_id=fixed["audio"])
    return operator_forward.forward("video.lipsync", payload, project_id=project, idempotency_key=args["idempotency_key"])
