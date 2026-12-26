"""Motion transfer and character swap bind fixed visual inputs and two output slots."""
import re

from . import operator_forward as op, tela_inputs
from .artifacts import require_project_id
from .imports import SHA256
from .lipsync_fixed import check_ratings
from .tasks import TaskRecord

ID = re.compile(r"hmt-[0-9]{14}-[0-9]{4,}")
SWAP_ID = re.compile(r"hcs-[0-9]{14}-[0-9]{4,}")
FIELDS = {"source_artifact_id": "source", "character_image_artifact_id": "reference",
          "outfit_image_artifact_id": "reference_2", "environment_image_artifact_id": "reference_3"}
OPTIONS = {"environment_mode", "prompt", "audio_mode", "quality_preset", "seed"}


def roles(args):
    fixed = {key: args[key] for key in FIELDS if args.get(key) is not None}
    if (not {"source_artifact_id", "character_image_artifact_id"} <= fixed.keys()
            or ("environment_image_artifact_id" in fixed) != (args.get("environment_mode") == "reference_image")):
        raise ValueError("invalid_motion_inputs")
    return fixed


def bind(store, ratings, actor, project, fixed, *, params=None):
    versions = []
    refs = {FIELDS[k]: v for k, v in fixed.items()}
    admitted = {FIELDS[k]: params[k] for k in fixed} if params is not None else None
    local = tela_inputs.resolve(store, actor, project, refs, admitted=admitted, restore=params is None,
                                resolved_versions=versions)
    check_ratings(ratings, versions)
    digests = {"vfa1_" + v["version_id"]: v["sha256"] for v in versions}
    if params is not None and params.get("input_sha256") != {k: digests[v] for k, v in fixed.items()}:
        raise ValueError("motion_input_mismatch")
    return {k: local[FIELDS[k]] for k in fixed}


def invoke(executor, authorize, ratings, args, preflight):
    project = require_project_id(args.get("project_id"))
    allowed = {"project_id", *FIELDS, *OPTIONS}
    allowed.update(("route", "mode", "operation") if preflight else ("idempotency_key",))
    if (set(args) - allowed or any(args.get(k) not in (None, "motion_transfer") for k in ("route", "mode", "operation"))
            or not preflight and (not isinstance(args.get("idempotency_key"), str) or not args["idempotency_key"].strip())):
        raise ValueError("invalid_motion_inputs")
    actor = authorize(executor.client, project)
    fixed = roles(args)
    payload = bind(executor.artifacts, ratings, actor, project, fixed)
    payload.update({k: args[k] for k in OPTIONS if args.get(k) is not None})
    if authorize(executor.client, project) != actor:
        raise PermissionError("project_access_denied")
    if not preflight:
        return op.forward("video.motion_transfer", dict(payload, fixed_motion_inputs=fixed),
                          project_id=project, idempotency_key=args["idempotency_key"])
    report = op.motion_preflight(dict(payload, fixed_motion_inputs=fixed), project_id=project)
    if "error" in report:
        raise ValueError("motion_unavailable")
    data = {k: report[k] for k in ("canonical_tool", "status", "gpu_verified", "can_submit", "capability_status",
            "candidate_recipe", "resolved_recipe", "blocked_reason", "reason") if k in report}
    for key in ("source_media", "resolved_output"):
        if isinstance(report.get(key), dict):
            data[key] = {k: v for k, v in report[key].items() if k in
                         ("width", "height", "fps", "frames", "duration_seconds", "has_audio", "audio_mode")
                         and isinstance(v, (int, float, str, bool))}
    return dict(data, **fixed)


def invoke_swap(executor, authorize, ratings, args, preflight):
    from .character_swap import prepare_request
    project = require_project_id(args.get("project_id"))
    options = {"prompt", "seed", "character_lora_version", "lora_strength", "turbo_variant",
               "resolution_preset", "seed_mode"}
    allowed = {"source_artifact_id", "character_image_artifact_id", "project_id", *options}
    allowed.update(("route", "operation", "mode") if preflight else ("idempotency_key",))
    if (set(args) - allowed or any(args.get(k) not in (None, "character_swap") for k in ("route", "mode", "operation"))
            or not preflight and (not isinstance(args.get("idempotency_key"), str) or not args["idempotency_key"].strip())):
        raise ValueError("invalid_swap_inputs")
    actor = authorize(executor.client, project)
    fixed = roles(args)
    store = executor.artifacts.swap_cache()
    local = bind(store, ratings, actor, project, fixed)
    checked = prepare_request(store, project, local["source_artifact_id"],
                              dict({k: args[k] for k in options if k in args},
                                   character_image_artifact_id=local["character_image_artifact_id"]))
    if checked["seed"] > 0x7fffffff or not op.operator_url(op.CHARSWAP):
        raise ValueError("swap_unavailable")
    if authorize(executor.client, project) != actor:
        raise PermissionError("project_access_denied")
    payload = {k: checked[k] for k in options}
    if preflight:
        return dict(payload, project_id=project, **fixed, status="validated", gpu_verified=False,
                    service="character_swap", model=checked["model"], readiness="operator_managed")
    return op.forward("video.character_swap", dict(payload, **local, fixed_swap_inputs=fixed),
                      project_id=project, idempotency_key=args["idempotency_key"])


def project_record(t, user, *, swap=False):
    app, tool, stage = ((op.CHARSWAP, "h3charswap.swap", "character_swap") if swap else
                        (op.MOTION_TRANSFER, "h3motion.transfer", "motion_transfer"))
    params, stages, fixed = t.get("params"), t.get("stageOutputs"), t.get("fixedInputs")
    if (t.get("appId") != app or t.get("tool") != tool or t.get("source") != "mcp"
            or t.get("userId") != user or t.get("hidden") or t.get("archiveOnResult") is not True
            or t.get("status") != "succeeded" or t.get("stage") != "completed"
            or not all(isinstance(x, dict) for x in (params, stages, fixed))
            or params.get("station_inputs") is not True
            or (not swap and params.get("resolved_recipe") != "hmt-14s-v2")
            or (swap and (set(fixed) != {"source_artifact_id", "character_image_artifact_id"}
                          or not isinstance(params.get("input_sha256"), dict)
                          or stages.get("input_sha256") != params["input_sha256"]))
            or set(fixed) != set(roles(params))
            or t.get("inputArtifactId") != params["source_artifact_id"]):
        return None
    main, preview = stages.get(stage), stages.get("comparison_artifact_id")
    if (main != t.get("outputArtifactId") or main == preview
            or bool(t.get("fixedMediaId")) != bool(t.get("fixedComparisonId"))):
        return None
    for role, native in (("output", main), ("comparison", preview)):
        digest, size = stages.get(role + "_sha256"), stages.get(role + "_size")
        if (not isinstance(native, str) or not re.fullmatch(r"art_[0-9a-f]{32}", native)
                or native in roles(params).values() or not isinstance(digest, str) or not SHA256.fullmatch(digest)
                or type(size) is not int or not 0 < size <= 1 << 30):
            return None
    return TaskRecord(video_task_id=t["taskId"], runtime_task_id=t["taskId"], project_id=t["projectId"],
        service=stage, runtime_route=stage, runtime_stage="completed", status="succeeded",
        request=params, authority={"organization_id": t["organizationId"], "user_id": user},
        idempotency_key="", input_digest="", created_at=t["createdAt"], updated_at=t["updatedAt"],
        artifact_id=main, media=dict(sha256=stages["output_sha256"], size=stages["output_size"]),
        provider_state=dict(archive_on_result=True, archive_stage=stage, motion_inputs=fixed,
                            archive_pending=t.get("archivePending") is True, fixed_media_id=t.get("fixedMediaId"),
                            comparison_fixed=t.get("fixedComparisonId"), comparison_id=preview,
                            comparison_media=dict(sha256=stages["comparison_sha256"], size=stages["comparison_size"])))
