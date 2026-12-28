"""Super-resolution binds an authorized fixed input. Only the runtime sees the cache ID."""
import sqlite3
import subprocess

from .artifacts import ArtifactError, require_project_id
from .delivery import authorize
from .film_archive import _shot_result, h3_receipt
from .lipsync_fixed import check_ratings
from .processing_fixed import inspect_source
from .tela_inputs import resolve


def _prepare(executor, fixed, options):
    options = dict(options)
    refs = options.pop("reference_artifact_ids", None)
    first = options.pop("first_frame_artifact_id", None)
    if options.get("seed") is None:
        options.pop("seed", None)
    if options.get("backend") != "video-refvsr":
        if refs is not None or first is not None or options.get("prompt"):
            raise ValueError("unsupported_sr_reference")
        options.pop("prompt", None)
    refs = [] if refs is None else refs
    if type(refs) is not list or len(refs) > 4 or any(not isinstance(x, str) for x in refs):
        raise ValueError("invalid_sr_references")
    inputs = {"source": fixed}
    for i, ref in enumerate(refs, 1):
        inputs["reference" if i == 1 else f"reference_{i}"] = ref
    if first is not None:
        inputs["first"] = first
    return inputs, executor.processing["sr"].validate_parameters(options)


def budget_basis(executor, args):
    """Normalize the selected SR backend without binding or reading media."""
    from .imports import UUID7
    options = {k: v for k, v in args.items() if k not in {"project_id", "idempotency_key", "source_artifact_id"}}
    try:
        inputs, target = _prepare(executor, args["source_artifact_id"], options)
    except ValueError:
        raise ValueError("parameters") from None
    for role, fixed in inputs.items():
        if not fixed.startswith("vfa1_") or not UUID7.fullmatch(fixed[5:]):
            field = {"source": "source_artifact_id", "first": "first_frame_artifact_id"}.get(role)
            raise ValueError(field or "reference_artifact_ids")
    basis = {key: target[key] for key in ("backend", "target_width", "target_height", "quality_mode")}
    basis.update(reference_count=len(args.get("reference_artifact_ids") or []), first_frame="first" in inputs)
    return basis


def _bind(executor, project, inputs, target):
    project = require_project_id(project)
    actor = authorize(executor.client, project)
    from .server import _active_ratings
    versions = []
    native = resolve(executor.artifacts, actor, project, inputs, resolved_versions=versions)
    check_ratings(_active_ratings(), versions)
    store = executor.artifacts
    source = inspect_source(store.content_path(store.get(native["source"], project)), "sr", target)
    if authorize(executor.client, project) != actor:
        raise PermissionError("project_access_denied")
    return native, actor, source


def preflight(executor, args):
    if set(args) - {"project_id", "route", "operation", "mode", "source_artifact_id", "target_width",
                    "target_height", "quality_mode", "backend", "seed", "reference_artifact_ids", "first_frame_artifact_id", "prompt"} or any(
            args[k] != "sr" for k in ("route", "operation", "mode") if k in args):
        raise ValueError("invalid_sr_request")
    options = {k: v for k, v in args.items() if k not in {"project_id", "source_artifact_id", "mode", "operation", "route"}}
    project, fixed = args["project_id"], args["source_artifact_id"]
    if not isinstance(project, str) or not isinstance(fixed, str):
        raise ValueError("invalid_sr_request")
    inputs, target = _prepare(executor, fixed, options)
    _, _, source = _bind(executor, project, inputs, target)
    return dict(route="sr", project_id=project, source_artifact_id=fixed, source_media=source,
                parameters=target, gpu_verified=False)


def generate(executor, project, key, fixed, **options):
    inputs, target = _prepare(executor, fixed, options)
    native, actor, _ = _bind(executor, project, inputs, target)
    return executor.processing["sr"].generate(project_id=project, idempotency_key=key,
        source_artifact_id=native["source"], _sr_binding=(inputs, actor, native), **target)


def recheck_source(executor, record):
    """Check the saved submitter before dispatch, including a queued retry."""
    from .server import _active_ratings
    state = record.provider_state or {}
    actor = authorize(executor.client, record.project_id, authority=record.authority)
    if not record.authority or actor != record.authority or state.get("archive_on_result") is not True:
        raise PermissionError("project_access_denied")
    versions = []
    images = record.request.get("guides", {})
    admitted = {role: item["artifact_id"] for role, item in images.items()}
    admitted["source"] = record.request["source_artifact_id"]
    resolve(executor.artifacts, actor, record.project_id, state["fixed_inputs"],
            admitted=admitted, resolved_versions=versions)
    check_ratings(_active_ratings(), versions)
    digests = {role: item["sha256"] for role, item in images.items()}
    digests["source"] = state["source_sha256"]
    by_id = dict(zip(dict.fromkeys(state["fixed_inputs"].values()), versions, strict=True))
    if (state["source_sha256"] != record.request.get("source_sha256") or any(
            by_id[fixed]["sha256"] != digests[role] for role, fixed in state["fixed_inputs"].items())):
        raise ValueError("film_source_mismatch")


def checked_task(executor, task, restricted):
    record = executor.tasks.get(task)
    if record.service != "sr" or restricted(record):
        raise ValueError("task_not_found")
    actor = authorize(executor.client, record.project_id, require_write=False)
    owner = record.authority or {}
    if any(actor[k] != owner.get(k) for k in ("user_id", "organization_id")):
        raise PermissionError("project_access_denied")
    return record


def result(executor, task, restricted, *, preview=False):
    try:
        with executor.tasks.task_lock(task, purpose="archive"):
            record = checked_task(executor, task, restricted)
            state = record.provider_state or {}
            if (state.get("archive_on_result") is not True or state.get("archive_stage") != "sr" or not state.get("fixed_inputs")
                    or state.get("fixed_media_id") or state.get("source_sha256") != record.request.get("source_sha256")):
                raise ValueError("result_not_ready")
            record = executor.processing["sr"].result(task)
            media = record.media or {}
            if (restricted(record) or media.get("input_sha256") != state["source_sha256"]
                    or not record.artifact_id or not media.get("preview_artifact_id")
                    or record.artifact_id == media["preview_artifact_id"]):
                raise ValueError("film_media_mismatch")
            native = media["preview_artifact_id"] if preview else record.artifact_id
            digest = media["preview_sha256" if preview else "output_sha256"]
            # Once committed, the verified receipt survives eviction of the local file.
            key = task + ("#comparison" if preview else "")
            row = h3_receipt(executor.artifacts, record.authority["organization_id"], record.project_id, key)
            size = row["size"] if row else executor.artifacts.get(native, record.project_id).size
            selected = record.model_copy(update=dict(artifact_id=native, media=dict(sha256=digest, size=size)))
            out = _shot_result(executor, task, selected, restricted, stage="sr_preview" if preview else "sr")
            checked_task(executor, task, restricted)
            return out
    except PermissionError:
        raise
    except (sqlite3.Error, subprocess.SubprocessError, ArtifactError, KeyError, OSError) as exc:
        raise ValueError("result_not_ready") from exc
