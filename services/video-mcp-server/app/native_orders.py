"""Custody of native provider bytes and transfer to the fixed Artifact version."""
import hashlib
import os

import httpx

from .artifact_output import publish, recover_upload
from .generation_orders import event, replayed
from .tasks import TaskConflict
from .providers.membership import MembershipAccess


NATIVE_CHANNELS = {"google", "grok", "fal", "apimart"}


def staged_path(tasks, record):
    if record.service not in NATIVE_CHANNELS:
        raise ValueError("invalid_original_provider")
    path = tasks.root / (record.video_task_id + "." + record.service + ".mp4")
    if path.is_symlink():
        raise ValueError("invalid_original_path")
    return path


def finish_download(tasks, record, pending, digest):
    """Persist the transfer fingerprint before releasing the temporary name."""
    path = staged_path(tasks, record)
    if path.exists() or pending.is_symlink() or not pending.stat().st_size:
        raise ValueError("original_conflict")
    state = dict(record.provider_state or {})
    if state.get("result_sha256", digest) != digest:
        raise ValueError("original_conflict")
    state.update(result_sha256=digest, original_size=pending.stat().st_size)
    current = tasks.update(record, provider_state=state)
    os.replace(pending, path)
    return current


def has_download(tasks, record):
    path = staged_path(tasks, record)
    state = record.provider_state or {}
    pending = path.with_suffix(".part")
    if pending.is_symlink():
        raise ValueError("invalid_original_path")
    if not path.exists() and state.get("result_sha256") and pending.is_file() and not pending.is_symlink():
        with pending.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == state["result_sha256"]:
                os.replace(pending, path)
    if path.exists() and not state.get("result_sha256"):
        raise ValueError("unverified_local_original")
    return path.exists()


def transfer(tasks, record, measured, *, mismatch=False):
    """Leave the verified transfer copy in place, including during a Station outage."""
    path = staged_path(tasks, record)
    state = dict(record.provider_state or {})
    media = {**measured, "mime": "video/mp4", "sha256": state["result_sha256"],
             "size": path.stat().st_size, "integrity": "passed",
             "validation": "mismatch" if mismatch else "passed"}
    state.update(produced_media=media, next_poll_at=0)
    current = tasks.update(record, provider_state=state, media=media, runtime_stage="collecting")
    if os.environ.get("VIDEO_ARTIFACT_SERVICE_URL") or os.environ.get("VIDEO_ARTIFACT_SERVICE_TOKEN"):
        if not current.authority:
            raise ValueError("missing_original_authority")
        return publish(tasks, current, path, media)
    # Standalone installations have no central version. Preserve their local artifact
    # result contract but never advertise a staged file as a committed ContentRef.
    receipt = event("validation", rule=record.service+"-v1", validation=media["validation"],
                    integrity=media["integrity"], sha256=media["sha256"])
    return tasks.update(current, order_events=[*current.order_events, receipt],
                        status="failed" if mismatch else "succeeded", error=(
                            {"code": "media_contract_mismatch", "message": "media_contract_mismatch"}
                            if mismatch else None), runtime_stage="original_only" if mismatch else "completed")


def check_actor(executor, record, *, write=False, dashboard_read=False):
    from .delivery import authorize
    actor = authorize(executor.client, record.project_id, require_write=write)
    shared = (dashboard_read and not write and record.service in NATIVE_CHANNELS
              and record.status == "succeeded" and uses_order_film(record))
    if (not record.authority or actor.get("organization_id") != record.authority.get("organization_id")
            or (not shared and actor.get("user_id") != record.authority.get("user_id"))):
        raise PermissionError("order_scope_mismatch")
    return actor


def recover(executor, record, operation):
    """This path cannot call submit, status or a generic result-resume entry."""
    tasks = executor.tasks
    check_actor(executor, record, write=True)
    with tasks.task_lock(record.video_task_id):
        current = tasks.get(record.video_task_id)
        if not current.order_id or not current.runtime_task_id:
            raise TaskConflict("recovery_unavailable")
        if replayed(current, operation, "recover"):
            return current
        if (current.provider_state or {}).get("content_ref"):
            return current
        if current.runtime_stage != "collection_failed":
            raise TaskConflict("recovery_unavailable")
        adapter = getattr(executor, current.service)
        if current.service == "fal":
            if not adapter.bound(current):
                raise TaskConflict("channel_binding_changed")
        elif current.request.get("endpoint_profile_id") != adapter.profile:
            raise TaskConflict("channel_binding_changed")
        current = tasks.update(current, order_events=[*current.order_events, event("recover", operation_id=operation)])
        try:
            result = recover_upload(tasks, current)
        except (ValueError, TypeError, KeyError, OSError, httpx.HTTPError):
            from .generation_orders import failed
            return failed(tasks, current)
        if current.service == "apimart":
            if result is not None:
                return adapter.orders.acknowledge(result)
            return adapter.orders.collect(current, operation=operation)
        if current.service == "fal":
            if result is None:
                result = adapter.collect_original(current)
            if result.status == "succeeded" and result.collection:
                result = tasks.update(result, collection={**result.collection, "state": "ready",
                                      "last_error": None, "completed_at": event("ready")["at"]})
            return result
        if result is not None:
            return result
        with adapter.locked():
            state = dict(current.provider_state or {})
            if current.service == "google":
                return adapter.collect(current, state)
            if adapter.channel_mode:
                return adapter._channel_collect(current, state)
            return adapter.collect(current)


class NativeOrderAccess(MembershipAccess):
    """Use the same version, scope and digest checks as the gateway adapters."""

    def __init__(self, executor, route):
        if route not in NATIVE_CHANNELS:
            raise ValueError("unsupported_channel")
        self.executor = executor
        self.route = route

    def authorize_record(self, record, *, require_write=True):
        if record.service != self.route:
            raise PermissionError("order_scope_mismatch")
        return check_actor(self.executor, record, dashboard_read=not require_write)

    def public_result(self, record):
        state = record.provider_state
        return dict(task_id=record.video_task_id, video_task_id=record.video_task_id,
                    status=record.status, media=record.media, content_ref=state["content_ref"],
                    download_path=state["download_path"], input_digest=record.input_digest)


def order_adapter(executor, record):
    if record.service in NATIVE_CHANNELS:
        return NativeOrderAccess(executor, record.service)
    if record.service == "google-flow":
        return executor.google_flow
    if record.service == "higgsfield":
        return executor.higgsfield
    raise ValueError("unsupported_channel")


def fixed_result(executor, record):
    """Return only an authorized, validated final order slot. Never read the local MP4."""
    from .imports import SHA256
    media = record.media or {}
    if (record.status != "succeeded" or record.delivery or record.request.get("postprocess")
            or media.get("validation", "passed") != "passed" or media.get("integrity", "passed") != "passed"
            or not isinstance(media.get("sha256"), str) or not SHA256.fullmatch(media["sha256"])
            or type(media.get("size")) is not int or media["size"] <= 0):
        raise ValueError("result_not_ready")
    fixed = order_adapter(executor, record).verified_version(record)
    public = dict(sha256=media["sha256"], size=media["size"], mime="video/mp4")
    for key in ("width", "height", "duration_ms", "frames"):
        if type(media.get(key)) is int and media[key] > 0:
            public[key] = media[key]
    return dict(project_id=record.project_id, task_id=record.video_task_id, video_task_id=record.video_task_id,
                status="succeeded", order_id=record.order_id, service=record.service, artifact_id=fixed, media=public)


def station_shot(record):
    from .h3_history import processing_result
    state = record.provider_state or {}
    if processing_result(record):
        return True
    if record.service == "comfyui":
        # Even a missing or invalid receipt cannot make a local copy public.
        return True
    if record.service == "tela":
        return bool(state.get("fixed_media_id"))
    if record.service == "jimeng":
        return state.get("archive_on_result") is True
    if record.service == "sr":
        return state.get("archive_stage") == "sr" and state.get("archive_on_result") is True
    if record.service == "h3-latent-upscale":
        return state.get("archive_stage") == "latent" and state.get("archive_on_result") is True
    return (record.video_task_id.startswith("vec-") and
            bool(state.get("archive_requested") or state.get("archive_on_result") or state.get("fixed_media_id")))


def uses_order_film(record):
    if station_shot(record):
        return True
    if record.service in {"higgsfield", "google-flow"}:
        return True
    # Never substitute a generation original for the final postprocessed film.
    return (record.service in NATIVE_CHANNELS and bool(record.order_id)
            and "content_ref" in (record.provider_state or {})
            and not record.delivery and not record.request.get("postprocess"))


def private_execution_cache(operation):
    return (operation in {"tela.station_input", "tela.output", "comfyui"}
            or operation.startswith(("video.sr.fixed.", "video.h3.latent.fixed.")))


def private_order_output(record, artifact_id):
    return (record is not None and uses_order_film(record)
            and artifact_id in (record.artifact_id, (record.delivery or {}).get("final_artifact_id")))


def film_receipt(executor, record):
    from .artifact_output import source, validate_media
    if station_shot(record):
        from .film_archive import dashboard_shot
        return dashboard_shot(executor, record)
    if not uses_order_film(record):
        raise ValueError('unsupported_channel')
    validate_media(record.media)
    result = fixed_result(executor, record)
    return dict(task_id=record.video_task_id, project_id=record.project_id,
                artifact_id=result['artifact_id'], source=source(record),
                sha256=record.media['sha256'], size=record.media['size'])
