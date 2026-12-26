"""Recoverable native Artifact prepare/put/commit; never label generated media user_import."""
import hashlib
import os
import re
import secrets
import ssl
import time
from urllib.parse import urlencode
import uuid

import httpx


def uuid7():
    # UUIDv7, RFC 9562: 48-bit timestamp, version, randomness, RFC variant.
    value = (int(time.time() * 1000) << 80) | (7 << 76) | (secrets.randbits(12) << 64)
    value |= (2 << 62) | secrets.randbits(62)
    return str(uuid.UUID(int=value))


def source(record):
    task_id = record.runtime_task_id
    if isinstance(task_id, str) and re.fullmatch(r"[0-9a-f]{32}", task_id):
        task_id = str(uuid.UUID(task_id))
    source = {"kind": "task_output", "service_id": "video", "project_id": record.project_id,
              "run_id": record.order_id or record.video_task_id}
    # Provider identifiers are not always UUIDs. Keep them in the domain journal.
    if task_id and re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", task_id):
        source["task_id"] = task_id
    return source


def validate_media(media):
    if (not isinstance(media, dict) or not isinstance(media.get("sha256"), str) or
            not re.fullmatch(r"[0-9a-f]{64}", media["sha256"]) or
            type(media.get("size")) is not int or not 0 < media["size"] <= 1024 ** 3):
        raise ValueError("invalid_media_metadata")


class ArtifactContentMismatchError(ValueError):
    """Raised when Station Artifact PUT /content rejects payload integrity (HTTP 400)."""


def _verify_readback_enabled() -> bool:
    return os.getenv("VIDEO_ARTIFACT_VERIFY_READBACK", "").strip().lower() in {"1", "true", "yes"}


def _merge_update(tasks, task_id: str, state_patch: dict | None = None, **fields):
    """Merge provider_state against latest on-disk record under write lock (M-01)."""
    with tasks.task_lock(task_id, purpose="write"):
        latest = tasks.get(task_id)
        if state_patch is not None:
            merged_state = {**(latest.provider_state or {}), **state_patch}
            fields["provider_state"] = merged_state
        return tasks._update_current(latest, **fields)


def publish(tasks, record, path, media, *, preverified: bool = False):
    """Register verified task output using the original durable upload identity."""
    validate_media(media)
    if path.is_symlink():
        raise ValueError("invalid_media_file")
    if preverified:
        if path.stat().st_size != media["size"]:
            raise ValueError("media_integrity_failed")
    else:
        with path.open("rb") as stream:
            if path.stat().st_size != media["size"] or hashlib.file_digest(stream, "sha256").hexdigest() != media["sha256"]:
                raise ValueError("media_integrity_failed")
    # Persist verifiable producer evidence and deterministic write_id before uploading to Artifact.
    latest = tasks.get(record.video_task_id)
    state = dict(latest.provider_state or {})
    write_id = state.get("artifact_write_id") or uuid7()
    record = _merge_update(
        tasks,
        record.video_task_id,
        {"produced_media": media, "artifact_write_id": write_id},
        runtime_stage="collecting",
        media=media,
    )
    return _commit(tasks, record, media, path)


def recover_upload(tasks, record):
    """Probe the journaled upload before any provider download. None permits normal collection."""
    state = record.provider_state or {}
    if not record.order_id or not state.get("artifact_put_started"):
        return None
    media = state.get("produced_media")
    validate_media(media)
    if (state.get("content_ref") or media != record.media
            or state.get("result_sha256", media["sha256"]) != media["sha256"]
            or state.get("original_size", media["size"]) != media["size"]):
        raise ValueError("artifact_receipt_mismatch")
    for key in ("artifact_upload_id", "artifact_write_id"):
        value = state.get(key)
        if not isinstance(value, str) or str(uuid.UUID(value)) != value:
            raise ValueError("invalid_upload_identity")
    return _commit(tasks, record, media, None)


def _commit(tasks, record, media, path):
    state = dict(record.provider_state or {})
    endpoint = os.getenv("VIDEO_ARTIFACT_SERVICE_URL", "").rstrip("/")
    token = os.getenv("VIDEO_ARTIFACT_SERVICE_TOKEN", "")
    if not endpoint or len(token) < 32:
        raise ValueError("native_artifact_not_configured")
    headers = {"Authorization": "Bearer " + token, "X-User-Id": record.authority["user_id"],
               "X-Organization-Id": record.authority["organization_id"], "X-Request-Id": uuid7()}
    trust = ssl.create_default_context()
    if os.getenv("VIDEO_ARTIFACT_CA_FILE"):
        trust.load_verify_locations(os.environ["VIDEO_ARTIFACT_CA_FILE"])
    with httpx.Client(trust_env=False, follow_redirects=False, timeout=120, verify=trust) as client:
        protected = bool(record.order_id)
        if "artifact_upload_id" not in state:
            body = {"write_id": state["artifact_write_id"], "source": source(record),
                    "sha256": media["sha256"], "size": media["size"], "mime": "video/mp4"}
            if protected:
                response = client.post(endpoint + "/v2/artifacts/generation-originals", headers=headers,
                                       json={"upload": body, "output_id": "0"})
            else:
                response = client.post(endpoint + "/v2/artifacts/uploads", headers=headers, json=body)
            response.raise_for_status()
            upload_id = str(uuid.UUID(response.json()["upload_id"]))
            record = _merge_update(tasks, record.video_task_id, {"artifact_upload_id": upload_id})
            state = dict(record.provider_state or {})
        upload = endpoint + "/v2/artifacts/uploads/" + state["artifact_upload_id"]
        response = client.get(upload, headers=headers)
        response.raise_for_status()
        upload_info = response.json()
        if (not isinstance(upload_info, dict)
                or upload_info.get("upload_id", state["artifact_upload_id"]) != state["artifact_upload_id"]):
            raise ValueError("artifact_receipt_mismatch")
        upload_state = upload_info["state"]
        if upload_state not in {"prepared", "committed"}:
            raise ValueError("artifact_upload_state_invalid")
        committed = None
        if protected and upload_state == "prepared" and state.get("artifact_put_started"):
            # The prior PUT may have completed without its response.
            receipt = client.post(upload + "/commit", headers=headers)
            error = receipt.json() if receipt.status_code == 409 else None
            if not isinstance(error, dict) or error.get("code") != "CONTENT_NOT_READY":
                receipt.raise_for_status()
                committed = receipt
        if upload_state == "prepared" and committed is None:
            if path is None:
                return None
            if protected:
                _merge_update(tasks, record.video_task_id, {"artifact_put_started": True})
            with path.open("rb") as stream:
                response = client.put(upload + "/content", headers={**headers, "Content-Type": "video/mp4",
                                      "Content-Length": str(media["size"])}, content=stream)
            if response.status_code == 400:
                if not protected:
                    path.unlink(missing_ok=True)
                raise ArtifactContentMismatchError("artifact_content_mismatch")
            response.raise_for_status()
        response = committed or client.post(upload + "/commit", headers=headers)
        response.raise_for_status()
        version = response.json()
        if (not isinstance(version, dict)
                or any(k in upload_info and upload_info[k] != version.get(k) for k in ("artifact_id", "version_id"))
                or version.get("sha256") != media["sha256"] or version.get("size") != media["size"] or
                version.get("source") != source(record) or version.get("organization_id") != record.authority["organization_id"] or
                version.get("created_by") != record.authority["user_id"] or version.get("mime") != "video/mp4"):
            raise ValueError("artifact_receipt_mismatch")
        if not all(isinstance(version.get(k), str) for k in ("store_id", "artifact_id", "version_id")):
            raise ValueError("artifact_receipt_mismatch")
        ref = {key: str(uuid.UUID(version[key])) for key in ("store_id", "artifact_id", "version_id")}
        if any(uuid.UUID(value).version != 7 or value != version[key] for key, value in ref.items()):
            raise ValueError("artifact_receipt_mismatch")
        download = "/v2/artifacts/" + ref["version_id"] + "/content?" + urlencode({
            "store_id": ref["store_id"], "artifact_id": ref["artifact_id"]})
        if _verify_readback_enabled():
            digest, size = hashlib.sha256(), 0
            with client.stream("GET", endpoint + download, headers=headers) as response:
                response.raise_for_status()
                for chunk in response.iter_bytes(1024 * 1024):
                    size += len(chunk)
                    if size > media["size"]:
                        raise ValueError("artifact_readback_mismatch")
                    digest.update(chunk)
            if size != media["size"] or digest.hexdigest() != media["sha256"]:
                raise ValueError("artifact_readback_mismatch")
    if protected:
        from .generation_orders import finalize
        return finalize(tasks, record, media, ref, download)
    return _merge_update(
        tasks,
        record.video_task_id,
        {"content_ref": ref, "download_path": download, "next_poll_at": 0},
        status="succeeded",
        runtime_stage="completed",
        media=media,
        error=None,
    )
