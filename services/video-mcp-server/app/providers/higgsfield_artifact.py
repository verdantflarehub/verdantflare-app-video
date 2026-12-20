"""Download Higgsfield media, then register it through Video output handling."""
import hashlib
import os

from ..artifact_output import publish, validate_media
from ..artifact_compat import higgsfield_output_path


def _download_higgsfield(adapter, record, path, media):
    temporary = path.with_suffix(".part")
    try:
        digest, size = hashlib.sha256(), 0
        suffix, headers = "/content", adapter.headers()
        if media.get("validation") == "mismatch":
            from ..generation_orders import scope_headers
            suffix, headers = "/original", scope_headers(adapter, record)
        with adapter.client.stream("GET", adapter.url + "/v1/jobs/" + record.video_task_id + suffix,
                                   headers=headers) as response:
            response.raise_for_status()
            with temporary.open("wb") as stream:
                for chunk in response.iter_bytes(1024 * 1024):
                    size += len(chunk)
                    if size > media["size"]:
                        raise ValueError("media_size_mismatch")
                    stream.write(chunk)
                    digest.update(chunk)
                stream.flush()
                os.fsync(stream.fileno())
        if size != media["size"] or digest.hexdigest() != media["sha256"]:
            raise ValueError("media_integrity_failed")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def collect(adapter, record, media):
    tasks = adapter.executor.tasks
    path = higgsfield_output_path(tasks, record)
    validate_media(media)
    if path.is_symlink():
        raise ValueError("invalid_media_file")
    downloaded_now = False
    if not path.exists():
        _download_higgsfield(adapter, record, path, media)
        downloaded_now = True
    return publish(tasks, record, path, media, preverified=downloaded_now)
