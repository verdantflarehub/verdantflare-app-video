"""Import one fixed MOSS version using Station, never a caller-supplied URL."""
import hashlib
import os
from pathlib import Path
import re
import ssl
from tempfile import TemporaryDirectory

import httpx

from .artifact_output import uuid7
from .artifacts import require_filename, require_project_id
from .imports import FORMATS, SHA256, UUID7


def _client():
    trust = ssl.create_default_context()
    if os.getenv("VIDEO_ARTIFACT_CA_FILE"):
        trust.load_verify_locations(os.environ["VIDEO_ARTIFACT_CA_FILE"])
    return httpx.Client(trust_env=False, follow_redirects=False, timeout=45, verify=trust)


def _check(response):
    if response.status_code in (401, 403, 404):
        raise PermissionError("artifact_access_denied")
    if response.status_code != 200:
        raise ValueError("image_source_unavailable")


def _download(client, path, query, headers, stream, size, sha256):
    total = 0
    digest = hashlib.sha256()
    with client.stream("GET", path + "/content", params=query, headers=headers) as response:
        _check(response)
        if response.headers.get("content-encoding", "identity") != "identity":
            raise ValueError("image_source_mismatch")
        for block in response.iter_bytes(128 * 1024):
            total += len(block)
            if total > size:
                raise ValueError("image_source_mismatch")
            stream.write(block)
            digest.update(block)
    if total != size or digest.hexdigest() != sha256:
        raise ValueError("image_source_mismatch")
    stream.flush()


def import_moss(executor, authorize, *, project_id, image_task_id, source_content_ref,
                filename, size, sha256, purpose, idempotency_key):
    ref = source_content_ref
    mime = FORMATS.get(Path(require_filename(filename)).suffix.lower(), "")
    if (require_project_id(project_id) != project_id or purpose != "reference"
            or not re.fullmatch(r"imgtask-[0-9a-f]{16}", image_task_id)
            or not isinstance(ref, dict) or set(ref) != {"store_id", "artifact_id", "version_id"}
            or not all(isinstance(s, str) and UUID7.fullmatch(s) for s in ref.values())
            or not SHA256.fullmatch(sha256) or type(size) is not int or not 0 < size <= 32 * 1024 * 1024
            or not mime.startswith("image/") or not re.fullmatch(r"[a-zA-Z0-9_.-]+", filename)):
        raise ValueError("invalid_image_source")
    actor = authorize(executor.client, project_id)
    endpoint = os.getenv("VIDEO_ARTIFACT_SERVICE_URL", "").rstrip("/")
    token = os.getenv("VIDEO_ARTIFACT_SERVICE_TOKEN", "")
    if not endpoint or not token:
        raise ValueError("image_source_unavailable")

    def recheck():
        if authorize(executor.client, project_id) != actor:
            raise PermissionError("project access denied")

    def headers():
        return {"Authorization": "Bearer " + token, "X-User-Id": actor["user_id"],
                "X-Organization-Id": actor["organization_id"], "X-Request-Id": uuid7(),
                "Accept-Encoding": "identity"}

    path = endpoint + "/v2/artifacts/" + ref["version_id"]
    query = dict(store_id=ref["store_id"], artifact_id=ref["artifact_id"])
    with _client() as client:
        response = client.get(path, params=query, headers=headers())
        _check(response)
        version = response.json()
        source = dict(kind="task_output", service_id="image", project_id=project_id, run_id=image_task_id)
        expected = dict(ref, source=source, organization_id=actor["organization_id"],
                        size=size, sha256=sha256, mime=mime)
        if not isinstance(version, dict) or any(version.get(k) != v for k, v in expected.items()):
            raise ValueError("image_source_mismatch")
        recheck()
        store = executor.imports
        record = store.prepare(project_id=project_id, filename=filename, sha256=sha256,
                               idempotency_key=idempotency_key, size=size, purpose=purpose,
                               source_content_ref=ref, verified_image_task=image_task_id)
        if record["status"] != "committed":
            # Reserve the identity before streaming. A failed read leaves no usable
            # local artifact. Retrying re-reads the pinned version under fresh ACLs.
            # Close the writer before the decoder and publisher reopen the file
            # on Windows. The private directory is cleaned on every exit path.
            with TemporaryDirectory(dir=store.root) as staging:
                temp_path = Path(staging) / "source.image"
                with temp_path.open("xb") as tmp:
                    _download(client, path, query, headers(), tmp, size, sha256)
                media = store.validate_media(temp_path, mime)
                recheck()
                record = store.commit_image(project_id, record["import_id"], temp_path, media)
    recheck()
    return record
