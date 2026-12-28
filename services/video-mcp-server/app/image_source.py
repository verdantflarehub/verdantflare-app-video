"""Import one fixed media version using Station, never a caller-supplied URL."""
import hashlib
import os
from pathlib import Path
import re
import ssl
from tempfile import TemporaryDirectory

import httpx

from .artifact_output import uuid7
from .artifacts import MAX_ARTIFACT_BYTES, require_filename, require_project_id
from .imports import FORMATS, SHA256, UUID7


def _client():
    trust = ssl.create_default_context()
    if os.getenv("VIDEO_ARTIFACT_CA_FILE"):
        trust.load_verify_locations(os.environ["VIDEO_ARTIFACT_CA_FILE"])
    return httpx.Client(trust_env=False, follow_redirects=False, timeout=45, verify=trust)


def _check(response):
    if response.status_code in (401, 403):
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


def import_moss(executor, authorize, **kwargs):
    return import_station(executor, authorize, artifact_id=None, **kwargs)


def import_station(executor, authorize, *, project_id, image_task_id, source_content_ref,
                   artifact_id, filename, size, sha256, purpose, idempotency_key, approved_frame=None,
                   expected_kind="image", max_bytes=MAX_ARTIFACT_BYTES, ratings=None, expected_digest=None):
    ref = source_content_ref
    derive = artifact_id is not None and filename is None and size is None and sha256 is None
    mime = None if derive else FORMATS.get(Path(require_filename(filename)).suffix.lower(), "")
    moss = image_task_id is not None
    if expected_kind not in ("image", "video", "audio") or moss and expected_kind != "image":
        raise ValueError("invalid_image_source")
    if (require_project_id(project_id) != project_id or (derive and moss and approved_frame is None)
            or not derive and (not mime or not SHA256.fullmatch(sha256)
                               or type(size) is not int or not 0 < size <= MAX_ARTIFACT_BYTES)):
        raise ValueError("invalid_image_source")
    if moss and (purpose != "reference" or not re.fullmatch(r"imgtask-[0-9a-f]{16}", image_task_id)
                 or not derive and (size > 32 * 1024 * 1024 or not mime.startswith("image/")
                                    or not re.fullmatch(r"[a-zA-Z0-9_.-]+", filename))):
        raise ValueError("invalid_image_source")
    if artifact_id is not None:
        if ref is not None or not artifact_id.startswith("vfa1_") or not UUID7.fullmatch(artifact_id[5:]):
            raise ValueError("invalid_image_source")
    elif (not moss or not isinstance(ref, dict) or set(ref) != {"store_id", "artifact_id", "version_id"}
          or not all(isinstance(s, str) and UUID7.fullmatch(s) for s in ref.values())):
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

    with _client() as client:
        if artifact_id is not None:
            response = client.post(endpoint + "/v2/artifacts/media/resolve",
                                   headers={**headers(), "X-Project-Id": project_id},
                                   json={"project_id": project_id, "artifact_id": artifact_id})
            _check(response)
            version = response.json()
            if not isinstance(version, dict):
                raise ValueError("image_source_mismatch")
            if derive:
                mime, size, sha256 = (version.get(k) for k in ("mime", "size", "sha256"))
                ext = next((k for k, v in FORMATS.items() if mime == v and v.startswith(expected_kind + "/")), None)
                if (not ext or type(size) is not int or not 0 < size <= min(max_bytes, MAX_ARTIFACT_BYTES)
                        or not isinstance(sha256, str) or not SHA256.fullmatch(sha256)):
                    raise ValueError("image_source_mismatch")
                filename = ("frame" if expected_kind == "image" else "reference") + ext
            ref = {k: version.get(k) for k in ("store_id", "artifact_id", "version_id")}
            if (not all(isinstance(v, str) and UUID7.fullmatch(v) for v in ref.values())
                    or "vfa1_" + ref["version_id"] != artifact_id):
                raise ValueError("image_source_mismatch")
        if approved_frame is not None and (
                not moss or not derive or size > 32 * 1024 * 1024
                or approved_frame.get("content_ref") != ref or approved_frame.get("sha256") != sha256
                or approved_frame.get("artifact_id") != artifact_id
                or approved_frame.get("image_task_id") != image_task_id):
            raise ValueError("image_source_mismatch")
        path = endpoint + "/v2/artifacts/" + ref["version_id"]
        query = dict(store_id=ref["store_id"], artifact_id=ref["artifact_id"])
        if artifact_id is None:
            response = client.get(path, params=query, headers=headers())
            _check(response)
            version = response.json()
        expected = dict(ref, organization_id=actor["organization_id"], size=size, sha256=sha256, mime=mime)
        if moss:
            expected["source"] = dict(kind="task_output", service_id="image", project_id=project_id, run_id=image_task_id)
        if (not isinstance(version, dict) or any(version.get(k) != v for k, v in expected.items())
                or not isinstance(version.get("source"), dict) or version["source"].get("project_id") != project_id):
            raise ValueError("image_source_mismatch")
        if expected_digest is not None and sha256 != expected_digest:
            raise ValueError("image_source_mismatch")
        if ratings is not None:
            from .lipsync_fixed import check_ratings
            check_ratings(ratings, [version])
        recheck()
        store = executor.imports
        record = store.prepare(project_id=project_id, filename=filename, sha256=sha256,
                               idempotency_key=idempotency_key, size=size, purpose=purpose,
                               source_content_ref=ref, verified_image_task=image_task_id,
                               station_id=None if moss else artifact_id)
        options = {}
        if mime == "video/mp4":
            options = {"character_swap_source": True} if purpose == "character_swap_source" else {"video_limit": 45}
        if record["status"] != "committed":
            # Reserve the identity before streaming. A failed read leaves no usable
            # local artifact. Retrying re-reads the pinned version under fresh ACLs.
            # Close the writer before the decoder and publisher reopen the file
            # on Windows. The private directory is cleaned on every exit path.
            with TemporaryDirectory(dir=store.root) as staging:
                temp_path = Path(staging) / "source.image"
                with temp_path.open("xb") as tmp:
                    if artifact_id is not None:
                        _download(client, endpoint + "/v2/artifacts/media/" + artifact_id, {},
                                  {**headers(), "X-Project-Id": project_id}, tmp, size, sha256)
                    else:
                        _download(client, path, query, headers(), tmp, size, sha256)
                media = store.validate_media(temp_path, mime, **options)
                recheck()
                record = store.commit_image(project_id, record["import_id"], temp_path, media)
        elif options:
            asset = store.artifacts.get(record["artifact"]["artifact_id"], project_id)
            store.validate_media(store.artifacts.content_path(asset), mime, **options)
    recheck()
    if not moss:
        record.update(purpose=purpose, filename=filename)
    elif artifact_id:
        record["artifact_id"] = artifact_id
    return record
