"""Archive a verified local operator result without sending media through a client."""
import hashlib
import os
import subprocess
import uuid

from .artifact_output import uuid7
from .image_source import _client


def upload(client, actor, asset, path, task, write_id):
    url = os.environ["VIDEO_ARTIFACT_SERVICE_URL"].rstrip("/") + "/v2/artifacts/"
    token = os.environ["VIDEO_ARTIFACT_SERVICE_TOKEN"]

    def headers():
        return {"Authorization": "Bearer " + token, "X-User-Id": actor["user_id"],
                "X-Organization-Id": actor["organization_id"], "X-Request-Id": uuid7()}

    def body(response):
        response.raise_for_status()
        return response.json() if response.content else {}

    source = dict(kind="task_output", service_id="video", project_id=asset.project_id, run_id=task)
    meta = dict(source=source, sha256=asset.sha256, size=asset.size, mime="video/mp4")
    upload = body(client.post(url + "uploads", headers=headers(), json={**meta, "write_id": write_id}))
    target = url + "uploads/" + str(uuid.UUID(upload["upload_id"]))
    state = body(client.get(target, headers=headers()))["state"]
    if state == "prepared":
        with path.open("rb") as stream:
            body(client.put(target + "/content", content=stream,
                            headers={**headers(), "Content-Type": "video/mp4", "Content-Length": str(asset.size)}))
    elif state != "committed":
        raise ValueError("upload_not_ready")
    version = body(client.post(target + "/commit", headers=headers()))
    expected = {**meta, "organization_id": actor["organization_id"], "created_by": actor["user_id"]}
    if any(version.get(k) != v for k, v in expected.items()):
        raise ValueError("film_result_mismatch")
    ref = {k: str(uuid.UUID(version[k])) for k in ("version_id", "artifact_id", "store_id")}
    with client.stream("GET", url + ref["version_id"] + "/content", headers=headers(),
                       params={k: ref[k] for k in ("artifact_id", "store_id")}) as r:
        r.raise_for_status()
        digest = hashlib.sha256()
        count = 0
        for chunk in r.iter_bytes():
            digest.update(chunk)
            count += len(chunk)
            if count > asset.size:
                raise ValueError("film_readback_size")
        if count != asset.size or digest.hexdigest() != asset.sha256:
            raise ValueError("film_readback_hash")
    return ref


def archive(store, actor, job, result):
    aid = result.get("output_artifact_id")
    if not aid or result.get("artifact_id") != aid:
        raise ValueError("film_result_identity")
    asset = store.get(aid, job["project"])
    path = store.content_path(asset)
    if (asset.sha256 != job.get("expected_sha256", asset.sha256)
            or asset.project_id != job["project"] or asset.artifact_id != aid or asset.media_type != "video/mp4"
            or asset.operation != "videoh3.generation" or not path.is_file() or path.is_symlink()
            or not 0 < asset.size == path.stat().st_size <= 1024**3):
        raise ValueError("film_media_mismatch")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != asset.sha256:
            raise ValueError("film_media_hash")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0",
                    "-map", "0:a?", "-f", "null", "-"], timeout=90, capture_output=True, check=True)
    with _client() as client:
        ref = upload(client, actor, asset, path, job["task"], job["write_id"])
    return {"media": ref, "sha256": asset.sha256}
