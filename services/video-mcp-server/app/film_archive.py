"""Archive a verified local operator result without sending media through a client."""
import hashlib
import os
import subprocess
import sqlite3
from contextlib import closing

from .artifact_output import uuid7
from .image_source import _client
from .imports import UUID7


def upload(client, actor, row, path):
    url = os.environ["VIDEO_ARTIFACT_SERVICE_URL"].rstrip("/") + "/v2/artifacts/"
    token = os.environ["VIDEO_ARTIFACT_SERVICE_TOKEN"]

    def headers():
        return {"Authorization": "Bearer " + token, "X-User-Id": actor["user_id"],
                "X-Organization-Id": actor["organization_id"], "X-Request-Id": uuid7()}

    def body(response):
        response.raise_for_status()
        return response.json() if response.content else {}

    source = dict(kind="task_output", service_id="video", project_id=row["project"], run_id=row["task"])
    meta = dict(source=source, sha256=row["sha256"], size=row["size"], mime="video/mp4")
    prep = body(client.post(url + "generation-originals", headers=headers(),
                            json={"upload": dict(meta, write_id=row["write_id"]), "output_id": "0"}))
    if (not isinstance(prep, dict) or prep.get("state") not in ("prepared", "committed")
            or not all(isinstance(prep.get(k), str) and UUID7.fullmatch(prep[k])
                       for k in ("upload_id", "artifact_id", "version_id"))):
        raise ValueError("film_upload_mismatch")
    target = url + "uploads/" + prep["upload_id"]
    # A prepared upload may already have all bytes after a lost PUT response.
    commit = client.post(target + "/commit", headers=headers())
    if (prep["state"] == "prepared" and commit.status_code == 409
            and commit.json().get("code") == "CONTENT_NOT_READY"):
        local = path()
        with local.open("rb") as stream:
            body(client.put(target + "/content", content=stream,
                            headers={**headers(), "Content-Type": "video/mp4", "Content-Length": str(row["size"])}))
        commit = client.post(target + "/commit", headers=headers())
    version = body(commit)
    expected = dict(meta, organization_id=actor["organization_id"], created_by=actor["user_id"],
                    artifact_id=prep["artifact_id"], version_id=prep["version_id"])
    if (not isinstance(version, dict) or any(version.get(k) != v for k, v in expected.items())
            or not isinstance(version.get("store_id"), str) or not UUID7.fullmatch(version["store_id"])):
        raise ValueError("film_result_mismatch")
    ref = {k: version[k] for k in ("version_id", "artifact_id", "store_id")}
    fixed = "vfa1_" + ref["version_id"]
    with client.stream("GET", url + "media/" + fixed + "/content",
                       headers={**headers(), "X-Project-Id": row["project"], "Accept-Encoding": "identity"}) as r:
        r.raise_for_status()
        if (r.status_code != 200 or r.headers.get("Content-Type", "").split(";")[0] != meta["mime"]
                or r.headers.get("Content-Encoding", "identity") != "identity"):
            raise ValueError("film_readback_type")
        digest = hashlib.sha256()
        count = 0
        for chunk in r.iter_bytes():
            digest.update(chunk)
            count += len(chunk)
            if count > row["size"]:
                raise ValueError("film_readback_size")
        if count != row["size"] or digest.hexdigest() != row["sha256"]:
            raise ValueError("film_readback_hash")
    return ref


def _verified_file(store, project, aid, expected, operation):
    asset = store.get(aid, project)
    path = store.content_path(asset)
    if (expected is not None and asset.sha256 != expected
            or asset.project_id != project or asset.artifact_id != aid or asset.media_type != "video/mp4"
            or asset.operation != operation or (operation == "tela.output" and asset.filename != "output.mp4")
            or not path.is_file() or path.is_symlink()
            or not 0 < asset.size == path.stat().st_size <= 1024**3):
        raise ValueError("film_media_mismatch")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != asset.sha256:
            raise ValueError("film_media_hash")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0",
                    "-map", "0:a?", "-f", "null", "-"], timeout=90, capture_output=True, check=True)
    return asset, path


def archive(store, actor, job, result, *, tela=False):
    operation = "tela.output" if tela else "videoh3.generation"
    table = "tela_originals" if tela else "h3_originals"
    job = dict(job)  # Automatic collection passes a sqlite3.Row.
    project, task = job["project"], job["task"]
    aid = result.get("output_artifact_id")
    if (not aid or result.get("artifact_id") != aid or result.get("task_id", task) != task
            or result.get("project_id", project) != project):
        raise ValueError("film_result_identity")
    declared = [value for value in (job.get("expected_sha256"), result.get("output_sha256"),
                                     (result.get("media") or {}).get("sha256")) if value is not None]
    if len(set(declared)) > 1:
        raise ValueError("film_media_mismatch")
    expected = declared[0] if declared else None
    key = actor["organization_id"], project, task
    local = None
    with closing(sqlite3.connect(store.root / ".film-receipts.db", timeout=10)) as db:
        db.row_factory = sqlite3.Row
        db.execute(f"""CREATE TABLE IF NOT EXISTS {table} (
            org TEXT NOT NULL, project TEXT NOT NULL, task TEXT NOT NULL, owner TEXT NOT NULL,
            native TEXT NOT NULL, sha256 TEXT NOT NULL, size INTEGER NOT NULL, write_id TEXT NOT NULL,
            PRIMARY KEY(org, project, task), UNIQUE(org, owner, write_id))""")

        def lookup():
            return db.execute(f"SELECT * FROM {table} WHERE org=? AND project=? AND task=?", key).fetchone()

        row = lookup()
        if row is None:
            asset, local = _verified_file(store, project, aid, expected, operation)
            with db:
                db.execute(f"""INSERT INTO {table} VALUES(?,?,?,?,?,?,?,?)
                              ON CONFLICT(org, project, task) DO NOTHING""",
                           (*key, actor["user_id"], aid, asset.sha256, asset.size, job["write_id"]))
                row = lookup()
                if row["sha256"] != asset.sha256 or row["size"] != asset.size:
                    raise ValueError("film_media_mismatch")
        if row["owner"] != actor["user_id"]:
            raise PermissionError("project_access_denied")
        if row["native"] != aid or expected is not None and row["sha256"] != expected:
            raise ValueError("film_media_mismatch")

    def verified_path():
        if local is not None:
            return local
        return _verified_file(store, project, aid, row["sha256"], operation)[1]

    with _client() as client:
        ref = upload(client, actor, row, verified_path)
    return {"media": ref, "sha256": row["sha256"]}
