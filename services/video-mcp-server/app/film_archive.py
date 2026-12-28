"""Archive a verified local operator result without sending media through a client."""
import hashlib
import os
import subprocess
import sqlite3
from contextlib import closing

from .artifact_output import uuid7
from .image_source import _client
from .imports import UUID7


def upload(client, actor, row, path, *, mime="video/mp4"):
    if mime not in ("video/mp4", "image/png"):
        raise ValueError("film_upload_mismatch")
    url = os.environ["VIDEO_ARTIFACT_SERVICE_URL"].rstrip("/") + "/v2/artifacts/"
    token = os.environ["VIDEO_ARTIFACT_SERVICE_TOKEN"]

    def headers():
        return {"Authorization": "Bearer " + token, "X-User-Id": actor["user_id"],
                "X-Organization-Id": actor["organization_id"], "X-Request-Id": uuid7()}

    def body(response):
        response.raise_for_status()
        return response.json() if response.content else {}

    source = dict(kind="task_output", service_id="video", project_id=row["project"], run_id=row["task"])
    meta = dict(source=source, sha256=row["sha256"], size=row["size"], mime=mime)
    prep = body(client.post(url + "generation-originals", headers=headers(),
                            json={"upload": dict(meta, write_id=row["write_id"]), "output_id": dict(row).get("output_id", "0")}))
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
                            headers={**headers(), "Content-Type": mime, "Content-Length": str(row["size"])}))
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
    if operation in ("h3charswap.output", "h3charswap.comparison"):
        store = store.swap_cache()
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


_SECONDARY = {"comparison", "swap_preview", "sr_preview", "latent_preview"}


def archive(store, actor, job, result, *, tela=False, jimeng=False, stage="generation"):
    if stage not in {"generation", "regenerate_2k", "postprocess_rife", "depth", "lipsync", "motion_transfer",
                     "comparison", "character_swap", "swap_preview", "sr", "sr_preview", "latent", "latent_preview"}:
        raise ValueError("invalid_archive_stage")
    operation = "tela.output" if tela else ("video.result" if jimeng else "videoh3." + stage)
    if stage == "lipsync":
        operation = "videolipsync.lipsync"
    if stage in ("motion_transfer", "comparison"):
        operation = "h3motion.output" if stage == "motion_transfer" else "h3motion.comparison"
    if stage in ("character_swap", "swap_preview"):
        operation = "h3charswap.output" if stage == "character_swap" else "h3charswap.comparison"
    if stage in ("sr", "sr_preview"):
        operation = "video.sr.fixed.content" if stage == "sr" else "video.sr.fixed.preview"
    if stage in ("latent", "latent_preview"):
        operation = "video.h3.latent.fixed.content" if stage == "latent" else "video.h3.latent.fixed.preview"
    # Keep the existing single-shot tables. vec- and video_task_ keys are disjoint.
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
    key = actor["organization_id"], project, task + ("#comparison" if stage in _SECONDARY else "")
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
            if (jimeng or stage != "generation") and asset.size != result["media"]["size"]:
                raise ValueError("film_media_mismatch")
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
        upload_row = dict(row, task=task, output_id="1") if stage in _SECONDARY else row
        ref = upload(client, actor, upload_row, verified_path)
    if not tela:
        save_h3_receipt(store, row, ref)
    return {"media": ref, "sha256": row["sha256"]}


def save_h3_receipt(store, row, ref):
    """Publish only after Station commit and a full verified readback."""
    values = tuple(row[k] for k in ("org", "project", "task", "owner", "native", "sha256", "size")) + (
        ref["store_id"], ref["artifact_id"], ref["version_id"])
    with closing(sqlite3.connect(store.root / ".film-receipts.db", timeout=10)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS h3_fixed (
            org TEXT NOT NULL, project TEXT NOT NULL, task TEXT NOT NULL, owner TEXT NOT NULL,
            native TEXT NOT NULL, sha256 TEXT NOT NULL, size INTEGER NOT NULL,
            store_id TEXT NOT NULL, artifact_id TEXT NOT NULL, version_id TEXT NOT NULL,
            PRIMARY KEY(org, project, task))""")
        db.execute("INSERT INTO h3_fixed VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING", values)
        prior = db.execute("SELECT * FROM h3_fixed WHERE org=? AND project=? AND task=?", values[:3]).fetchone()
        if prior != values:
            raise ValueError("film_result_mismatch")


def h3_receipt(store, org, project, task):
    path = store.root / ".film-receipts.db"
    if not path.exists():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='h3_fixed'").fetchone():
            return None
        return db.execute("SELECT * FROM h3_fixed WHERE org=? AND project=? AND task=?",
                          (org, project, task)).fetchone()


def h3_result(executor, task, restricted, *, expected=None, pending=None):
    from .tasks import TaskStore
    # Operator IDs are not native task IDs. Use a separate lock namespace for both readers.
    lock_id = "video_task_" + hashlib.sha256(task.encode()).hexdigest()[:32]
    with TaskStore(executor.artifacts.root).task_lock(lock_id, purpose="archive"):
        return _h3_result(executor, task, restricted, expected, pending)


def _h3_result(executor, task, restricted, expected, pending):
    """Read previously verified results or collect only eligible new, owned single shots."""
    from . import h3_history
    record = h3_history.get(executor.tasks, task, read_client=executor.client, processing=True)
    if expected and record.service != expected:
        raise ValueError("result_not_ready")
    state = record.provider_state or {}
    if pending is not None:
        from .delivery import CALLER
        caller = CALLER.get() or {}
        if (not state.get("archive_pending") or not state.get("archive_on_result") or state.get("fixed_media_id")
                or record.runtime_stage != "completed" or record.project_id != pending["project_id"]
                or (record.media or {}).get("sha256") != pending["sha256"]
                or any(not caller.get(k) or caller[k] != (record.authority or {}).get(k)
                       for k in ("user_id", "organization_id"))):
            raise PermissionError("archive_unavailable")
    stage = state.get("archive_stage")
    if state.get("postprocessed") and not stage:
        raise ValueError("film_result_mismatch")
    if stage in ("motion_transfer", "character_swap"):
        if pending is not None and pending.get("comparison_sha256") != state["comparison_media"]["sha256"]:
            raise ValueError("comparison_mismatch")
        main = _shot_result(executor, task, record, restricted, stage=stage)
        preview = record.model_copy(update=dict(artifact_id=state["comparison_id"], media=state["comparison_media"],
            provider_state=dict(state, fixed_media_id=state["comparison_fixed"])))
        comp = _shot_result(executor, task, preview, restricted,
                            stage="swap_preview" if stage == "character_swap" else "comparison")
        if main["artifact_id"] == comp["artifact_id"]:
            raise ValueError("comparison_mismatch")
        if stage == "character_swap":
            return dict(main, preview_artifact_id=comp["artifact_id"], preview_media=comp["media"])
        return dict(main, comparison_artifact_id=comp["artifact_id"], comparison_media=comp["media"])
    return _shot_result(executor, task, record, restricted, stage=stage or "generation")


def jimeng_result(executor, task, restricted, *, background=False):
    with executor.tasks.task_lock(task):
        record = executor.tasks.get(task)
        _validate_jimeng(record)
        automatic = (record.provider_state or {}).get("auto_archive") is True
        if background and (not automatic or not record.authority):
            raise PermissionError("project_access_denied")
        result = _shot_result(executor, task, record, restricted, jimeng=True,
                              authority=record.authority if background else None)
        if automatic and (record.collection or {}).get("archived") is not True:
            from datetime import UTC, datetime
            executor.tasks.update(record, collection=dict(record.collection or {}, state="ready", archived=True,
                                  completed_at=datetime.now(UTC).isoformat(), next_attempt_at=0, last_error=None))
        return result


def _validate_jimeng(record):
    state, media, request = record.provider_state or {}, record.media or {}, record.request
    if (record.service != "jimeng" or record.runtime_route != "jimeng" or record.order_id
            or state.get("archive_on_result") is not True or record.delivery or request.get("postprocess")
            or state.get("result_sha256") != media.get("sha256")
            or any(type(media.get(k)) is not int or media[k] <= 0 for k in ("width", "height", "duration_ms", "size"))):
        raise ValueError("result_not_ready")
    width, height = media["width"], media["height"]
    ratio = request.get("aspect_ratio")
    seconds = request.get("duration_seconds")
    if request.get("operation") != "video.promote_sample" and (
            not ratio or type(seconds) is not int or seconds <= 0):
        raise ValueError("film_result_mismatch")
    if ratio:
        a, b = map(int, ratio.split(":"))
        if abs(width*b - height*a) > max(a, b):
            raise ValueError("film_result_mismatch")
    if seconds and abs(media["duration_ms"] - seconds*1000) > 100:
        raise ValueError("film_result_mismatch")
    minimum = {"480p": 480, "720p": 720, "1080p": 1080, "4k": 2160}.get(request.get("resolution"))
    if not minimum or min(width, height) < minimum:
        raise ValueError("film_result_mismatch")


class ShotPending(ValueError):
    """Only the archive workflow may create the missing receipt."""


def dashboard_shot(executor, record):
    from .native_orders import station_shot
    if not station_shot(record):
        raise ValueError("unsupported_shot")
    state = record.provider_state or {}
    if record.service == "comfyui":
        if record.status != "succeeded" or not state.get("content_ref"):
            raise ShotPending("result_not_ready")
        source = {}
        result = executor.comfyui.public_result(record, resolved_source=source)
        return dict(task_id=record.video_task_id, project_id=record.project_id,
                    artifact_id=result["artifact_id"], sha256=result["media"]["sha256"],
                    size=result["media"]["size"], source=source)
    jimeng = record.service == "jimeng"
    if jimeng:
        _validate_jimeng(record)
    elif record.service == "sr" and not (record.media or {}).get("sha256"):
        raise ShotPending("result_not_ready")
    elif not state.get("archive_on_result") or state.get("archive_pending"):
        raise ShotPending("result_not_ready")
    # The dashboard checked visibility and ratings on this exact record.
    task = record.video_task_id
    if record.service == "h3-latent-upscale":
        result = executor.processing[record.service].public_result(record)
    else:
        result = _shot_result(executor, task, record, lambda _: False, jimeng=jimeng, read_only=True,
                              stage=state.get("archive_stage") or "generation")
    return dict(task_id=task, project_id=record.project_id, artifact_id=result["artifact_id"],
                source=dict(kind="task_output", service_id="video", project_id=record.project_id, run_id=task),
                sha256=result["media"]["sha256"], size=result["media"]["size"])


def _shot_result(executor, task, record, restricted, *, jimeng=False, stage="generation", authority=None, read_only=False):
    from .delivery import authorize
    from .imports import SHA256

    project = record.project_id
    auth = {"authority": authority} if authority is not None else {}
    actor = authorize(executor.client, project, require_write=False, **auth)
    owner = record.authority or {}
    if (actor["organization_id"] != owner.get("organization_id") or record.video_task_id != task
            or (jimeng and owner.get("user_id") != actor["user_id"]) or restricted(record)):
        raise PermissionError("project_access_denied")
    media = record.media or {}
    digest = media.get("sha256")
    if (record.status != "succeeded" or not record.artifact_id or not isinstance(digest, str)
            or not SHA256.fullmatch(digest)):
        raise ValueError("result_not_ready")
    store = executor.artifacts
    key = actor["organization_id"], project, task + ("#comparison" if stage in _SECONDARY else "")
    state = record.provider_state or {}
    if "motion_inputs" in state:
        from .motion_fixed import bind
        from .server import _active_ratings
        bind(store, _active_ratings(), actor, project, state["motion_inputs"], params=record.request)
    if "fixed_inputs" in state:
        from .tela_inputs import resolve
        versions = []
        admitted = {"source": record.request["source_artifact_id"]}
        if stage in ("sr", "sr_preview") and record.request.get("backend") == "video-refvsr":
            admitted.update({role: guide["artifact_id"] for role, guide in record.request["guides"].items()})
        if stage == "lipsync":
            admitted["audio"] = record.request["audio_artifact_id"]
        resolve(store, actor, project, state["fixed_inputs"], restore=False, resolved_versions=versions,
                admitted=admitted)
        digests = {"vfa1_" + v["version_id"]: v["sha256"] for v in versions}
        if any(digests.get(fixed) != state[role + "_sha256"] for role, fixed in state["fixed_inputs"].items()):
            raise ValueError("film_source_mismatch")
        from .lipsync_fixed import check_ratings
        from .server import _active_ratings
        check_ratings(_active_ratings(), versions)
    fixed = state.get("fixed_media_id")
    if fixed:
        # A completed operator receipt survives the loss of the entire local cache.
        if (jimeng or not state.get("archive_on_result") or state.get("archive_pending")
                or not isinstance(fixed, str) or not fixed.startswith("vfa1_") or not UUID7.fullmatch(fixed[5:])):
            raise ValueError("film_result_mismatch")
        ref = {"version_id": fixed[5:]}
        size = media.get("size")
    else:
        row = h3_receipt(store, *key)
        if row is None:
            if read_only:
                raise ShotPending("result_not_ready")
            if (not (record.provider_state or {}).get("archive_on_result")
                    or owner.get("user_id") != actor["user_id"]):
                raise ValueError("result_not_ready")
            if authorize(executor.client, project, require_write=True, **auth) != actor:
                raise PermissionError("project_access_denied")
            result = dict(task_id=task, project_id=project, output_sha256=digest, media=media,
                          artifact_id=record.artifact_id, output_artifact_id=record.artifact_id)
            archive(store, actor, dict(project=project, task=task, write_id=uuid7()), result, jimeng=jimeng, stage=stage)
            row = h3_receipt(store, *key)
        if (not row or row["owner"] != owner.get("user_id") or row["native"] != record.artifact_id
                or row["sha256"] != digest or media.get("size", row["size"]) != row["size"]):
            raise ValueError("film_result_mismatch")
        ref = {k: row[k] for k in ("store_id", "artifact_id", "version_id")}
        if not all(UUID7.fullmatch(v) for v in ref.values()):
            raise ValueError("film_result_mismatch")
        fixed = "vfa1_" + ref["version_id"]
        size = row["size"]
    # Tela's read-only dashboard projection includes the digest but no byte count.
    tela = read_only and record.service == "tela" and record.video_task_id.startswith("tela-")
    version = _resolve_version(actor, owner, project, task, ref, digest, size, tela=tela)
    return dict(project_id=project, task_id=task, video_task_id=task, route=record.runtime_route,
                status="succeeded", artifact_id=fixed, output_artifact_id=fixed,
                media=dict(sha256=digest, size=version["size"], mime="video/mp4"))


def _resolve_version(actor, owner, project, task, ref, digest, size, *, tela=False):
    fixed = "vfa1_" + ref["version_id"]
    if not tela and (type(size) is not int or not 0 < size <= 1 << 30):
        raise ValueError("film_result_mismatch")
    headers = {"Authorization": "Bearer " + os.environ["VIDEO_ARTIFACT_SERVICE_TOKEN"],
               "X-User-Id": actor["user_id"], "X-Organization-Id": actor["organization_id"],
               "X-Project-Id": project, "X-Request-Id": uuid7()}
    with _client() as client:
        response = client.post(os.environ["VIDEO_ARTIFACT_SERVICE_URL"].rstrip("/") + "/v2/artifacts/media/resolve",
                               headers=headers, json=dict(project_id=project, artifact_id=fixed))
        if response.status_code in (401, 403, 404):
            raise PermissionError("artifact_access_denied")
        response.raise_for_status()
        version = response.json()
    if tela:
        size = version.get("size") if isinstance(version, dict) else None
        if type(size) is not int or not 0 < size <= 1 << 30:
            raise ValueError("film_result_mismatch")
    source = dict(kind="task_output", service_id="video", project_id=project, run_id=task)
    expected = dict(ref, source=source, created_by=owner["user_id"], organization_id=actor["organization_id"],
                    sha256=digest, size=size, mime="video/mp4")
    if (not isinstance(version, dict) or any(version.get(k) != v for k, v in expected.items())
            or not all(isinstance(version.get(k), str) and UUID7.fullmatch(version[k])
                       for k in ("store_id", "artifact_id", "version_id"))):
        raise ValueError("film_result_mismatch")
    return version


def project_receipt(store, actor, job, result, record):
    """Reuse operator-owned receipts. Only unmarked legacy jobs use local upload."""
    from .imports import SHA256

    project, task = job["project"], job["task"]
    state = record.provider_state or {}
    owner = record.authority or {}
    if (record.project_id != project or record.video_task_id != task or record.status != "succeeded"
            or owner.get("organization_id") != actor["organization_id"]):
        raise PermissionError("project_access_denied")
    fixed = state.get("fixed_media_id")
    if not (state.get("archive_requested") or state.get("archive_on_result") or state.get("archive_pending")
            or state.get("postprocessed") or fixed is not None):
        return archive(store, actor, job, result)
    if owner.get("user_id") != actor["user_id"]:
        raise PermissionError("project_access_denied")
    if state.get("archive_pending") or not fixed:
        raise ShotPending("result_not_ready")
    media = record.media or {}
    digest = media.get("sha256")
    if (not state.get("archive_on_result") or not state.get("archive_stage")
            or not isinstance(fixed, str) or not fixed.startswith("vfa1_") or not UUID7.fullmatch(fixed[5:])
            or not record.artifact_id or result.get("task_id") != task or result.get("project_id") != project
            or result.get("route") != record.runtime_route or result.get("status") != "succeeded"
            or result.get("artifact_id") != record.artifact_id or result.get("output_artifact_id") != record.artifact_id
            or not isinstance(digest, str) or not SHA256.fullmatch(digest) or result.get("output_sha256") != digest
            or result.get("media") != media
            or any(type(media.get(k)) is not int or media[k] <= 0 for k in ("width", "height", "frames"))):
        raise ValueError("film_result_mismatch")
    version = _resolve_version(actor, owner, project, task, {"version_id": fixed[5:]}, digest, media.get("size"))
    return {"media": {k: version[k] for k in ("store_id", "artifact_id", "version_id")}, "sha256": digest}
