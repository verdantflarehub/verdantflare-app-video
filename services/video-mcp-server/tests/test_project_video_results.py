"""Exercise Studio's actual task, raw video and artifact chunk handlers offline."""
import base64
import hashlib
import json
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from app import h3_history, operator_forward, server, video_candidate
from app.artifact_output import uuid7
from app.artifacts import ArtifactStore
from app.dashboard import Dashboard
from app.delivery import CALLER
from app.executor import VideoExecutor
from app.tasks import TaskStore, TaskNotFound


@pytest.fixture
def shared(tmp_path, monkeypatch):
    actor = dict(user_id=uuid7(), organization_id=uuid7())
    pid, rev, task = uuid7(), uuid7(), "vec-20261224060000-0001"
    files = ArtifactStore(tmp_path)
    asset = files.create_from_chunks(project_id=pid, operation="videoh3.generation",
                                     filename="clip.mp4", media_type="video/mp4", chunks=[b"original"])
    row = dict(userId=uuid7(), organizationId=actor["organization_id"], projectId=pid, taskId=task,
               appId="video-engine-cluster", tool="videoh3.generate", status="succeeded",
               route="h3-fasth3", outputArtifactId=asset.artifact_id, paramsDigest="private",
               createdAt="2026-12-24T06:00:00Z", updatedAt="2026-12-24T06:01:00Z",
               params={"prompt": "private", "references": {"images": [{"artifact_id": "private"}]}},
               stageOutputs={"media": {"width": 1344, "prompt": "private"}})
    manifest = dict(project_id=pid, category="creative_video", files=[], selections=[], domain_documents=[],
                    run_refs=[dict(service_id="video", run_id=task)])
    head = dict(project_id=pid, revision_id=rev, head_revision_id=rev, manifest=manifest, can_write=True)
    env = dict(VIDEO_PROJECT_SERVICE_URL="https://projects.invalid", VIDEO_PROJECT_SERVICE_TOKEN="test",
               VIDEO_ENGINE_CLUSTER_MCP_URL="https://engine.invalid/mcp", VIDEO_MCP_BEARER_TOKEN="unit")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    state = SimpleNamespace(row=row, actor=actor, head=head, project=pid, task=task, allowed=True, asset=asset,
                            commit=Mock(), revision=rev)
    def dispatch(req):
        assert req.headers["X-User-Id"] == actor["user_id"]
        assert req.headers["X-Organization-Id"] == actor["organization_id"]
        if req.url.host == "engine.invalid":
            assert req.method == "GET"
            return httpx.Response(200, json=row if req.url.path.endswith(task) else {"items": [row]})
        if req.url.path.endswith("/video_candidate"):
            return state.commit(json.loads(req.content))
        if req.url.path == "/internal/v1/project/list":
            return httpx.Response(200, json={"items": [{"project_id": pid, "name": "Dance"}]})
        assert req.url.path == "/internal/v1/project/open"
        assert json.loads(req.content)["project_id"] == pid
        if json.loads(req.content).get("require_write") and not head["can_write"]:
            return httpx.Response(403)
        return httpx.Response(200 if state.allowed else 403, json=head)

    token = CALLER.set(actor)
    try:
        with httpx.Client(transport=httpx.MockTransport(dispatch)) as client:
            monkeypatch.setattr(operator_forward, "_client", client)
            executor = VideoExecutor(files, TaskStore(tmp_path), client)
            state.executor = executor
            state.api = Dashboard(executor)
            monkeypatch.setattr(server, "executor", executor)
            monkeypatch.setattr(server, "_active_tasks", lambda: executor.tasks)
            state.get = lambda: h3_history.get(executor.tasks, task, read_client=client)
            yield state
    finally:
        CALLER.reset(token)


def test_marked_shot_cannot_use_native_url_or_chunks(shared, monkeypatch):
    from starlette.routing import Route
    s = shared
    monkeypatch.setattr(server, "_active_artifacts", lambda: s.executor.artifacts)
    app = Starlette(routes=[*s.api.routes(), Route("/artifacts/{artifact_id}/content", server.artifact_content)])
    app.add_middleware(server.BearerAuthMiddleware)
    headers = {"Authorization":"Bearer unit", "X-Organization-Id":s.actor["organization_id"],
               "X-User-Id":s.actor["user_id"]}
    path = f"/artifacts/{s.asset.artifact_id}/content"
    with TestClient(app, headers=headers) as client:
        assert client.get(path).content == b"original"
        s.row.update(archiveOnResult=True, source="mcp", archivePending=True)
        urls = (path, f"/api/tasks/{s.task}/video-chunk/0", f"/api/artifacts/{s.asset.artifact_id}/chunk/0")
        for url in urls:
            assert client.get(url).status_code == 410
        assert client.get(f"/api/tasks/{s.task}/receipt").status_code == 409
        s.head["manifest"]["run_refs"].clear()
        for url in urls:
            assert client.get(url).status_code == 404


def test_downstream_reference_does_not_grant_shot_access(shared, monkeypatch):
    s = shared
    s.executor.tasks.create(project_id=s.project, authority=s.actor, idempotency_key="consumer",
                            input_digest="a" * 64, runtime_task_id=None, status="running",
                            request=dict(service="sr", source_artifact_id=s.asset.artifact_id))
    app = Starlette(routes=s.api.routes())
    app.add_middleware(server.BearerAuthMiddleware)
    headers = {"Authorization": "Bearer unit", "X-Organization-Id": s.actor["organization_id"],
               "X-User-Id": s.actor["user_id"]}
    path = f"/api/artifacts/{s.asset.artifact_id}/chunk/0"
    with TestClient(app, headers=headers) as client:
        assert "no-store" in client.get(path).headers["cache-control"]
        with monkeypatch.context() as patch:
            patch.setattr(h3_history, "records", Mock(side_effect=RuntimeError("unavailable")))
            assert client.get(path).status_code == 503
        with monkeypatch.context() as patch:
            owner = s.get()
            other = owner.model_copy(update={"video_task_id": "vec-20261224060000-0002"})
            patch.setattr(h3_history, "records", Mock(return_value=[owner, other]))
            assert client.get(path).status_code == 404
        s.row.update(archiveOnResult=True, source="mcp", archivePending=True)
        assert client.get(path).status_code == 410
        s.head["manifest"]["run_refs"].clear()
        assert client.get(path).status_code == 404


@pytest.mark.parametrize("operation", ["tela.station_input", "tela.output"])
def test_tela_cache_is_not_a_dashboard_download(shared, monkeypatch, operation):
    from starlette.routing import Route
    s = shared
    cache = s.executor.artifacts.create_from_chunks(project_id=s.project, operation=operation,
                                                    filename="input.mp4", media_type="video/mp4", chunks=[b"cache"])
    s.executor.tasks.create(project_id=s.project, authority=s.actor, idempotency_key="consumer",
                            input_digest="b" * 64, runtime_task_id=None, status="running",
                            request=dict(service="sr", source_artifact_id=cache.artifact_id))
    monkeypatch.setattr(server, "_active_artifacts", lambda: s.executor.artifacts)
    app = Starlette(routes=[*s.api.routes(), Route("/artifacts/{artifact_id}/content", server.artifact_content)])
    app.add_middleware(server.BearerAuthMiddleware)
    headers = {"Authorization": "Bearer unit", "X-Organization-Id": s.actor["organization_id"],
               "X-User-Id": s.actor["user_id"]}
    with TestClient(app, headers=headers) as client:
        assert client.get(f"/api/artifacts/{cache.artifact_id}/chunk/0").status_code == 404
        assert client.get(f"/artifacts/{cache.artifact_id}/content").status_code == 404


def test_read_original_and_recheck_each_chunk(shared):
    s = shared
    record = s.get()
    assert record.authority["user_id"] == s.row["userId"]
    assert "private" not in record.model_dump_json()
    assert server.video_list(project_id=s.project).structured_content["total"] == 1
    assert server.video_list().structured_content["total"] == 0
    assert not h3_history.records(task_id=s.task)
    paths = [f"/api/tasks/{s.task}", f"/api/tasks/{s.task}/video-chunk/0",
             f"/api/artifacts/{s.asset.artifact_id}/chunk/0"]
    app = Starlette(routes=s.api.routes())
    app.add_middleware(server.BearerAuthMiddleware)
    headers = {"Authorization": "Bearer unit", "X-Organization-Id": s.actor["organization_id"],
               "X-User-Id": s.actor["user_id"]}
    with TestClient(app, headers=headers) as client:
        detail = client.get(paths[0])
        assert detail.status_code == 200 and detail.json()["references"] == []
        assert detail.json()["prompt"] == "" and "private" not in detail.text
        assert not detail.json()["can_mark_rating"]
        for path in paths[1:]:
            chunk = client.get(path)
            assert "no-store" in chunk.headers["cache-control"]
            assert base64.b64decode(chunk.json()["data_b64"]) == b"original"
        cache = s.executor.artifacts.root / "previews"
        cache.mkdir(exist_ok=True)
        (cache / (s.asset.sha256 + ".jpg")).write_bytes(bytes.fromhex("ffd8ffe00001ffd9"))
        preview = f"/api/tasks/{s.task}/thumbnail-json"
        assert "no-store" in client.get(preview).headers["cache-control"]
        paths.append(preview)
        s.allowed = False
        for path in paths:
            assert client.get(path).status_code in (403, 404)
    with pytest.raises(TaskNotFound):
        h3_history.get(s.executor.tasks, s.task)


@pytest.mark.parametrize("change", [
    {"organizationId": "different"}, {"hidden": True}, {"userId": ""}, {"status": "failed"},
    {"tool": "videoh3.depth"}, {"taskId": "vec-20261224060000-0002"}, {"outputArtifactId": ""},
])
def test_wrong_source_hidden_or_incomplete(shared, change):
    shared.row.update(change)
    with pytest.raises(TaskNotFound):
        shared.get()


def test_must_be_current_link_and_project(shared, monkeypatch):
    s = shared
    for field, value in [("category", "personal"), ("project_id", uuid7()), ("run_refs", []),
                         ("run_refs", [{"run_id": s.task, "service_id": "image"}])]:
        original = s.head["manifest"][field]
        s.head["manifest"][field] = value
        with pytest.raises(TaskNotFound):
            s.get()
        s.head["manifest"][field] = original
    s.head["head_revision_id"] = uuid7()
    with pytest.raises(TaskNotFound):
        s.get()
    s.head["head_revision_id"] = s.revision
    monkeypatch.delenv("VIDEO_PROJECT_SERVICE_TOKEN")
    with pytest.raises(TaskNotFound):
        s.get()


@pytest.mark.parametrize("processed", [False, True])
def test_operator_receipt_for_film_and_candidate(shared, monkeypatch, tmp_path, processed):
    from app import film, film_archive
    s = shared
    ref = {key: uuid7() for key in ("store_id", "artifact_id", "version_id")}
    fixed = "vfa1_" + ref["version_id"]
    digest = s.asset.sha256
    media = dict(sha256=digest, size=8, frames=158, width=1344, height=768)
    s.row.update(userId=s.actor["user_id"], route="h3-singularity", source="mcp", archiveOnResult=True,
                 archivePending=True, stage="completed", stageOutputs=dict(media=media, output_sha256=digest))
    monkeypatch.setattr(s.executor, "artifacts", ArtifactStore(tmp_path / "empty"))
    if processed:
        s.row["params"]["postprocess"] = dict(regenerate_2k=dict(grid_mode="budget_1440p"),
                                               rife=dict(target_fps_num=48, target_fps_den=1))
        s.row["stageOutputs"].update(generation="art_" + "1"*32, generation_sha256="a"*64,
            regenerate_2k="art_" + "2"*32, regenerate_2k_input_sha256="a"*64, regenerate_2k_sha256="b"*64,
            postprocess_rife=s.asset.artifact_id, postprocess_rife_input_sha256="b"*64, postprocess_rife_sha256=digest)
    job = dict(project=s.project, task=s.task, draft=uuid7(), first_image="first", attempt=uuid7(),
               phase="submitted", finish_id=uuid7())
    result = dict(task_id=s.task, project_id=s.project, status="succeeded", route=s.row["route"],
                  output_sha256=digest, artifact_id=s.asset.artifact_id, output_artifact_id=s.asset.artifact_id,
                  media=media.copy(), image_guidance="first_frame", request_id="film-" + job["draft"],
                  reference_mapping=[dict(tag="<Picture 1>", artifact_id="first")])
    monkeypatch.setattr(operator_forward, "status", Mock(return_value=result))
    monkeypatch.setattr(film_archive, "archive", Mock(side_effect=AssertionError("duplicate archive")))
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_URL", "https://station.invalid")
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_TOKEN", "test")
    version = dict(ref, sha256=digest, size=8, mime="video/mp4", created_by=s.actor["user_id"],
                   organization_id=s.actor["organization_id"],
                   source=dict(kind="task_output", service_id="video", project_id=s.project, run_id=s.task))
    def resolve(req):
        assert req.method == "POST" and req.url.path == "/v2/artifacts/media/resolve"
        assert json.loads(req.content) == dict(project_id=s.project, artifact_id=fixed)
        assert req.headers["X-User-Id"] == s.actor["user_id"]
        return httpx.Response(200, json=version)
    station = Mock(side_effect=resolve)
    monkeypatch.setattr(film_archive, "_client", lambda: httpx.Client(transport=httpx.MockTransport(station)))
    event = Mock(return_value=dict(file_id=uuid7(), media=ref))
    monkeypatch.setattr(film, "project_call", event)
    operation = uuid7()
    def candidate():
        return video_candidate.collect(s.executor, s.project, s.revision, operation, s.task,
                                       digest, "advertisement", lambda _: False)
    def automatic():
        return film.collect(s.executor, job, s.actor)
    for collect in (automatic, candidate):
        with pytest.raises(film_archive.ShotPending):
            collect()
    s.row.update(archivePending=False)
    with pytest.raises(film_archive.ShotPending):
        candidate()
    s.row.update(fixedMediaId=fixed)
    if processed:
        with monkeypatch.context() as patch:
            patch.setitem(s.row["stageOutputs"], "postprocess_rife_input_sha256", "c"*64)
            with pytest.raises(ValueError):
                candidate()
    with monkeypatch.context() as patch:
        patch.setitem(s.row, "userId", uuid7())
        with pytest.raises(PermissionError):
            candidate()
    with monkeypatch.context() as patch:
        patch.setitem(media, "frames", 159)
        with pytest.raises(ValueError):
            automatic()
    station.assert_not_called()
    for key in ("source", "created_by", "version_id"):
        with monkeypatch.context() as patch:
            patch.setitem(version, key, uuid7())
            with pytest.raises(ValueError):
                candidate()
    event.assert_not_called()
    s.commit.assert_not_called()
    assert automatic() == "archived"
    assert event.call_args.kwargs["media"] == ref
    doc = dict(s.head["manifest"], domain_documents=[{"document_type": "project-content"}],
               files=[dict(file_id=uuid7(), role="video", path=f"Candidates/{s.task}.mp4", content_ref=ref)])
    s.commit.return_value = httpx.Response(200, json=dict(revision_id=uuid7(), manifest=doc, project_id=s.project))
    saved = candidate()
    assert saved["artifact_id"] == fixed and "media" not in saved
    assert s.commit.call_args.args[0]["media"] == ref
    def revoke(req):
        s.head["can_write"] = False
        return resolve(req)
    station.side_effect = revoke
    with pytest.raises(PermissionError):
        automatic()
    event.assert_called_once()
    s.head["can_write"] = True
    def concurrent(req):
        s.head["revision_id"] = s.head["head_revision_id"] = uuid7()
        return resolve(req)
    station.side_effect = concurrent
    with pytest.raises(ValueError, match="project_revision_conflict"):
        candidate()
    s.commit.assert_called_once()


def test_collect_fixed_output_only(shared, monkeypatch):
    s = shared
    sha = s.asset.sha256
    ref = {key: uuid7() for key in ("store_id", "artifact_id", "version_id")}
    operation = uuid7()
    result = dict(task_id=s.task, project_id=s.project, status="succeeded", route="h3-fasth3",
                  output_sha256=sha, artifact_id=s.asset.artifact_id, output_artifact_id=s.asset.artifact_id,
                  media={"sha256": sha, "frames": 243, "width": 1344, "height": 768})
    monkeypatch.setattr(operator_forward, "status", Mock(return_value=result))
    archive = Mock(return_value={"media": ref, "sha256": sha})
    monkeypatch.setattr(video_candidate.film_archive, "archive", archive)
    def collect():
        return video_candidate.collect(s.executor, s.project, s.revision, operation, s.task,
                                       sha, "advertisement", lambda _: False)
    def commit(data):
        assert data["expected_revision_id"] == s.revision and data["operation_id"] == operation
        assert data["sha256"] == sha and data["frames"] == 243
        doc = dict(s.head["manifest"], domain_documents=[{"document_type": "project-content"}],
                   files=[dict(file_id=uuid7(), role="video", path=f"Candidates/{s.task}.mp4", content_ref=ref)])
        return httpx.Response(200, json={"revision_id": uuid7(), "manifest": doc, "project_id": s.project})
    s.commit.side_effect = commit
    s.head["can_write"] = False
    with pytest.raises(PermissionError):
        collect()
    s.head["can_write"] = True
    result["output_sha256"] = "a"*64
    with pytest.raises(ValueError):
        collect()
    archive.assert_not_called()
    s.commit.assert_not_called()
    result["output_sha256"] = sha
    candidate = collect()
    assert candidate["status"] == "candidate"
    assert candidate["artifact_id"] == "vfa1_" + ref["version_id"]
    assert "content_ref" not in candidate
    assert archive.call_args.args[2]["write_id"] == operation
    s.head["revision_id"] = s.head["head_revision_id"] = uuid7()
    with pytest.raises(ValueError):
        collect()
    archive.assert_called_once()
    s.commit.assert_called_once()
    assert any(t["name"] == "video.archive_candidate" for t in server.registry.tools)


def test_archive_rejects_changed_bytes_before_upload(shared, monkeypatch):
    s = shared
    archive = video_candidate.film_archive
    upload = Mock()
    monkeypatch.setattr(archive, "upload", upload)
    job = {"project": s.project, "task": s.task, "write_id": uuid7(), "expected_sha256": "0" * 64}
    result = {"artifact_id": s.asset.artifact_id, "output_artifact_id": s.asset.artifact_id}
    with pytest.raises(ValueError, match="film_media_mismatch"):
        archive.archive(s.executor.artifacts, s.actor, job, result)
    job["expected_sha256"] = s.asset.sha256
    s.executor.artifacts.content_path(s.asset).write_bytes(b"modified")
    with pytest.raises(ValueError, match="film_media_hash"):
        archive.archive(s.executor.artifacts, s.actor, job, result)
    upload.assert_not_called()


@pytest.mark.parametrize("lost", ["put", "commit"])
def test_film_row_and_candidate_recover_the_same_original(shared, monkeypatch, lost):
    from app import film, film_archive

    s = shared
    ref = {key: uuid7() for key in ("store_id", "artifact_id", "version_id")}
    write, upload = uuid7(), uuid7()
    puts, prepares = [], []
    state = {"ready": False, "committed": False}
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_URL", "https://station.invalid")
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_TOKEN", "test")
    monkeypatch.setattr(film_archive.subprocess, "run", Mock())

    def dispatch(req):
        path = req.url.path
        if path.endswith("/generation-originals"):
            body = json.loads(req.content)
            prepares.append(body)
            assert body["output_id"] == "0" and body["upload"]["write_id"] == write
            assert body["upload"]["source"] == dict(kind="task_output", service_id="video",
                                                    project_id=s.project, run_id=s.task)
            return httpx.Response(200, json=dict(ref, upload_id=upload,
                state="committed" if state["committed"] else "prepared"))
        if req.method == "PUT":
            assert path.endswith("/uploads/" + upload + "/content")
            puts.append(req.read())
            state["ready"] = True
            if lost == "put":
                raise httpx.ReadError("PUT response lost")
            return httpx.Response(204)
        if path.endswith("/commit"):
            if not state["ready"]:
                return httpx.Response(409, json={"code": "CONTENT_NOT_READY"})
            if not state["committed"] and lost == "commit":
                state["committed"] = True
                raise httpx.ReadError("commit response lost")
            state["committed"] = True
            return httpx.Response(200, json={**prepares[-1]["upload"], **ref,
                "organization_id": s.actor["organization_id"], "created_by": s.actor["user_id"]})
        assert path.endswith("/media/vfa1_" + ref["version_id"] + "/content")
        assert req.headers["X-Project-Id"] == s.project and not req.url.query
        return httpx.Response(200, content=b"original", headers={"Content-Type": "video/mp4"})

    monkeypatch.setattr(film_archive, "_client", lambda: httpx.Client(transport=httpx.MockTransport(dispatch)))
    with film.ledger(s.executor.artifacts) as db:
        job = db.execute("SELECT ? AS project, ? AS task, ? AS write_id", (s.project, s.task, write)).fetchone()
    result = dict(task_id=s.task, project_id=s.project, output_sha256=s.asset.sha256,
                  artifact_id=s.asset.artifact_id, output_artifact_id=s.asset.artifact_id)
    with pytest.raises(httpx.ReadError):
        film_archive.archive(s.executor.artifacts, s.actor, job, result)
    recovered = ArtifactStore(s.executor.artifacts.root)
    monkeypatch.setattr(recovered, "get", Mock(side_effect=AssertionError("unexpected cache access")))
    receipt = film_archive.archive(recovered, s.actor, job, result)
    assert receipt == dict(media=ref, sha256=s.asset.sha256)
    candidate = dict(job, write_id=uuid7(), expected_sha256=s.asset.sha256)
    assert film_archive.archive(recovered, s.actor, candidate, result) == receipt
    assert len(prepares) == 3 and prepares[0] == prepares[1] == prepares[2]
    assert puts == [b"original"]
    with pytest.raises(PermissionError):
        film_archive.archive(recovered, dict(s.actor, user_id=uuid7()), job, result)
    with pytest.raises(ValueError):
        film_archive.archive(recovered, s.actor, job, dict(result, output_sha256="0"*64))
    assert len(prepares) == 3


@pytest.mark.parametrize("mode", ["legacy", "archived", pytest.param("cold", marks=pytest.mark.skipif(
    not shutil.which("ffmpeg"), reason="requires ffmpeg"))])
def test_tela_dashboard_search_detail_and_media(shared, monkeypatch, mode):
    s = shared
    tid = "tela-20261223134529-0029"
    row = {**s.row, "taskId": tid, "appId": "tela", "tool": "tela.render",
           "params": {"mode": "T2VA", "prompt": "dance", "source": "private"}}
    if mode != "legacy":
        from app import film_archive, image_source
        raw = b"movie"
        if mode == "cold":
            raw = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                                           "color=blue:s=640x360:d=0.2", "-movflags", "frag_keyframe+empty_moov",
                                           "-f", "mp4", "pipe:1"])
        downloads = []
        version = dict(store_id=uuid7(), artifact_id=uuid7(), version_id=uuid7(), mime="video/mp4",
                       source=dict(kind="task_output", service_id="video", project_id=s.project, run_id=tid),
                       size=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                       organization_id=s.actor["organization_id"], created_by=row["userId"])
        fixed = "vfa1_" + version["version_id"]
        row.update(outputArtifactId=fixed, fixedMediaId=fixed,
                   stageOutputs=dict(artifact_id=fixed, output_sha256=version["sha256"]))
        monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_URL", "https://station.invalid")
        monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_TOKEN", "test")
        def station(req):
            if req.method == "GET":
                assert req.url.path == "/v2/artifacts/media/" + fixed + "/content"
                assert req.headers["X-User-Id"] == s.actor["user_id"]
                downloads.append(fixed)
                return httpx.Response(200, content=raw, headers={"Content-Type": "video/mp4"})
            assert req.url.path == "/v2/artifacts/media/resolve" and req.method == "POST"
            assert req.headers["X-User-Id"] == s.actor["user_id"]
            assert json.loads(req.content) == dict(project_id=s.project, artifact_id=fixed)
            return httpx.Response(200, json=version)
        monkeypatch.setattr(film_archive, "_client", lambda: httpx.Client(transport=httpx.MockTransport(station)))
        monkeypatch.setattr(image_source, "_client", film_archive._client)
    monkeypatch.setenv("TELA_CALLBACK_TOKEN", "bridge")
    monkeypatch.setenv("TELA_OPERATOR_MCP_URL", "https://tela.invalid/mcp")
    original = operator_forward._client

    def dispatch(req):
        if req.url.host != "tela.invalid":
            return original.send(req)
        assert req.headers["X-Organization-Id"] == s.actor["organization_id"]
        assert req.headers["X-User-Id"] == s.actor["user_id"]
        if req.url.path == "/internal/video/history":
            assert req.headers["Authorization"] == "Bearer bridge"
            return httpx.Response(200, json={"items": [row, row]})
        if req.url.path == "/api/v1/tasks":
            assert req.headers["X-Project-Id"] == s.project
            return httpx.Response(200, json={"items": [row]})
        assert req.url.path == "/api/v1/tasks/" + tid
        return httpx.Response(200 if s.allowed else 403, json=row)

    app = Starlette(routes=s.api.routes())
    app.add_middleware(server.BearerAuthMiddleware)
    headers = {"Authorization": "Bearer unit", "X-Organization-Id": s.actor["organization_id"],
               "X-User-Id": s.actor["user_id"]}
    with httpx.Client(transport=httpx.MockTransport(dispatch)) as remote, TestClient(app, headers=headers) as client:
        monkeypatch.setattr(operator_forward, "_client", remote)
        query = "/api/dashboard/query"
        for scope in ("all", s.project):
            search = client.post(query, json={"q": "dance", "project_id": scope}).json()
            assert [task["task_id"] for task in search["tasks"]] == [tid]
        monkeypatch.setattr(operator_forward, "_tela_api_url", lambda path: "https://tela.invalid" + path
                            if path != "/internal/video/history" else pytest.fail("unexpected global scan"))
        for scope in ("all", s.project):
            page = client.post(query, json={"q": tid, "project_id": scope}).json()
            assert "total" in page, page
            assert page["total"] == 1 and page["tasks"][0]["task_id"] == tid
            assert "order" not in page["tasks"][0]
        assert client.post(query, json={"q": tid, "status": "orders"}).json()["total"] == 0
        path = "/api/tasks/" + tid
        detail = client.get(path)
        assert detail.status_code == 200 and "private" not in detail.text
        assert not detail.json()["can_mark_rating"]
        if mode != "legacy":
            assert detail.json()["order_film"] and detail.json()["artifact_id"] == fixed
            assert detail.json()["media"]["size"] == version["size"]
            assert client.get(path + "/video-chunk/0").status_code == 410
            assert client.get(path + "/content").status_code == 410
            assert client.get(path + "/receipt").json()["source"] == version["source"]
            cache = s.executor.artifacts.root / "previews"
            cache.mkdir(exist_ok=True)
            if mode == "archived":
                (cache / (version["sha256"] + ".jpg")).write_bytes(bytes.fromhex("ffd8ffe00001ffd9"))
            assert not downloads
            assert client.get(path + "/thumbnail-json").status_code == 200
            assert client.get(path + "/thumbnail-json").status_code == 200
            assert downloads == ([fixed] if mode == "cold" else [])
            for key, value in (("sha256", "a" * 64), ("size", 0), ("created_by", uuid7()),
                               ("source", dict(version["source"], run_id=s.task))):
                with monkeypatch.context() as patch:
                    patch.setitem(version, key, value)
                    assert client.get(path + "/receipt").status_code == 400
            row["archivePending"] = True
            assert client.get(path).status_code == 404
            row.pop("archivePending")
            s.allowed = False
            for suffix in ("", "/receipt", "/thumbnail-json"):
                assert client.get(path + suffix).status_code == 404
            return
        assert detail.json()["artifact"]["sha256"] == s.asset.sha256
        chunk = client.get(path + "/video-chunk/0")
        assert "no-store" in chunk.headers["cache-control"]
        assert base64.b64decode(chunk.json()["data_b64"]) == b"original"
        for change in [{"hidden": True}, {"organizationId": "wrong"}, {"taskId": tid+"1"}]:
            with monkeypatch.context() as patch:
                for key, value in change.items():
                    patch.setitem(row, key, value)
                assert client.get(path).status_code == 404
        s.allowed = False
        assert client.get(path + "/video-chunk/0").status_code in (403, 404)
