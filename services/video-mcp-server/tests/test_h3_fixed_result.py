"""H3 operator history, durable archive and public MCP result, without a GPU."""
import asyncio
import hashlib
import json
import shutil
import subprocess
from types import SimpleNamespace

import httpx
import pytest

from app import film_archive, h3_history, server
from app.artifact_output import uuid7
from app.artifacts import ArtifactStore


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
@pytest.mark.parametrize("channel", ["h3", "jimeng", "2k", "rife", "2k-rife", "auto-2k-rife"])
def test_result_resumes_original_and_rechecks_scope(tmp_path, monkeypatch, channel):
    jimeng = channel == "jimeng"
    regen, rife = "2k" in channel, "rife" in channel
    final = "postprocess_rife" if rife else "regenerate_2k" if regen else "generation"
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_URL", "https://station.invalid")
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_TOKEN", "x"*40)
    task = "vec-20261226000000-0001"
    project, org, user = uuid7(), uuid7(), uuid7()
    actor = dict(user_id=user, organization_id=org)
    raw = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
        ("color=blue:s=1280x720:d=4:r=24" if jimeng else "color=blue:s=128x72:d=1:r=24"), "-c:v", "libx264", "-threads", "1",
        "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "pipe:1"])
    digest = hashlib.sha256(raw).hexdigest()
    store = ArtifactStore(tmp_path)
    if jimeng:
        from app.providers.jimeng import JimengAdapter
        from app.tasks import TaskStore

        tasks = TaskStore(tmp_path)
        executor = SimpleNamespace(tasks=tasks, client=None, artifacts=store)
        adapter = executor.jimeng = JimengAdapter(executor)
        executor.result = lambda tid: adapter.result(tasks.get(tid))
        monkeypatch.setattr(server, "executor", executor)
        monkeypatch.setattr(server, "_active_tasks", lambda: tasks)
        monkeypatch.setattr(server, "_active_artifacts", lambda: store)
        monkeypatch.setattr("app.providers.jimeng.authorize", lambda *a, **kw: actor)
        monkeypatch.setattr(adapter, "_resolve_endpoint", lambda: ("https://gateway.invalid", "x"*40))
        downloads = []
        monkeypatch.setattr(adapter, "download_result", lambda *a, **kw: downloads.append(a) or raw)
        with tasks.exclusive():
            record = tasks.create(project_id=project, authority=actor, idempotency_key="one",
                input_digest=digest, runtime_task_id="jm_1", runtime_route="jimeng", status="running",
                request=dict(route="jimeng", mode="image_to_video", resolution="720p",
                             aspect_ratio="16:9", duration_seconds=4))
        task = record.video_task_id
        record = adapter.collect_media(record)
        assert record.status == "succeeded"
        asset = store.get(record.artifact_id, project)
    else:
        asset = store.create_from_chunks(project_id=project, operation="videoh3." + final,
            filename="shot.mp4", media_type="video/mp4", chunks=[raw])
        data = dict(taskId=task, projectId=project, userId=user, organizationId=org,
                    appId="video-engine-cluster", tool="videoh3.generate", source="mcp",
                    params=dict(postprocess={}), status="succeeded", route="h3-singularity",
                    createdAt="now", updatedAt="now", outputArtifactId=asset.artifact_id,
                    stageOutputs=dict(media=dict(sha256=digest, frames=24, width=128, height=72)))
        monkeypatch.setattr(server, "executor", SimpleNamespace(tasks=None, client=None, artifacts=store))
        monkeypatch.setattr(h3_history, "get", lambda *a, **kw: h3_history._project(data, org, user, project, task))
    monkeypatch.setattr(server, "_is_task_nsfw", lambda _: False)
    monkeypatch.setattr("app.delivery.authorize", lambda *a, **kw: actor)
    ref = {k: uuid7() for k in ("store_id", "artifact_id", "version_id")}
    version = dict(ref, organization_id=org, created_by=user, sha256=digest, size=len(raw),
                   mime="video/mp4", source=dict(kind="task_output", service_id="video",
                                                project_id=project, run_id=task))
    fixed = "vfa1_" + ref["version_id"]
    upload = uuid7()
    writes, puts, gets, resolutions = [], [], [], []
    denied = False

    def station(req):
        assert req.headers["X-User-Id"] == user and req.headers["X-Organization-Id"] == org
        path = req.url.path
        if path.endswith("/generation-originals"):
            body = json.loads(req.content)
            assert body["output_id"] == "0" and body["upload"]["source"] == version["source"]
            writes.append(body["upload"]["write_id"])
            return httpx.Response(200, json=dict(ref, upload_id=upload, state="committed" if puts else "prepared"))
        if path.endswith("/commit"):
            if not puts:
                return httpx.Response(409, json=dict(code="CONTENT_NOT_READY"))
            if len(writes) == 1:
                raise httpx.ReadTimeout("lost commit response")
            return httpx.Response(200, json=version)
        if req.method == "PUT":
            assert req.content == raw
            puts.append(path)
            return httpx.Response(200, json={})
        assert req.headers["X-Project-Id"] == project
        if path.endswith("/resolve"):
            assert json.loads(req.content) == dict(project_id=project, artifact_id=fixed)
            resolutions.append(path)
            return httpx.Response(403 if denied else 200, json=version)
        assert path == f"/v2/artifacts/media/{fixed}/content"
        gets.append(path)
        return httpx.Response(200, content=raw, headers={"Content-Type": "video/mp4"})

    monkeypatch.setattr(film_archive, "_client", lambda: httpx.Client(transport=httpx.MockTransport(station)))

    def read():
        return asyncio.run(server.mcp.call_tool("video.result", dict(task_id=task)))

    assert read().is_error  # Historical, no marker.
    if jimeng:
        state = dict(record.provider_state, archive_on_result=True)
        for bad in [dict(postprocess={"rife": True}), dict(resolution="1080p"),
                    dict(duration_seconds=6), dict(aspect_ratio="9:16")]:
            tasks.update(record, provider_state=state, request=dict(record.request, **bad))
            assert read().is_error
        tasks.update(record, provider_state=state, request=record.request)
    else:
        data["archiveOnResult"] = True
        data["params"]["postprocess"] = {"rife": True}
        assert read().is_error
        post = data["params"]["postprocess"] = {}
        if regen or rife:
            stages = data["stageOutputs"]
            stages.update(generation="art_" + "1"*32, generation_sha256="a"*64,
                          output_sha256=digest, media=dict(sha256=digest, size=len(raw)))
            if regen:
                post["regenerate_2k"] = dict(grid_mode="budget_1440p")
                stages.update(regenerate_2k="art_" + "2"*32, regenerate_2k_input_sha256="a"*64,
                              regenerate_2k_sha256="b"*64 if rife else digest)
            if rife:
                post["rife"] = dict(target_fps_num=48, target_fps_den=1)
                stages.update(postprocess_rife_input_sha256="b"*64 if regen else "a"*64,
                              postprocess_rife_sha256=digest)
            stages[final] = asset.artifact_id
            for key, bad in [(final, stages["generation"]), (final+"_input_sha256", "c"*64),
                             ("output_sha256", "a"*64), ("media", dict(sha256=digest, size=len(raw)+1))]:
                old, stages[key] = stages[key], bad
                assert read().is_error
                stages[key] = old
    from app.dashboard import Dashboard
    from app.delivery import CALLER
    from app.tasks import TaskStore
    from starlette.applications import Starlette
    from starlette.testclient import TestClient
    monkeypatch.setattr("app.image_source._client", lambda: httpx.Client(transport=httpx.MockTransport(station)))

    def dashboard_read(pending):
        executor = SimpleNamespace(client=None, higgsfield=None, runtime_version="test", artifacts=server.executor.artifacts,
                                   tasks=server.executor.tasks or TaskStore(tmp_path))
        dashboard = Dashboard(executor)
        token = CALLER.set(actor)
        try:
            with TestClient(Starlette(routes=dashboard.routes())) as client:
                url = "/api/tasks/" + task
                detail = client.get(url)
                assert detail.status_code == 200, detail.text
                assert asset.artifact_id not in detail.text
                assert client.get(url+"/video-chunk/0").status_code == 410
                receipt = client.get(url+"/receipt")
                if pending:
                    assert detail.json()["archive_pending"] and not detail.json()["artifact_id"]
                    assert receipt.status_code == 409
                else:
                    assert detail.json()["artifact_id"] == fixed and detail.json()["order_film"]
                    assert detail.json()["media"]["size"] == len(raw)
                    assert receipt.json()["artifact_id"] == fixed and receipt.json()["source"]["run_id"] == task
                    thumb = client.get(url+"/thumbnail")
                    assert thumb.status_code == 200 and thumb.content.startswith(b"\xff\xd8")
                    assert "no-store" in thumb.headers["cache-control"]
                    from app.content_rating import ContentRatingStore
                    ratings = ContentRatingStore(executor.tasks.db_path, domain="video")
                    ratings.mark_rating(version_id=ref["version_id"], project_id=project, actor_user_id=user)
                    for suffix in ("","/receipt","/thumbnail"):
                        assert client.get(url+suffix).status_code == 404
        finally:
            CALLER.reset(token)

    dashboard_read(True)
    assert not writes
    automatic = channel.startswith("auto-")
    if automatic:
        secret = "h"*48
        monkeypatch.setenv("VIDEO_H3_ARCHIVE_TOKEN", secret)
        monkeypatch.setenv("VIDEO_MCP_BEARER_TOKEN", "m"*48)
        data["stage"] = "completed"

        async def archive(token=secret, owner=user, **patch):
            headers = {"Authorization": "Bearer "+token, "X-User-Id": owner, "X-Organization-Id": org}
            body = dict(task_id=task, project_id=project, sha256=digest)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://test") as c:
                return await c.post("/internal/h3/archive", json={**body, **patch}, headers=headers)

        assert asyncio.run(archive(token="m"*48)).status_code == 403
        assert asyncio.run(archive()).status_code == 409  # Historical foreground-only order.
        data["archivePending"] = True
        for bad in [dict(owner=uuid7()), dict(project_id=uuid7()), dict(sha256="a"*64),
                    dict(artifact_id=asset.artifact_id)]:
            assert asyncio.run(archive(**bad)).status_code == 409
        assert not writes
        assert asyncio.run(archive()).status_code == 409
    else:
        assert not writes
        assert read().is_error  # Commit reached Station, reply lost.
    assert len(puts) == 1
    store.content_path(asset).rename(tmp_path / "offline.mp4")
    if automatic:
        async def concurrent():
            return await asyncio.gather(archive(), asyncio.to_thread(read))
        receipt, result = asyncio.run(concurrent())
        assert receipt.status_code == 200
        assert receipt.json() == dict(task_id=task, project_id=project, sha256=digest, artifact_id=fixed)
        data.update(archivePending=False, fixedMediaId=fixed)
        monkeypatch.setattr(server.executor, "artifacts", ArtifactStore(tmp_path / "cold"))
        assert asyncio.run(archive()).status_code == 409
    else:
        result = read()
    assert not result.is_error, result.structured_content
    out = result.structured_content
    assert out["artifact_id"] == out["output_artifact_id"] == fixed
    assert out["media"] == dict(mime="video/mp4", size=len(raw), sha256=digest)
    assert json.loads(result.content[0].text) == out
    assert asset.artifact_id not in str(out) and "download_path" not in out
    assert read().structured_content == out
    prior = len(resolutions)
    dashboard_read(False)
    assert len(resolutions) == prior+7
    assert len(gets) == 2
    if regen or rife:
        stages[final+"_input_sha256"] = "d"*64
        assert read().is_error
        stages[final+"_input_sha256"] = "b"*64 if regen and rife else "a"*64
    denied = True
    assert read().is_error
    denied = False
    version["created_by"] = uuid7()
    assert read().is_error
    version["created_by"] = user
    version["source"]["project_id"] = uuid7()
    assert read().is_error
    assert len(writes) == 2 and writes[0] == writes[1]
    assert len(puts) == 1 and len(gets) == 2 and len(resolutions) == (13 if automatic else 12)
    if jimeng:
        assert len(downloads) == 1
