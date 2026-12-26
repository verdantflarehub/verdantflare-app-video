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
def test_h3_result_resumes_original_and_rechecks_scope(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_URL", "https://station.invalid")
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_TOKEN", "x"*40)
    task = "vec-20261226000000-0001"
    project, org, user = uuid7(), uuid7(), uuid7()
    actor = dict(user_id=user, organization_id=org)
    raw = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
        "color=blue:s=128x72:d=1:r=24", "-c:v", "libx264", "-threads", "1",
        "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "pipe:1"])
    digest = hashlib.sha256(raw).hexdigest()
    store = ArtifactStore(tmp_path)
    asset = store.create_from_chunks(project_id=project, operation="videoh3.generation",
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
    data["archiveOnResult"] = True
    data["params"]["postprocess"] = {"rife": True}
    assert read().is_error
    data["params"]["postprocess"] = {}
    assert not writes
    assert read().is_error  # Commit reached Station, reply lost.
    assert len(puts) == 1
    store.content_path(asset).rename(tmp_path / "offline.mp4")
    result = read()
    assert not result.is_error, result.structured_content
    out = result.structured_content
    assert out["artifact_id"] == out["output_artifact_id"] == fixed
    assert out["media"] == dict(mime="video/mp4", size=len(raw), sha256=digest)
    assert json.loads(result.content[0].text) == out
    assert asset.artifact_id not in str(out) and "download_path" not in out
    assert read().structured_content == out
    denied = True
    assert read().is_error
    denied = False
    version["source"]["project_id"] = uuid7()
    assert read().is_error
    assert len(writes) == 2 and writes[0] == writes[1]
    assert len(puts) == len(gets) == 1 and len(resolutions) == 4
