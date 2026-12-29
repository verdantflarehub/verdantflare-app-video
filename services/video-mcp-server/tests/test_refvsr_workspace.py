from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from app import refvsr_workspace as ws, server


@pytest.fixture
def scope(monkeypatch):
    monkeypatch.setenv("REFVSR_SUBMIT_TOKEN", "r"*40)
    monkeypatch.setenv("VIDEO_MCP_BEARER_TOKEN", "v"*40)
    monkeypatch.setattr(ws, "authorize", Mock())
    token = ws.CALLER.set(dict(user_id="me", organization_id="org", refvsr_bridge=True))
    yield
    ws.CALLER.reset(token)


def row(user="me", project="p", backend="video-refvsr"):
    return SimpleNamespace(video_task_id="video_task_"+"1"*32, service="sr", project_id=project,
        authority=dict(user_id=user, organization_id="org"), request=dict(backend=backend),
        status="succeeded", idempotency_key="test", created_at="now", runtime_stage="", provider_state={"fixed_inputs":{"source":"fixed"}})


def test_scope(scope, monkeypatch):
    exe = Mock()
    exe.tasks.list_tasks.return_value = [row(), row("other"), row(project="x"), row(backend="seedvr2")], 4
    assert len(ws.dispatch(exe, lambda r: False, "tasks", "p", {})["items"]) == 1
    monkeypatch.setattr(ws.sr_fixed, "checked_task", Mock(return_value=row(project="x")))
    for action in ("result", "cancel", "preview", "status"):
        with pytest.raises(PermissionError):
            ws.dispatch(exe, None, action, "p", dict(task_id=row().video_task_id))
    assert not exe.processing.mock_calls


def test_confirmation_scope_and_retry(scope, monkeypatch):
    generate = Mock(return_value=row())
    monkeypatch.setattr(ws.sr_fixed, "generate", generate)
    monkeypatch.setattr(ws.sr_fixed, "preflight", Mock(return_value=dict(parameters={})))
    exe = Mock()
    def call(action, project, data):
        return ws.dispatch(exe, lambda r: False, action, project, data)
    data = dict(source_artifact_id="fixed", idempotency_key="k"*32)
    data.update(call("preflight", "p", data))
    data.pop("parameters")
    for project, extra in [("p",dict(seed=1)), ("x",{}), ("p",dict(idempotency_key="a"*32))]:
        with pytest.raises(PermissionError):
            call("submit", project, {**data, **extra})
    generate.assert_not_called()
    assert call("submit", "p", data) == call("submit", "p", data)
    assert generate.call_args_list[0] == generate.call_args_list[1]
    with pytest.raises(ValueError):
        call("preflight", "p", dict(data, backend="seedvr2"))


def test_credential_is_private(scope):
    app = Starlette()
    app.add_middleware(server.BearerAuthMiddleware)
    client = TestClient(app, headers={"Authorization":"Bearer "+"r"*40})
    for rpc in ([], {"method":"tools/list"}, {"method":"tools/call","params":{"name":"video.sr"}}):
        assert client.post("/mcp", json=rpc).status_code == 403
    assert client.get("/api/tasks").status_code == 403
    ws.CALLER.set(dict(user_id="me", organization_id="org"))
    with pytest.raises(PermissionError):
        ws.dispatch(None, None, "projects", "", {})

@pytest.mark.anyio
async def test_private_mcp_roundtrip(scope, monkeypatch):
    monkeypatch.setattr(ws, "projects", lambda client, actor: {"items":[{"name":"p"}]})
    assert "video.refvsr.workspace" not in {t.name for t in await server.mcp.list_tools()}
    result = await server.mcp.call_tool("video.refvsr.workspace", dict(action="projects",project_id="",payload={}))
    assert result.structured_content == {"items":[{"name":"p"}]}


def test_receipt_roles(scope, monkeypatch):
    from app import film_archive
    r=row()
    r.artifact_id="movie"
    r.media=dict(preview_artifact_id="comparison",output_sha256="a"*64,preview_sha256="b"*64)
    monkeypatch.setattr(ws.sr_fixed,"checked_task",lambda *args:r)
    monkeypatch.setattr(film_archive,"h3_receipt",lambda *args:dict(
        owner="me",version_id="movie",native="movie",sha256="a"*64))
    assert ws.media_receipt(Mock(),None,r.video_task_id,"output")["sha256"]=="a"*64
    with pytest.raises(PermissionError):
        ws.media_receipt(Mock(),None,r.video_task_id,"preview")


def test_control_assets_and_identity(scope,monkeypatch):
    from app import refvsr_control as control
    import json, hashlib
    for k,v in [(control.TOKEN,"s"*40),("ORGANIZATION_ID","org"),("STATION_ID","station"),("INSTALLATION_ID","i")]:
        monkeypatch.setenv(k,v)
    client=TestClient(control.app)
    assert client.get("/studio/assets/index.html").status_code==403
    client.headers.update({"Authorization":"Bearer "+"s"*40})
    assert client.get("/api/v1/projects").status_code==403
    index=client.get("/studio/asset-index.json").content
    assert json.loads(control.DECLARATION)["dashboard"]["artifactDigest"]=="sha256:"+hashlib.sha256(index).hexdigest()
    for path,digest in json.loads(index)["files"].items():
        asset=client.get("/studio/assets/"+path)
        assert asset.status_code==200 and hashlib.sha256(asset.content).hexdigest()==digest
