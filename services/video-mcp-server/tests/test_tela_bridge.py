import asyncio
from unittest.mock import Mock

import httpx


def test_tela_transport(monkeypatch, tmp_path):
    monkeypatch.setenv("TELA_SUBMIT_TOKEN", "submit")
    monkeypatch.setenv("TELA_CALLBACK_TOKEN", "callback")
    monkeypatch.setenv("VIDEO_ARTIFACT_ROOT", str(tmp_path))
    from app import server
    actor = {"user_id": "user", "organization_id": "org"}
    authorize = Mock(side_effect=lambda *_: server.CALLER.get())
    monkeypatch.setattr(server, "authorize", authorize)
    post = Mock(return_value=httpx.Response(200, json={"status": 200, "task_id": "abc"},
                                           request=httpx.Request("POST", "http://test")))
    monkeypatch.setattr(server.httpx, "post", post)

    async def run():
        headers = {"Authorization": "Bearer submit", "Accept": "application/json, text/event-stream",
                   "X-User-Id": actor["user_id"], "X-Organization-Id": actor["organization_id"]}
        rpc = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": "video.tela.render", "arguments": {
                   "project_id": "prj", "arguments": {}, "idempotency_key": "test"}}}
        async with server.mcp.session_manager.run(), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server.app), base_url="http://localhost:8000",
                headers=headers) as client:
            for bad in ([rpc], {**rpc, "method": "tools/list"}, {**rpc, "params": {"name": "other"}}):
                assert (await client.post("/mcp", json=bad)).status_code == 403
            response = await client.post("/mcp", json=rpc)
            assert response.json()["result"]["structuredContent"]["task_id"] == "abc", response.text
            authorize.assert_called_once_with(server.executor.client, "prj")
            assert post.call_args.kwargs["headers"]["X-User-Id"] == "user"
            assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer callback"

    asyncio.run(run())
