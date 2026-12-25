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

            from app import film_archive
            task = "tela-20261225000000-0001"
            version = film_archive.uuid7()
            from app import tela_inputs, tela_project
            bind=Mock()
            monkeypatch.setattr(tela_project,"bind",bind)
            fixed = {"first": "vfa1_" + version}
            native = {"first": "art_cache"}
            resolve = Mock(return_value=native)
            monkeypatch.setattr(tela_inputs, "resolve", resolve)
            rpc["params"]["arguments"]["arguments"] = fixed
            response = await client.post("/mcp", json=rpc)
            assert response.json()["result"]["structuredContent"]["task_id"] == "abc"
            assert post.call_args.kwargs["json"]["fixed_inputs"] == fixed
            assert post.call_args.kwargs["json"]["arguments"]["first"] == native["first"]
            resolve.side_effect=lambda *a, **kw: kw["resolved_versions"].append({"version_id": version})
            rpc["params"] = {"name": "video.tela.revalidate", "arguments": {
                "project_id": "prj", "task_id": task, "fixed_inputs": fixed, "admitted": native, "restore": False}}
            response = await client.post("/mcp", json=rpc)
            assert response.json()["result"]["structuredContent"] == dict(project_id="prj", task_id=task, **fixed)
            assert resolve.call_args.kwargs == dict(admitted=native, restore=False, resolved_versions=[{"version_id": version}])
            assert bind.call_args.kwargs == dict(check_only=True)
            assert resolve.call_args.args[1]["user_id"] == "user"
            assert resolve.call_args.args[1]["organization_id"] == "org"
            resolve.side_effect = PermissionError("revoked")
            response = await client.post("/mcp", json=rpc)
            assert response.json()["result"]["isError"]
            output = dict(project_id="prj", task_id=task, artifact_id="native",
                          output_artifact_id="native", output_sha256="a" * 64)
            post.return_value = httpx.Response(200, json=output, request=httpx.Request("POST", "http://test"))
            archive = Mock(return_value={"media": {"version_id": version}, "sha256": "a" * 64})
            monkeypatch.setattr(film_archive, "archive", archive)
            rpc["params"] = {"name": "video.tela.archive", "arguments": {
                "project_id": "prj", "task_id": task, "idempotency_key": "test"}}
            response = await client.post("/mcp", json=rpc)
            receipt = response.json()["result"]["structuredContent"]
            assert receipt == dict(project_id="prj", task_id=task, artifact_id="vfa1_" + version, sha256="a" * 64)
            assert bind.call_args.args[-2] == "output"
            assert archive.call_args.kwargs == {"tela": True}
            assert post.call_args.args[0].endswith("/internal/video/output")
            assert post.call_args.kwargs["json"] == dict(task_id=task, idempotency_key="test")
            post.return_value = httpx.Response(200, json=dict(output, project_id="other"),
                                               request=httpx.Request("POST", "http://test"))
            response = await client.post("/mcp", json=rpc)
            assert response.json()["result"]["isError"]
            archive.assert_called_once()

    asyncio.run(run())


def test_tela_status_and_list_forwarding(monkeypatch, tmp_path):
    monkeypatch.setenv("TELA_OPERATOR_MCP_URL", "http://tela-control:8080/mcp")
    monkeypatch.setenv("VIDEO_ARTIFACT_ROOT", str(tmp_path))
    from app import operator_forward, server

    seen_requests: list[tuple[str, str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((request.method, str(request.url), dict(request.headers)))
        if request.url.path == "/mcp":
            body = request.read().decode("utf-8")
            assert "tela.status" in body
            assert "tela-20261223134529-0029" in body
            return httpx.Response(200, json={
                "jsonrpc": "2.0",
                "id": 1,
                "result": {
                    "structuredContent": {
                        "task_id": "tela-20261223134529-0029",
                        "project_id": "prj-dance",
                        "status": "succeeded",
                        "output_artifact_id": "art_75eea04d9f32041f9be200f62dbd68af",
                    },
                    "isError": False,
                },
            })
        if request.url.path == "/api/v1/tasks":
            assert request.url.params.get("project_id") == "prj-dance"
            assert request.headers.get("x-project-id") == "prj-dance"
            return httpx.Response(200, json={
                "items": [
                    {
                        "taskId": "tela-20261223134529-0029",
                        "projectId": "prj-dance",
                        "tool": "tela.render",
                        "source": "mcp",
                        "status": "succeeded",
                        "stage": "done",
                        "outputArtifactId": "art_75eea04d9f32041f9be200f62dbd68af",
                        "createdAt": "2026-12-23T13:45:29Z",
                        "updatedAt": "2026-12-23T13:47:59Z",
                    },
                    {
                        "taskId": "tela-hidden",
                        "projectId": "prj-dance",
                        "status": "succeeded",
                        "hidden": True,
                    },
                ],
            })
        return httpx.Response(404)

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    operator_forward.set_client(mock_client)
    token = server.CALLER.set({"user_id": "u1", "organization_id": "org-1"})
    try:
        st = server.video_status(task_id="tela-20261223134529-0029").structured_content
        assert st["task_id"] == "tela-20261223134529-0029"
        assert st["project_id"] == "prj-dance"
        assert st["operator_app_id"] == "tela"
        assert st["tela_task_path"] == "#/apps/tela/tasks/tela-20261223134529-0029"

        listed = server.video_list(project_id="prj-dance", view="tasks").structured_content
        tela_rows = [row for row in listed["tasks"] if row["task_id"] == "tela-20261223134529-0029"]
        assert len(tela_rows) == 1
        assert tela_rows[0]["service"] == "tela"
        assert tela_rows[0]["artifact_id"] is None
        assert st["status"] == tela_rows[0]["status"] == "unavailable"
        assert "output_artifact_id" not in st
        assert tela_rows[0]["tela_task_path"] == "#/apps/tela/tasks/tela-20261223134529-0029"
        assert all(row["task_id"] != "tela-hidden" for row in listed["tasks"])

        fixed = "vfa1_019abcd0-0000-7000-8000-000000000001"
        shaped = operator_forward._shape(200, {"result": {"structuredContent": {
            "task_id": st["task_id"], "status": "succeeded", "output_artifact_id": fixed,
            "stage_outputs": {"output": "native"}, "download_path": "/private"}}},
            canonical_tool="tela.status", app_id="tela", alias=False)
        assert shaped["artifact_id"] == fixed
        assert "stage_outputs" not in shaped and "download_path" not in shaped

        # Orders view stays separate and does not fabricate duplicate orders for Tela samples.
        orders = server.video_list(project_id="prj-dance", view="orders").structured_content
        assert all(o.get("task_id") != "tela-20261223134529-0029" for o in orders["orders"])
    finally:
        server.CALLER.reset(token)
        operator_forward.set_client(None)
        mock_client.close()
