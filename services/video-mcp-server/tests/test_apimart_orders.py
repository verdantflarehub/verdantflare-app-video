"""Exercise both MCP entry points, native original handoff, and user recovery."""
import asyncio
import hashlib
import json
import shutil
import subprocess
import uuid

import httpx
import pytest
from starlette.datastructures import State

from app import server
from app.artifacts import ArtifactStore
from app.artifact_output import uuid7
from app.executor import VideoExecutor
from app.generation_orders import action
from app.native_orders import order_adapter
from app.providers.apimart import PIX, MUSE
from app.tasks import TaskStore


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="media tools required")
@pytest.mark.parametrize("model,fail_first", [(PIX, False), (MUSE, True), (PIX, "commit"), (MUSE, "put")])
def test_video_order(tmp_path, monkeypatch, model, fail_first):
    monkeypatch.setenv("APIMART_VIDEO_CHANNEL_URL", "https://channel.example")
    monkeypatch.setenv("APIMART_VIDEO_EXECUTION_TOKEN", "x"*40)
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_URL", "https://artifact.example")
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_TOKEN", "y"*40)
    actor = {"organization_id": "org", "user_id": "user"}
    for module in ("app.delivery", "app.providers.apimart_orders", "app.server"):
        monkeypatch.setattr(module + ".authorize", lambda *args, **kw: actor.copy())
    path = tmp_path / "fixture.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=1280x720:d=5:r=24",
                    "-c:v", "libx264", "-threads", "2", str(path)], check=True)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    version = dict(store_id=uuid7(), artifact_id=uuid7(), version_id=uuid7(), sha256=digest, size=len(raw),
                   mime="video/mp4", organization_id="org", created_by="user")
    receipt = dict(call_id=str(uuid.uuid4()), model=model, accepted=1, status="queued", collection="pending",
                   estimate_usd="1", rate_version="test", settlement_usd=None)
    seen = []

    def channel(req):
        seen.append((req.method, req.url.path))
        assert req.headers["X-Project-Id"] == "project"
        if req.url.path.endswith("/preflight") or req.url.path == "/v1/calls":
            assert not {"budget_limit", "price_ceiling"} & json.loads(req.content).keys()
        if req.url.path.endswith("/preflight"):
            return httpx.Response(200, json={"model": model, "reserved": False, "estimate_usd": "1"})
        if req.url.path == "/v1/calls":
            value = json.loads(req.content)
            receipt.update(task_id=value["task_id"])
            assert executor.tasks.get(value["task_id"]).order_id
        elif req.url.path.endswith("/result"):
            return httpx.Response(200, content=raw)
        elif req.url.path.endswith("/artifact-receipt"):
            assert json.loads(req.content)["artifact_version"] == version["version_id"]
        else:
            recovered = req.url.path.endswith("/recover")
            receipt.update(status="completed", sha256=digest, size=len(raw),
                           collection="failed" if fail_first is True and not recovered else "saved")
        return httpx.Response(200, json=receipt)

    uploaded, prepares, commits = [], [], []
    upload_id = uuid7()
    def artifact(req):
        assert req.url.host == "artifact.example"
        if req.url.path.endswith("/generation-originals"):
            body = json.loads(req.content)
            version["source"] = body["upload"]["source"]
            prepares.append(body["upload"]["write_id"])
            return httpx.Response(200, json={"upload_id": upload_id})
        if req.url.path.endswith("/content"):
            if req.method == "PUT":
                assert req.content == raw
                uploaded.append(digest)
                if fail_first == "put":
                    raise httpx.ReadTimeout("PUT response lost")
            return httpx.Response(200, content=raw)
        if "/uploads/" in req.url.path and req.method == "GET":
            return httpx.Response(200, json={"state": "committed" if commits else "prepared",
                "upload_id": upload_id, "version_id": version["version_id"], "artifact_id": version["artifact_id"]})
        if req.url.path.endswith("/commit"):
            commits.append(req.url.path)
            if fail_first == "commit" and len(commits) == 1:
                raise httpx.ReadTimeout("commit response lost")
        return httpx.Response(200, json=version)

    client = httpx.Client
    executor = VideoExecutor(ArtifactStore(tmp_path), TaskStore(tmp_path))
    monkeypatch.setattr(server, "executor", executor)
    monkeypatch.setattr(server.app, "state", State(dict(tasks=executor.tasks, artifacts=executor.artifacts,
                                                       ratings=server.app.state.ratings)))
    monkeypatch.setattr(server, "_is_task_nsfw", lambda _: False)
    monkeypatch.setattr(executor, "require_channel", lambda route, model: None)
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(artifact)))
    with client(transport=httpx.MockTransport(channel)) as connection:
        executor.apimart.client = connection
        req = dict(project_id="project", idempotency_key="once", prompt="sky", model=model, route="apimart",
                   references={}, duration_seconds=5, aspect_ratio="16:9", mode="text_to_video",
                   channel_account_id="account",
                   workflow_params={"generate_audio": False})
        preflight = server.video_preflight(**{k: v for k, v in req.items() if k != "idempotency_key"})
        assert not preflight.is_error, preflight.content
        assert preflight.structured_content["reserved"] is False
        result = server.video_create(**req)
        assert not result.is_error, result.content
        created = result.structured_content
        assert created["order"]["estimate_usd"] == "1" and created["order"]["rate_version"] == "test"
        assert created["order"]["settlement"]["amount"] is None
        tid = created["task_id"]
        replay = server.video_generate(**req).structured_content
        assert replay["order_id"] == created["order_id"] and replay["task_id"] == tid
        assert server.video_generate(**(req | {"prompt": "changed"})).is_error
        token = server.CALLER.set(actor)
        try:
            orders = server.video_list(project_id="project", view="orders").structured_content
            assert orders["total"] == 1 and orders["orders"][0]["order_id"] == created["order_id"]
        finally:
            server.CALLER.reset(token)
        assert server.video_cancel(tid).structured_content["cancellation"] == "unsupported"
        status = server.video_status(tid).structured_content
        cache = executor.tasks.root / f"{tid}.apimart.mp4"
        if fail_first:
            if fail_first is not True:
                cache.rename(cache.with_suffix(".offline"))
            assert status["order"]["collection"] == "failed"
            before = list(seen)
            server.video_status(tid)
            server.video_result(tid)
            assert seen == before
            adapter = order_adapter(executor, executor.tasks.get(tid))
            operation = uuid.uuid4().hex
            for _ in range(2):
                status = {"order": action(adapter, tid, "recover", operation)}
            assert sum(p.endswith("/recover") for _, p in seen) == int(fail_first is True)
            assert sum(p.endswith("/result") for _, p in seen) == 1
            assert len(prepares) == 1 and len(set(commits)) == 1
        assert status["order"]["delivery"] == "validated", status
        result = server.video_result(tid)
        assert not result.is_error, result.content
        fixed = "vfa1_" + version["version_id"]
        assert result.structured_content["artifact_id"] == fixed
        assert result.structured_content["media"]["sha256"] == digest
        assert result.structured_content["media"]["size"] == len(raw)
        assert result.structured_content["project_id"] == "project"
        assert "content_ref" not in result.structured_content and "download_path" not in result.structured_content
        # Losing the staging cache after archival must not cause a channel retry.
        if cache.exists():
            cache.rename(cache.with_suffix(".offline"))
        before = list(seen)
        def get(**extra):
            return asyncio.run(server.mcp.call_tool("video.result", dict(video_task_id=tid, **extra)))
        assert get().structured_content == result.structured_content
        poll = asyncio.run(server.mcp.call_tool("video.status", dict(task_id=tid)))
        assert poll.structured_content["order"]["delivery"] == "validated"
        assert json.loads(poll.content[0].text) == poll.structured_content
        assert "content_ref" not in poll.content[0].text and version["version_id"] not in poll.content[0].text
        assert get(original=True).is_error and get(original=False).is_error
        assert get(task_id="wrong").is_error
        for field, invalid in (("sha256", "b"*64), ("size", 1), ("organization_id", "other"),
                               ("source", {}), ("mime", "image/png"), ("version_id", uuid7())):
            old, version[field] = version[field], invalid
            assert get().is_error
            version[field] = old
        assert seen == before
        proof = server.video_result(tid, execution_proof_only=True)
        assert proof.structured_content["execution_proof"]["order_id"] == created["order_id"]
        assert uploaded == [digest] and seen.count(("POST", "/v1/calls")) == 1
        assert sum(p.endswith("/artifact-receipt") for _, p in seen) == 1
    executor.client.close()
    executor.higgsfield.client.close()
    executor.grok.download_client.close()


def test_lookup_denied_after_timeout_preserves_order(tmp_path, monkeypatch):
    from app.tasks import TaskConflict
    from app.providers.apimart import APIMartAdapter
    from app.providers.apimart_orders import APIMartOrders
    from types import SimpleNamespace
    from unittest.mock import Mock

    actor = dict(organization_id="org", user_id="user")
    monkeypatch.setattr("app.providers.apimart_orders.authorize", lambda *args: actor.copy())
    executor = SimpleNamespace(tasks=TaskStore(tmp_path), client=None, require_channel=Mock())
    orders = APIMartOrders(executor)
    fixed = "vfa1_" + uuid7()
    def resolve(project, kind, asset):
        return dict(artifact_id=asset, version="original", url="https://media.invalid/fixed")
    orders._inputs = Mock(return_value=({}, resolve))
    args = dict(project_id="project", idempotency_key="once", model=PIX, prompt="sky",
                references={"images": [dict(artifact_id=fixed)]}, mode="reference",
                duration_seconds=5, aspect_ratio="16:9", channel_account_id="account")
    receipt = dict(call_id=str(uuid.uuid4()), model=PIX, status="queued", accepted=1, collection="pending",
                   estimate_usd="0.25", rate_version="test", settlement_usd=None)
    calls = []
    def channel(req):
        calls.append(req.method)
        if req.method == "POST":
            body = json.loads(req.content)
            assert not {"price_ceiling", "budget_limit"} & body.keys()
            receipt["task_id"] = body["task_id"]
            raise httpx.ReadTimeout("lost")
        if len(calls) == 2:
            return httpx.Response(403)
        if len(calls) == 3:
            return httpx.Response(200, json=dict(receipt, status="failed", accepted=None))
        if len(calls) == 4:
            return httpx.Response(200, content=b'{"status":"rejected",' + json.dumps(receipt).encode()[1:])
        if len(calls) == 5:
            return httpx.Response(200, json={"model": PIX, "call_id": receipt["call_id"]})
        if len(calls) == 6:
            return httpx.Response(200, json=dict(receipt, status="completed", collection="saved"))
        return httpx.Response(200, json=receipt)

    with httpx.Client(transport=httpx.MockTransport(channel)) as client:
        executor.apimart = APIMartAdapter(client, orders=orders, env={
            "APIMART_VIDEO_CHANNEL_URL": "https://channel.invalid", "APIMART_VIDEO_EXECUTION_TOKEN": "x"*40})
        original = executor.apimart.create(**args)
        assert original.runtime_stage == "submission_unknown" and original.status == "queued"
        historical = dict(original.request, price_ceiling="1", budget_limit="1")
        digest = hashlib.sha256(json.dumps(historical, sort_keys=True, allow_nan=False).encode()).hexdigest()
        original = executor.tasks.update(original, request=historical, input_digest=digest)
        orders._inputs.side_effect = AssertionError("must not rebind media")
        assert executor.apimart.create(**args).video_task_id == original.video_task_id
        with pytest.raises(TaskConflict):
            executor.apimart.create(**dict(args, channel_account_id="other"))
        for _ in range(4):
            assert orders.status(original).runtime_stage == "submission_unknown"
        recovered = orders.status(original)
        assert recovered.runtime_task_id == receipt["call_id"]
        assert recovered.runtime_stage == "remote_pending"
        receipt.update(status="rejected", accepted=0)
        assert orders.status(recovered).runtime_stage == "remote_pending"
        assert calls == ["POST"] + ["GET"]*7
        orders._inputs.assert_called_once()
