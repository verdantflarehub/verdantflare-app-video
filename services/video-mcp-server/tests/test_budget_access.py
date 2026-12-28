import asyncio
import json
from unittest.mock import Mock

import httpx
import pytest

from app import delivery, server
from app.providers.grok import GrokVideoAdapter


@pytest.fixture
def project(monkeypatch):
    paths = []
    actor = {"user_id": "user", "organization_id": "org"}
    token = delivery.CALLER.set(actor)
    monkeypatch.setenv("VIDEO_PROJECT_SERVICE_URL", "https://project.invalid:8443")
    monkeypatch.setenv("VIDEO_PROJECT_SERVICE_TOKEN", "test")
    monkeypatch.setenv("VIDEO_GROK_CHANNEL_URL", "https://grok.invalid")
    monkeypatch.setenv("VIDEO_GROK_CHANNEL_TOKEN", "x" * 32)
    executor = Mock()
    executor.grok = GrokVideoAdapter(executor)
    monkeypatch.setattr(server, "executor", executor)
    faults = {}

    def handle(req):
        paths.append(req.url.path)
        if req.url.host == "grok.invalid":
            assert req.url.path == "/v1/budget"
            assert req.headers["X-Organization-Id"] == "org"
            body = json.loads(req.content)
            spec = dict(duration_seconds=5, resolution="720p", mode="text_to_video",
                        reference_count=0, aspect_ratio="16:9")
            identity = dict(operation="video.generate", model_id=executor.grok.model)
            if body == dict(action="list", operation="video.generate"):
                model = dict(identity, unit="USD", **{k: [v] for k, v in spec.items()})
                return httpx.Response(200, json=dict(source="grok", models=[model]))
            assert body == dict(identity, action="quote", count=1, spec=spec)
            return httpx.Response(200, json=dict(identity, source="grok", count=1, status="estimated",
                                                 unit="USD", amount="0.05", reason=None))
        assert req.url.host == "project.invalid" and req.url.port == 8443
        assert req.headers["X-User-Id"] == "user"
        assert req.headers["X-Organization-Id"] == "org"
        assert req.method == "POST"
        args = json.loads(req.content)
        if req.url.path == "/internal/v1/project/open":
            return httpx.Response(200, json={})
        assert req.url.path == "/internal/v1/project/budget_access"
        write = args.get("require_write", False)
        expected = {"project_id": faults.get("project_id", "p")}
        if write:
            expected["require_write"] = True
        if "revision_id" in faults:
            expected["revision_id"] = faults["revision_id"]
        assert args == expected
        faults.setdefault("writes", []).append(write)
        status = faults.get("status", 200)
        quote = dict(tool="project.open", status="free", reason=None, items=[], points=None,
                     estimated_at="2026-12-27T00:00:00Z",
                     basis=dict(count=1, operation="open", require_write=write))
        quote.update(faults.get("quote", {}))
        return httpx.Response(status, headers={"X-Request-Id": req.headers["X-Request-Id"],
                                              "Content-Type": "application/json", **faults.get("headers", {})},
                              content=faults.get("body", json.dumps(quote)))

    try:
        with httpx.Client(transport=httpx.MockTransport(handle)) as client:
            executor.client = client
            yield paths, faults
    finally:
        executor.grok.download_client.close()
        delivery.CALLER.reset(token)


def query(tool, **args):
    return asyncio.run(server.mcp.call_tool("video.budget", {
        "tool": tool, "arguments": {"project_id": "p", **args}})).structured_content


ACCESS = "/internal/v1/project/budget_access"


def test_quote_and_nested_provider_use_only_access_probe(project):
    paths, faults = project
    result = query("video.create", prompt="test", route="grok")
    assert result["items"] == [{"source": "grok", "unit": "USD", "amount": "0.05"}]
    assert paths == [ACCESS, ACCESS, "/v1/budget", "/v1/budget"]
    assert faults["writes"] == [True, True]
    assert query("video.preflight", prompt="test", route="grok")["status"] == "free"
    assert query("video.status", idempotency_key="test")["status"] == "free"
    assert faults["writes"][-2:] == [False, False]
    delivery.authorize(server.executor.client, "p")
    assert paths[-1] == "/internal/v1/project/open"
    server.executor.tasks.create.assert_not_called()
    server.executor.generate.assert_not_called()


@pytest.mark.parametrize("fault,code", [
    ({"status": 403}, "project_access_denied"),
    ({"status": 409}, "project_not_ready"),
    ({"status": 503}, "project_unavailable"),
    ({"status": 302, "headers": {"Location": "https://project.invalid:8443/internal/v1/project/open"}}, "project_unavailable"),
    ({"headers": {"X-Request-Id": "other"}}, "project_unavailable"),
    ({"headers": {"Content-Type": "text/plain"}}, "project_unavailable"),
    ({"quote": {"basis": {"count": 1, "operation": "open", "require_write": False}}}, "project_unavailable"),
    ({"quote": {"tool": "project.write"}}, "project_unavailable"),
    ({"quote": {"points": "1"}}, "project_unavailable"),
    ({"quote": {"status": "estimated"}}, "project_unavailable"),
    ({"body": "{"}, "project_unavailable"),
    ({"body": " " * 65537}, "project_unavailable"),
])
def test_no_fallback_to_open_or_provider(project, fault, code):
    paths, faults = project
    faults.update(fault)
    result = query("video.create", prompt="test", route="grok")
    assert result["error"]["code"] == code
    assert paths == [ACCESS]


def test_fixed_shot_budget_permissions_and_locators(project):
    from app.artifact_output import uuid7

    paths, faults = project
    pid, revision, fixed = uuid7(), uuid7(), "vfa1_" + uuid7()
    task = "vec-20261228075351-0371"
    faults.update(project_id=pid, revision_id=revision)
    candidate = dict(project_id=pid, expected_revision_id=revision, task_id=task,
                     expected_sha256="a" * 64, direction="promo")
    tool = "video.archive_candidate"
    for args in (candidate, dict(candidate, operation_id=uuid7())):
        assert query(tool, **args)["status"] == "free"
    for code in (403, 404):
        faults["status"] = code
        assert query(tool, **candidate)["error"]["code"] == "project_access_denied"
    assert faults["writes"] == [True] * 4
    faults.pop("status")
    faults.pop("revision_id")
    frame = dict(project_id=pid, artifact_id=fixed, source_sha256="b" * 64, route="h3-singularity",
                 model="minimax-h3-ref2va", quality_profile="du-0", aspect_ratio="9:16", duration_seconds=8)
    result = dict(project_id=pid, task_id=task, artifact_id=fixed)
    for name, args in (("video.prepare_first_frame", frame), ("video.inspect_result", result)):
        quote = query(name, **args)
        assert quote["status"] == "free" and fixed not in json.dumps(quote)
    assert faults["writes"][-2:] == [True, False]
    for name, args, key in (
        (tool, candidate, "operation_id"), (tool, candidate, "expected_revision_id"),
        (tool, candidate, "expected_sha256"), (tool, candidate, "task_id"),
        ("video.prepare_first_frame", frame, "artifact_id"), ("video.prepare_first_frame", frame, "source_sha256"),
        ("video.inspect_result", result, "task_id"), ("video.inspect_result", result, "artifact_id"),
    ):
        err = query(name, **{**args, key: "bad"})["error"]
        # Media locators are rejected by the outer privacy check before dispatch.
        field = "parameters" if key == "artifact_id" else key
        assert err == {"code": "invalid_argument", "field": "arguments." + field}
    assert paths == [ACCESS] * 6
