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
            return httpx.Response(200, json={"unit": "USD", "amount": "0.05"})
        assert req.url.host == "project.invalid" and req.url.port == 8443
        assert req.headers["X-User-Id"] == "user"
        assert req.headers["X-Organization-Id"] == "org"
        assert req.method == "POST"
        args = json.loads(req.content)
        if req.url.path == "/internal/v1/project/open":
            return httpx.Response(200, json={})
        assert req.url.path == "/internal/v1/project/budget_access"
        write = args.get("require_write", False)
        assert args == ({"project_id": "p", "require_write": True} if write else {"project_id": "p"})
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
    assert paths == [ACCESS, ACCESS, "/v1/budget"]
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
