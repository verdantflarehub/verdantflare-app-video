import asyncio
import json
from unittest.mock import Mock, patch

from app import server
from app.budget import LIMITS


def query(tool, **args):
    return asyncio.run(server.mcp.call_tool("video.budget", {"tool": tool, "arguments": args})).structured_content


def test_quote_no_submission_or_upload():
    executor = Mock()
    executor.higgsfield.normalize.return_value = ({"model": "seedance_2_5"}, "digest")
    executor.higgsfield.quote.return_value = {"credits": 3}
    executor.fal.preflight.return_value = {"pricing": {"estimate": {"unit": "USD", "amount": "0.25"}}}
    executor.apimart.orders.preflight.return_value = {"estimate_usd": None}
    with patch.object(server, "executor", executor), patch.object(server, "authorize", return_value={"organization_id": "org"}):
        args = dict(prompt="private", project_id="p", duration_seconds=5)
        quote = query("video.create", route="higgsfield", **args)
        assert quote["items"] == [{"source": "higgsfield", "unit": "credits", "amount": "3"}]
        assert quote["status"] == "estimated" and "private" not in json.dumps(quote)
        assert query("video.generate", route="fal", model="test", aspect_ratio="16:9", references={}, **args)["items"][0]["amount"] == "0.25"
        unknown = query("video.create", route="apimart", channel_account_id="acct", **args)
        assert unknown["status"] == "unknown" and unknown["items"][0]["amount"] is None
        assert "acct" not in json.dumps(unknown)
        media = query("video.create", route="higgsfield", references={"images": [{"artifact_id": "test"}]}, **args)
        assert media["status"] == "unknown"
        executor.higgsfield.quote.assert_called_once()
        executor.generate.assert_not_called()
        executor.tasks.create.assert_not_called()
        executor.client.put.assert_not_called()


def test_discovery_and_legacy_fields():
    for entry in server.VIDEO_TOOLS_SCHEMA:
        assert not set(LIMITS).intersection(entry["inputSchema"].get("properties", {}))
    tools = asyncio.run(server.mcp.list_tools())
    assert "video.budget" in {tool.name for tool in tools}
    for tool in tools:
        assert not set(LIMITS).intersection(tool.input_schema.get("properties", {}))
    for key in LIMITS:
        reply = asyncio.run(server.mcp.call_tool("video.create", {key: None}))
        assert reply.is_error and reply.structured_content["error"]["field"] == key
        assert query("video.create", **{key: "1"})["error"]["field"] == key


def test_free_and_rejections():
    assert query("video.capabilities")["status"] == "free"
    assert query("video.budget")["error"]["code"] == "tool_not_found"
    assert query("image.create")["error"]["code"] == "tool_not_found"
    assert query("video.generate")["error"]["code"] == "invalid_argument"
    with patch.object(server, "authorize", side_effect=ValueError("private")):
        assert query("video.create", project_id="p", prompt="secret") == {"error": {"code": "project_access_denied"}}


def test_shared_channel_rates():
    executor = Mock()
    executor.google.normalize.return_value = (dict(prompt="secret"), "digest")
    executor.grok.normalize.return_value = (dict(model="grok-imagine-video"), "digest")
    executor.grok.budget.return_value = dict(unit="USD", amount=None, reason="rate_unknown")
    with patch.object(server, "executor", executor), patch.object(server, "authorize", return_value={"organization_id": "org"}):
        args = dict(prompt="secret", project_id="p", duration_seconds=5)
        assert query("video.create", route="grok", **args)["reason"] == "rate_unknown"
        executor.grok.preflight.assert_not_called()
        price = dict(unit="USD", complete=False, amount=None, known_amount="0.051")
        executor.google.preflight.return_value = dict(quote=price)
        result = query("video.create", route="google", **args)
        assert result["status"] == "partial"
        assert [item["amount"] for item in result["items"]] == ["0.051", None]
        assert "secret" not in str(executor.google.preflight.call_args)
        price.update(reason_code="price_table_expired")
        result = query("video.create", route="google", **args)
        assert result["status"] == "unknown" and result["reason"] == "price_table_expired"
        assert result["items"][0]["amount"] is None
        executor.generate.assert_not_called()
