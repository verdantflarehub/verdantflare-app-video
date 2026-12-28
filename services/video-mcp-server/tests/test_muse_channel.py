"""Unpriced personal Muse must never fall through to another provider."""
import asyncio
import json
from unittest.mock import Mock, patch

import pytest

from app import muse, server


def call(name, args):
    return asyncio.run(server.mcp.call_tool(name, args))


@pytest.mark.parametrize("selector", [
    {"route": "muse"},
    {"model": "muse-video-2"},
    {"route": "muse", "model": "muse-video-2"},
    {"model": "Muse Video 2"},
])
def test_unpriced_and_closed(selector):
    args = dict(project_id="project", prompt="private text", **selector)
    target = "video.create"
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(server, "executor") as provider,
          patch.object(server, "_forward_h3_generation") as submit):
        quote = call("video.budget", {"tool": target, "arguments": args}).structured_content
        assert quote["basis"]["route"] == "muse"
        assert quote["status"] == "unknown" and quote["points"] is None
        assert quote["items"] == [dict(source="muse", amount=None, unit=None)]
        assert "private text" not in json.dumps(quote)
        for tool in ("video.create", "video.generate", "video.preflight"):
            request = dict(args)
            request.update(duration_seconds=5)
            reply = call(tool, request)
            assert reply.is_error and reply.structured_content == muse.unavailable()
        assert not provider.mock_calls
        submit.assert_not_called()


def test_no_quote_on_denied_project_or_legacy_limit():
    args = dict(project_id="p", prompt="p", route="muse")
    with patch.object(server, "authorize", side_effect=ValueError("denied")):
        def code(a):
            return call("video.budget", {"tool": "video.create", "arguments": a}).structured_content["error"]["code"]
        assert code(args) == "project_access_denied"
        assert code(dict(args, budget_limit=0)) == "unsupported_parameter"


def test_order_adapter_rejects_wrong_domain_and_route():
    orders = Mock(media="image")
    args = dict(task="t", key="k", account="a", operation="generate",
                model="muse-video-2", parameters={"route": "muse", "model": "muse-video-2"})
    with pytest.raises(ValueError, match="wrong_domain"):
        muse.submit_intent(orders, **args)
    orders.media = "video"
    args["parameters"]["route"] = "apimart"
    with pytest.raises(ValueError, match="wrong_channel"):
        muse.submit_intent(orders, **args)
    args["parameters"]["route"] = "muse"
    with pytest.raises(ValueError, match="unsupported_parameter"):
        muse.submit_intent(orders, **dict(args, parameters=dict(args["parameters"], approved=True)))
    args["model"] = args["parameters"]["model"] = "muse-image-2"
    with pytest.raises(ValueError, match="wrong_model"):
        muse.submit_intent(orders, **args)
    orders.submit.assert_not_called()

def test_ext_requires_explicit_apimart_and_preserves_its_pricing():
    assert not muse.selected("apimart", "muse-video-2-ext")
    assert muse.selected(None, "muse-video-2-ext")
    assert muse.selected("muse", "muse-video-2-ext")
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(server, "executor") as provider):
        provider.runtime_route = "apimart"
        args = dict(project_id="p", prompt="private", model="muse-video-2-ext", channel_account_id="a")
        def price(a):
            return call("video.budget", {"tool": "video.create", "arguments": a}).structured_content
        assert price(args)["error"]["field"] == "arguments.route"
        assert price(dict(args, route="muse"))["error"]["field"] == "arguments.route"
        provider.apimart.orders.preflight.assert_not_called()
        provider.apimart.orders.preflight.return_value = {"estimate_usd": "0.50"}
        assert price(dict(args, route="apimart"))["items"][0]["source"] == "apimart"
        provider.apimart.orders.preflight.assert_called_once()


@pytest.mark.parametrize("field", [
    "budget_limit", "budget_unit", "price_ceiling", "budget_per_call", "total_budget",
    "points", "platform_points", "budget", "approval", "approved", "approval_id",
    "quote_id", "budget_approved",
])
def test_no_pricing_controls_reach_private_orders(field):
    orders = Mock(media="video")
    model = "muse-video-2"
    parameters = {"route": "muse", "model": model, field: None}
    with pytest.raises(ValueError, match="unsupported_parameter"):
        muse.submit_intent(orders, task="t", key="k", account="a", model=model,
                           operation="generate", parameters=parameters)
    orders.submit.assert_not_called()
