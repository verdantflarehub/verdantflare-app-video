import asyncio
import json
from unittest.mock import Mock, patch

from app import server
from app.budget import LIMITS


def query(tool, **args):
    return asyncio.run(server.mcp.call_tool("video.budget", {"tool": tool, "arguments": args})).structured_content


def test_quote_no_submission_or_upload():
    executor = Mock()
    executor.higgsfield.budget_spec.return_value = ({"model": "seedance_2_5"}, "digest")
    executor.higgsfield.quote.side_effect = [dict(unit="credits", amount="3"), None]
    executor.fal.budget.return_value = {"unit": "USD", "amount": "0.25"}
    executor.apimart.budget.return_value = None
    with patch.object(server, "executor", executor), patch.object(server, "authorize", return_value={"organization_id": "org"}):
        args = dict(prompt="private", project_id="p", duration_seconds=5)
        quote = query("video.create", route="higgsfield", **args)
        assert quote["items"] == [{"source": "higgsfield", "unit": "credits", "amount": "3"}]
        assert quote["status"] == "estimated" and "private" not in json.dumps(quote)
        assert query("video.generate", route="fal", model="test", aspect_ratio="16:9", references={}, **args)["items"][0]["amount"] == "0.25"
        unknown = query("video.create", route="apimart", channel_account_id="acct", **args)
        assert unknown["status"] == "unknown" and unknown["items"][0]["amount"] is None
        assert "acct" not in json.dumps(unknown)
        ref = dict(artifact_id="vfa1_01234567-89ab-7def-8123-456789abcdef", purpose="subject")
        media = query("video.create", route="higgsfield", references={"images": [ref]}, **args)
        assert media["status"] == "unknown"
        assert executor.higgsfield.quote.call_count == 2
        executor.generate.assert_not_called()
        executor.tasks.create.assert_not_called()
        executor.client.put.assert_not_called()


def test_route_specific_fields_fail_before_channel_lookup():
    executor = Mock()
    shared = dict(project_id="p", prompt="private", duration_seconds=5, model="test", aspect_ratio="16:9", references={})
    guides = [{"image_index": 0, "frame_index": 0}]
    with patch.object(server, "executor", executor), patch.object(server, "authorize", return_value={"organization_id": "org"}):
        for route, field, value in (
            ("google", "upscale", "1080p"),
            ("google-flow", "image_guidance", "reference"),
            ("grok", "audio_guidance", "timeline"),
            ("fal", "workflow_params", {}),
            ("fal", "channel_account_id", "not-a-uuid"),
            ("google-flow", "channel_account_id", "account:1"),
            ("apimart", "channel_account_id", "account/1"),
            ("jimeng", "image_guides", guides),
            ("apimart", "image_guides", guides),
            ("higgsfield", "channel_account_id", "private"),
            ("comfyui", "channel_account_id", "private"),
        ):
            for tool in ("video.create", "video.generate"):
                result = query(tool, route=route, **shared, **{field: value})
                assert result == {"error": {"code": "invalid_argument", "field": "arguments." + field}}, (route, result)
        assert executor.mock_calls == []


def test_account_format_checked_locally_and_removed_before_pricing():
    executor = Mock()
    executor.google_flow.budget_spec.return_value = {"model": "veo-lite"}
    with patch.object(server, "executor", executor), patch.object(server, "authorize", return_value={"organization_id": "org"}):
        for route, model, account, reader in (
            ("fal", "minimax-h3-ref2va", "01912345-6789-7abc-8111-123456789abc", executor.fal.budget),
            ("google-flow", "veo-lite", "private.flow-1", executor.google_flow.budget_spec),
            ("apimart", "pixverse-v7", "private:1", executor.apimart.budget),
        ):
            for tool in ("video.create", "video.generate"):
                args = dict(route=route, project_id="p", prompt="test", duration_seconds=5,
                            model=model, aspect_ratio="16:9", references={})
                baseline = query(tool, **args)
                result = query(tool, channel_account_id=account, **args)
                assert "error" not in result and account not in json.dumps(result)
                assert result["items"] == baseline["items"]
                assert account not in repr(executor.mock_calls)
            assert reader.call_count == 4


def test_higgsfield_frame_quote_never_resolves_media():
    import httpx
    from app.providers.higgsfield import HiggsfieldAdapter
    executor = Mock()
    adapter = executor.higgsfield = HiggsfieldAdapter(executor)
    adapter.client.close()
    adapter.client = Mock()
    adapter.enabled, adapter.binding, adapter.organization = True, "team", "org"
    adapter.members = frozenset()
    adapter.url, adapter.token = "https://gateway.invalid", "x" * 32
    model = "minimax_h3"
    spec = dict(mode="first_last_frame_to_video", resolution="2K", aspect_ratio="16:9",
                duration_seconds=5, first_frame=True, last_frame=True)
    row = dict(model_id=model, operation="video.generate", unit="credits")
    listing = dict(source="higgsfield", models=[row | {k: [v] for k, v in spec.items()}])
    receipt = dict(row, source="higgsfield", count=1, amount=None, status="unknown", reason="rate_unknown")
    adapter.client.post.side_effect = [httpx.Response(200, json=x) for x in (listing, receipt)]
    refs = dict(images=[dict(artifact_id="vfa1_01234567-89ab-7def-8123-456789abcde" + str(i), purpose=purpose)
                        for i, purpose in enumerate(("first_frame", "last_frame"))])
    actor = dict(organization_id="org", user_id="user")
    with patch.object(server, "executor", executor), patch.object(server, "authorize", return_value=actor):
        result = query("video.create", route="higgsfield", project_id="p", prompt="secret", model=model,
                       references=refs, aspect_ratio="16:9", duration_seconds=5)
    assert result["status"] == "unknown" and result["reason"] == "rate_unknown"
    assert adapter.client.post.call_args.kwargs["json"] == dict(action="quote", operation="video.generate",
        spec=spec, count=1, model_id=model)
    executor.grok.source.assert_not_called()
    adapter.client.put.assert_not_called()


def test_higgsfield_frame_ratio_is_not_guessed_without_media():
    from app.providers.higgsfield import HiggsfieldAdapter, KLING_PREVIEW
    executor = Mock()
    adapter = executor.higgsfield = HiggsfieldAdapter(executor)
    adapter.client.close()
    adapter.client = Mock()
    adapter.enabled, adapter.binding, adapter.organization = True, "team", "org"
    adapter.members = frozenset({"user"})
    adapter.url, adapter.token = "https://gateway.invalid", "x" * 32
    actor = dict(organization_id="org", user_id="user")
    frames = [dict(artifact_id="vfa1_01234567-89ab-7def-8123-456789abcde" + str(i), purpose=role)
              for i, role in enumerate(("first_frame", "last_frame"))]
    with patch.object(server, "executor", executor), patch.object(server, "authorize", return_value=actor):
        for model in ("minimax_h3", KLING_PREVIEW):
            for count in (1, 2):
                args = dict(project_id="p", model=model, prompt="test", duration_seconds=5,
                            references={"images": frames[:count]})
                result = query("video.create", route="higgsfield", **args)
                assert "aspect_ratio" not in result["basis"]
                assert result["status"] == "unknown" and result["items"][0]["amount"] is None
                assert result["basis"]["mode"] == ("image_to_video" if count == 1 else "first_last_frame_to_video")
        adapter.members = frozenset({"other"})
        assert query("video.create", route="higgsfield", **args)["error"]["code"] == "project_access_denied"
        adapter.client.post.assert_not_called()
        executor.grok.source.assert_not_called()
    executor.grok.source.return_value = (None, {"width": 1080, "height": 1920})
    request, _ = adapter.normalize(**args, aspect_ratio=None)
    assert request["aspect_ratio"] == "9:16"
    text, _ = adapter.budget_spec(**dict(args, references={}, aspect_ratio=None))
    assert text["aspect_ratio"] == "16:9"


def test_apimart_quote_uses_only_rate_inputs():
    executor = Mock()
    from app.providers.apimart import APIMartAdapter, PIX, MUSE
    executor.apimart = APIMartAdapter(executor.client, orders=Mock(), env={
        "APIMART_VIDEO_CHANNEL_URL": "https://apimart.invalid", "APIMART_VIDEO_EXECUTION_TOKEN": "x"*40})
    reply = executor.client.post.return_value
    reply.status_code = 200
    def read(**kwargs):
        data = executor.client.post.call_args.kwargs["json"]
        if data["action"] == "list":
            return dict(source="apimart", models=[dict(
                model_id=m, operation="video.generate", unit="USD", duration_seconds=[5],
                resolution=["720p"], generation_type=["text_to_video", "reference", "frame"],
                audio=[False, True], extend=[False], image_count=[0, 1], video_count=[0],
                audio_count=[0, 1], document_count=[0])
                for m in (PIX, MUSE)])
        return dict(source="apimart", model_id=data["model_id"], operation="video.generate", count=1,
                    unit="USD", status="estimated", reason=None, amount="0.25")
    reply.json.side_effect = read
    args = dict(project_id="p", prompt="private scene", route="apimart", model=PIX,
                duration_seconds=5, mode="text_to_video", aspect_ratio="16:9")
    with patch.object(server, "executor", executor), patch.object(server, "authorize", return_value={"organization_id": "org"}):
        assert query("video.create", **args)["status"] == "estimated"
        result = query("video.create", channel_account_id="acct", **args)
        assert result["items"] == [{"source": "apimart", "unit": "USD", "amount": "0.25"}]
        assert executor.client.post.call_args.args[0].endswith("/v1/budget")
        invalid = dict(args, model=MUSE, prompt="animate @Image1")
        assert query("video.create", **invalid)["error"]["code"] == "invalid_argument"
        ref = {"artifact_id": "vfa1_01234567-89ab-7def-8123-456789abcdef"}
        result = query("video.create", **dict(invalid, mode="reference", references=dict(images=[ref])))
        assert result["status"] == "estimated"
        assert executor.client.post.call_args.kwargs["json"]["spec"]["image_count"] == 1
        frame = dict(args, mode="frame", prompt="", references={"images": [ref]}, aspect_ratio="auto")
        audio = dict(args, mode="reference", prompt="", references={"audios": [ref]})
        named = dict(args, mode="reference", prompt="@hero moves", references={"images": [dict(ref, ref_name="hero")]})
        for valid in (frame, audio, named):
            assert query("video.create", **valid)["status"] == "estimated"
        assert query("video.create", **dict(args, model=MUSE, aspect_ratio="auto"))["basis"]["aspect_ratio"] == "16:9"
        before = executor.client.post.call_count
        pdf = dict(args, model=MUSE, mode="reference", references={"documents": [ref]})
        assert query("video.create", **pdf)["error"] == {
            "code": "document_resolution_unavailable", "field": "arguments.references.documents"}
        for bad in (dict(pdf, references={"images": [ref]*10, "audios": [ref]}),
                    dict(frame, aspect_ratio="16:9"), dict(audio, aspect_ratio="auto"),
                    dict(named, prompt="@other moves"), dict(named, prompt="@hero"),
                    dict(named, prompt=""), dict(named, model=MUSE), dict(args, prompt=""),
                    dict(named, references={"images": [dict(ref, ref_name="hero")]*2})):
            assert query("video.create", **bad)["error"]["code"] == "invalid_argument"
        assert executor.client.post.call_count == before
        for value in ("private scene", "acct", "vfa1_", "@Image1", "hero"):
            assert value not in repr(executor.client.post.call_args_list)
        for status, code in [(401, "authorization_required"), (403, "forbidden")]:
            executor.client.post.reset_mock()
            reply.status_code = status
            assert query("video.create", **args) == {"error": {"code": code}}
            executor.client.post.assert_called_once()
        executor.apimart.orders.preflight.assert_not_called()
        executor.tasks.create.assert_not_called()


def test_discovery_and_legacy_fields():
    for entry in server.VIDEO_TOOLS_SCHEMA:
        assert not set(LIMITS).intersection(entry["inputSchema"].get("properties", {}))
    tools = asyncio.run(server.mcp.list_tools())
    assert "video.budget" in {tool.name for tool in tools}
    for tool in tools:
        assert not set(LIMITS).intersection(tool.input_schema.get("properties", {}))
    for key in LIMITS:
        for name in ("video.create", "video.result", "video.h3.latent.upscale.generate"):
            reply = asyncio.run(server.mcp.call_tool(name, {key: None}))
            assert reply.is_error and reply.structured_content["error"]["field"] == key
        assert query("video.create", **{key: "1"})["error"]["field"] == key


def test_free_and_rejections():
    assert query("video.capabilities")["status"] == "free"
    assert query("video.budget")["error"]["code"] == "tool_not_found"
    assert query("image.create")["error"]["code"] == "tool_not_found"
    assert query("video.generate")["error"]["code"] == "invalid_argument"
    with patch.object(server, "authorize", side_effect=ValueError("private")):
        assert query("video.create", project_id="p", prompt="secret") == {"error": {"code": "project_access_denied"}}


def test_channel_receipt_failure_is_not_invalid_user_input():
    import httpx
    from app.providers.budget_catalog import budget_response
    from app.providers.google import GoogleVideoAdapter, DEFAULT_MODEL
    executor = Mock()
    executor.google = GoogleVideoAdapter(executor)
    executor.google.channel_url = "https://google.invalid"
    executor.google.channel_token = "t" * 40
    executor.google.model = DEFAULT_MODEL
    executor.google.enabled = True
    row = dict(model_id=DEFAULT_MODEL, operation="video.generate", unit="USD", resolution=["720p"],
               duration_seconds=[5], mode=["text_to_video"], reference_count=[0], aspect_ratio=["16:9"])
    listing = httpx.Response(200, json=dict(source="google", models=[row]))
    with patch.object(server, "executor", executor), patch.object(server, "authorize", return_value={"organization_id": "org"}):
        for before in ([], [listing]):
            for bad in (httpx.Response(200, content=b"{"), httpx.Response(200, json=[]),
                        httpx.Response(302, json=dict(source="google", models=[row]))):
                executor.client.post.reset_mock()
                executor.client.post.side_effect = [*before, bad]
                q = query("video.create", route="google", prompt="private", project_id="p")
                assert q["status"] == "unknown" and q["items"][0]["amount"] is None
                assert executor.client.post.call_count == len(before) + 1
                assert executor.client.post.call_args.kwargs["follow_redirects"] is False
        executor.generate.assert_not_called()
        price = dict(source="google-flow", operation="video.generate", count=1, model_id="veo-lite",
                     unit="credits", amount=None, status="partial", reason="rate_unknown",
                     items=[dict(unit="credits", amount="0.00")])
        raw = httpx.Response(200, json=price).content
        for key in (b'"amount":', b'"unit":'):
            ambiguous = raw.replace(key, key + b'"other",' + key, 1)
            assert budget_response(httpx.Response(200, content=ambiguous), "google-flow", "quote") is None

        def read():
            return budget_response(httpx.Response(200, json=price), "google-flow", "quote")
        executor.google_flow.budget_spec.return_value = dict(model="veo-lite")
        executor.google_flow.quote.side_effect = lambda *_: read()
        def flow():
            return query("video.create", route="google-flow", project_id="p", prompt="private")
        result = flow()
        assert result["status"] == "partial"
        assert result["items"] == [dict(source="google-flow", unit="credits", amount=a) for a in ("0.00", None)]
        price["items"][0]["unit"] = "USD"
        assert flow()["status"] == "unknown"
        price["items"][0].update(unit="credits", source="other")
        assert flow()["status"] == "unknown"
        price.pop("items")
        price.update(status="estimated", reason=None, amount="1", points=0)
        assert flow()["status"] == "unknown"


def test_google_retired_budget_is_specific_and_never_dispatched():
    from app.providers.google import GoogleVideoAdapter
    executor = Mock()
    executor.google = GoogleVideoAdapter(executor)
    executor.google.enabled = True
    executor.google.channel_url = "https://google.invalid"
    executor.google.channel_token = "t" * 40
    args = dict(project_id="p", prompt="private", duration_seconds=5,
                route="google", aspect_ratio="16:9", references={})
    with patch.object(server, "executor", executor), patch.object(
        server, "authorize", return_value={"organization_id": "org"}
    ) as authorize:
        for model in ("veo-3.1-lite-generate-preview", "veo-3.1-fast-generate-preview",
                      "veo-3.1-generate-preview"):
            for tool in ("video.create", "video.generate"):
                assert query(tool, model=model, **args) == {
                    "error": {"code": "model_retired", "field": "arguments.model"}}
        assert query("video.create", model="not-a-model", **args)["error"]["code"] == "invalid_argument"
        authorize.side_effect = PermissionError()
        assert query("video.create", model=model, **args) == {"error": {"code": "project_access_denied"}}
    assert not executor.client.mock_calls
    assert not executor.tasks.mock_calls


def test_shared_channel_rates():
    executor = Mock()
    from app.providers.google import GoogleVideoAdapter, DEFAULT_MODEL
    executor.google = GoogleVideoAdapter(executor)
    executor.google.channel_url = "https://google.invalid"
    executor.google.channel_token = "t" * 40
    executor.google.model = DEFAULT_MODEL
    executor.google.enabled = True
    executor.google.source = Mock(side_effect=AssertionError("unexpected media access"))
    executor.client.post.return_value.is_error = False
    executor.client.post.return_value.status_code = 200
    executor.grok.budget_spec.return_value = dict(model="grok-imagine-video")
    executor.grok.budget.return_value = dict(unit="USD", amount=None, reason="rate_unknown",
        source="grok", model_id="grok-imagine-video", operation="video.generate", count=1, status="unknown")
    with patch.object(server, "executor", executor), patch.object(server, "authorize", return_value={"organization_id": "org"}):
        args = dict(prompt="secret", project_id="p", duration_seconds=5)
        assert query("video.create", route="grok", **args)["reason"] == "rate_unknown"
        executor.grok.preflight.assert_not_called()
        price = dict(unit="USD", source="google", model_id=DEFAULT_MODEL, operation="video.generate",
                     count=1, status="partial", amount=None, reason="input_and_text_usage_unknown",
                     items=[dict(unit="USD", amount="0.051")])
        row = dict(model_id=DEFAULT_MODEL, operation="video.generate", unit="USD",
                   resolution=["720p"], duration_seconds=[5], mode=["text_to_video", "image_to_video"],
                   reference_count=[0, 1], aspect_ratio=["16:9"])
        catalog = dict(source="google", models=[row])
        executor.client.post.return_value.json.side_effect = lambda **kwargs: (
            catalog
            if executor.client.post.call_args.kwargs["json"]["action"] == "list" else price)
        result = query("video.create", route="google", **args)
        assert result["status"] == "partial"
        assert [item["amount"] for item in result["items"]] == ["0.051", None]
        assert executor.client.post.call_args.args[0].endswith("/v1/budget")
        assert "secret" not in str(executor.client.post.call_args)
        precise = "0.01234567890123456789012345678900"
        price["items"][0]["amount"] = precise
        assert query("video.create", route="google", **args)["items"][0]["amount"] == precise
        price.pop("items")
        tiny = "0." + "0" * 34 + "1"
        price.update(status="estimated", reason=None, amount=tiny)
        assert query("video.create", route="google", **args)["items"][0]["amount"] == tiny
        for rows in ([row, row], [dict(row, duration_seconds=[6])], [dict(row, reference_count=[False])]):
            catalog["models"] = rows
            before = executor.client.post.call_count
            assert query("video.create", route="google", **args)["status"] == "unknown"
            assert executor.client.post.call_count == before + 1
        catalog["models"] = [row]
        price.update(status="unknown", reason="price_table_expired", amount=None)
        result = query("video.create", route="google", **args)
        assert result["status"] == "unknown" and result["reason"] == "price_table_expired"
        assert result["items"][0]["amount"] is None
        refs = {"images": [{"purpose": "first_frame", "artifact_id": "vfa1_01990000-0000-7000-8000-000000000001"}]}
        before = executor.client.post.call_count
        extra = {"images": [dict(refs["images"][0], ref_name="ignored")]}
        for invalid in (dict(args, references=extra), dict(args, prompt="x"*16001)):
            assert query("video.create", route="google", **invalid)["error"]["code"] == "invalid_argument"
        assert executor.client.post.call_count == before
        result = query("video.create", route="google", references=refs, **args)
        assert result["reason"] == "price_table_expired", result
        assert executor.client.post.call_args.kwargs["json"]["spec"] == dict(
            mode="image_to_video", resolution="720p", duration_seconds=5, reference_count=1)
        assert "vfa1_" not in str(executor.client.post.call_args)
        executor.generate.assert_not_called()


def test_fal_budget_metadata_is_bound_to_request():
    import httpx
    from app.providers.fal import FalAdapter, FAL_MODEL_ID, FAL_LIP_MODEL_ID, FAL_LIP_PUBLIC_MODEL
    executor = Mock()
    executor.fal = FalAdapter(executor)
    executor.fal.gateway_url = "https://fal.invalid"
    executor.fal.gateway_token = "unused"
    spec = dict(duration_seconds=5, resolution="480P", image_count=1, video_count=0, audio_count=0)
    row = dict(model_id=FAL_MODEL_ID, operation="video.generate.reference", unit="USD")
    refs = dict(images=[dict(artifact_id="vfa1_01234567-89ab-7def-8123-456789abcdef", purpose="subject")])
    with patch.object(server, "executor", executor), patch.object(server, "authorize", return_value={"organization_id": "org"}):
        args = dict(prompt="secret", project_id="p", duration_seconds=5, route="fal", references=refs)

        for listing, reason in (
            (dict(source="fal", models=[]), "budget_catalog_empty"),
            (dict(source="other", models=[]), "estimate_unavailable"),
            (dict(source="fal", models=None), "estimate_unavailable"),
            (dict(source="fal", models=[], extra=True), "estimate_unavailable"),
        ):
            executor.client.post.reset_mock()
            executor.client.post.side_effect = [httpx.Response(200, json=listing)]
            result = query("video.create", **args)
            assert result["status"] == "unknown" and result["reason"] == reason
            assert result["points"] is None
            assert result["items"] == [dict(source="fal", unit="USD", amount=None)]
            executor.client.post.assert_called_once()
            assert executor.client.post.call_args.kwargs["json"]["action"] == "list"

        def check(change):
            catalog = dict(source="fal", models=[row | {k: [v] for k, v in spec.items()}])
            value = dict(row, source="fal", count=1, amount="0.25", status="estimated", reason=None)
            executor.client.post.side_effect = [httpx.Response(200, json=x) for x in (catalog, value | change)]
            result = query("video.create", **args)
            first, second = executor.client.post.call_args_list[-2:]
            assert first.args[0] == second.args[0] == "https://fal.invalid/v1/budget"
            assert first.kwargs["json"] == dict(action="list", operation=row["operation"])
            assert second.kwargs["json"] == dict(action="quote", operation=row["operation"],
                                                 count=1, model_id=row["model_id"], spec=spec)
            return result

        assert check({})["status"] == "estimated"
        for change in (dict(source="other"), dict(model_id="other"), dict(operation="other"),
                       dict(count=True), dict(unit="credits"), dict(amount="-1")):
            assert check(change)["status"] == "unknown"
        assert check(dict(status="unknown", amount=None, reason="pricing_review_required"))["reason"] == "pricing_review_required"
        row.update(model_id=FAL_LIP_MODEL_ID, operation="video.transform.lip_sync")
        spec.pop("duration_seconds")
        spec.update(resolution="768P", audio_count=1)
        args.update(model=FAL_LIP_PUBLIC_MODEL, references=dict(refs, audios=refs["images"]))
        assert check(dict(status="unknown", amount=None, reason="audio_duration_unknown"))["reason"] == "audio_duration_unknown"
        assert query("video.create", **dict(args, references={"images": [None]}))["error"]["code"] == "invalid_argument"
        executor.artifacts.get.assert_not_called()
        executor.tasks.create.assert_not_called()


def test_workflow_controls_rejected_before_video_channel_or_media_access():
    from app import reference_inputs
    executor = Mock(runtime_route="jimeng")
    with (patch.object(server, "executor", executor),
          patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(reference_inputs, "bind") as bind):
        for model, params in (("seedance_2_6", {}), ("kling_4_5_preview_promote", {"source_video_task_id": "original"})):
            for key in LIMITS:
                args = dict(project_id="p", model=model, route="jimeng", prompt="private",
                            duration_seconds=5, aspect_ratio="16:9", references={}, workflow_params={**params, key: None})
                for tool in ("video.create", "video.generate", "video.preflight"):
                    result = query(tool, **args)
                    assert result["error"]["code"] == "unsupported_parameter", (tool, key, result)
                    assert result["error"]["field"] == key
                    body = args if tool == "video.preflight" else dict(args, idempotency_key="original")
                    reply = asyncio.run(server.mcp.call_tool(tool, body))
                    assert reply.is_error and reply.structured_content["error"]["field"] == key
                    assert reply.structured_content["error"]["code"] == "unsupported_parameter"
                    assert "private" not in json.dumps(reply.structured_content)
        bind.assert_not_called()
        executor.jimeng.budget.assert_not_called()
        executor.jimeng.preflight.assert_not_called()
        executor.generate.assert_not_called()


def test_jimeng_quote_distinguishes_two_references_from_frame_roles():
    import httpx
    from app.providers.jimeng import JimengAdapter

    executor = Mock(runtime_route="jimeng")
    adapter = executor.jimeng = JimengAdapter(executor)
    adapter.client.close()
    adapter.client = Mock()
    adapter.organization = "org"
    first = "vfa1_01234567-89ab-7def-8123-456789abcdef"
    second = "vfa1_01234567-89ab-7def-8123-456789abcdee"
    args = dict(project_id="p", route="jimeng", model="seedance_2_6", prompt="private",
                aspect_ratio="16:9", duration_seconds=5)
    row = dict(model_id=args["model"], operation="video.generate", unit="credits")
    modes = ["reference_to_video", "first_last_frame_to_video"]
    catalog = dict(source="jimeng", models=[dict(row, mode=modes, resolution=["720p", "1080p"],
                                                aspect_ratio=["16:9"], duration_seconds=[5])])
    quote = dict(row, source="jimeng", count=1, amount=None, reason="rate_unknown", status="unknown")
    with (patch.object(server, "executor", executor), patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(adapter, "_resolve_endpoint", return_value=("https://gateway.invalid", "unused")),
          patch("app.reference_inputs.import_station") as files, patch("app.frame_inputs.import_station") as frames):
        for tool in ("video.create", "video.generate"):
            for purposes, mode in [(("subject", "style"), modes[0]), (("last_frame", "first_frame"), modes[1])]:
                refs = dict(images=[dict(artifact_id=first, purpose=purposes[0]),
                                    dict(artifact_id=second, purpose=purposes[1])])
                adapter.client.post.side_effect = [httpx.Response(200, json=data) for data in (catalog, quote)]
                result = query(tool, **args, references=refs)
                assert result["basis"]["mode"] == mode and result["reason"] == "rate_unknown"
                body = adapter.client.post.call_args.kwargs["json"]
                assert body["spec"]["mode"] == mode and "vfa1_" not in json.dumps(body)
            adapter.client.post.reset_mock()
            refs["images"][0]["purpose"] = "first_frame"
            for extra in (dict(references=refs), dict(references={}, quality_profile="du-0")):
                assert query(tool, **args, **extra)["error"]["code"] == "invalid_argument"
            adapter.client.post.assert_not_called()
        files.assert_not_called()
        frames.assert_not_called()
        executor.generate.assert_not_called()


def test_jimeng_quote_never_exposes_balance_or_source_task():
    import httpx
    from app.providers.jimeng import JimengAdapter
    executor = Mock()
    adapter = executor.jimeng = JimengAdapter()
    adapter.client.close()
    adapter.client = Mock()
    adapter.organization = "org"
    with (patch.object(server, "executor", executor), patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(adapter, "_resolve_endpoint", return_value=("https://gateway.invalid", "unused"))):
        for model, operation in [("seedance_2_6", "video.generate"), ("kling_4_5_preview_promote", "video.promote_sample")]:
            args = dict(workflow_params={"source_video_task_id": "private"}) if operation.endswith("sample") else {}
            dims = (dict(mode=["sample_promote"], resolution=["1080p"]) if args else
                    dict(mode=["text_to_video"], resolution=["720p", "1080p"], aspect_ratio=["16:9"],
                         duration_seconds=list(range(4, 31))))
            row = dict(model_id=model, operation=operation, unit="credits")
            catalog = dict(source="jimeng", models=[dict(row, **dims)])
            quote = dict(row, source="jimeng", count=1, amount=None, reason="rate_unknown", status="unknown")
            adapter.client.post.side_effect = [httpx.Response(200, json=data) for data in (catalog, quote)]
            result = query("video.create", project_id="p", route="jimeng", model=model, prompt="private", **args)
            assert result["reason"] == "rate_unknown" and result["items"][0]["amount"] is None
            assert "private" not in json.dumps(result) and "315" not in str(result["items"])
            first, second = adapter.client.post.call_args_list[-2:]
            assert first.kwargs["json"] == dict(action="list", operation=operation)
            spec = second.kwargs["json"]["spec"]
            assert set(spec) == set(dims) and all(v in dims[k] for k, v in spec.items())
            assert second.kwargs["json"] == dict(action="quote", model_id=model, operation=operation, count=1, spec=spec)
        assert adapter.client.post.call_count == 4
        adapter.client.post.side_effect = [httpx.Response(200, json=data) for data in (catalog, dict(quote, balance=315))]
        malformed = query("video.create", project_id="p", route="jimeng", model=model, prompt="private", **args)
        assert malformed["status"] == "unknown" and malformed["reason"] == "estimate_unavailable"
        assert "private" not in str(malformed) and "315" not in str(malformed["items"]) and "balance" not in str(malformed)
        for status, code in [(401, "authorization_required"), (403, "forbidden")]:
            adapter.client.post.reset_mock()
            adapter.client.post.side_effect = [httpx.Response(status, text="private")]
            assert query("video.create", project_id="p", route="jimeng", model="seedance_2_6",
                         prompt="private") == {"error": {"code": code}}
            adapter.client.post.assert_called_once()
        adapter.client.post.side_effect = None
        # Jimeng 0.1.11 has no budget endpoint. Never fall back to a submit or sample call.
        adapter.client.post.reset_mock()
        adapter.client.post.return_value = httpx.Response(
            404, request=httpx.Request("POST", "https://gateway.invalid/v1/budget"))
        result = query("video.create", project_id="p", route="jimeng", model="seedance_2_6", prompt="private")
        assert result["status"] == "unknown" and result["items"][0]["amount"] is None
        assert adapter.client.post.call_count == 1
        assert adapter.client.post.call_args.args[0].endswith("/v1/budget")


def test_workflow_duplicate_fields_do_not_prove_free():
    import httpx
    entry = dict(endpoint_slug="demo", version="1.0.0")
    quote = dict(tool="api.invoke", status="free", points=None, reason=None, items=[],
                 basis=dict(**entry, operation="api.invoke", count=1, local_only=True, output_modality="video"))
    raw = httpx.Response(200, json={"structuredContent": quote}).content
    adapter = server.executor.comfyui
    actor = dict(caller_verified="true", organization_id="org", user_id="u")
    normalized = (dict(project_id="p", workflow_params={}), "", entry, actor)
    with (patch.object(server, "authorize", return_value=actor),
          patch.object(adapter, "normalize", return_value=normalized),
          patch.object(adapter.executor.client, "post") as post):
        def read():
            return query("video.create", route="comfyui", project_id="p", prompt="private", model="comfyui:demo@1.0.0")

        post.return_value = httpx.Response(200, content=raw)
        assert read()["status"] == "free"
        for key, first in ((b'"local_only":', b'false'), (b'"status":', b'"unknown"'), (b'"items":', b'[{}]')):
            ambiguous = raw.replace(key, key + first + b',' + key, 1)
            post.return_value = httpx.Response(200, content=ambiguous)
            assert read()["status"] == "unknown"
        assert post.call_count == 4
        assert all(c.args[0].endswith("/measure") for c in post.call_args_list)


def test_pinned_workflow_budget():
    entry = dict(endpoint_slug="demo", version="1.0.0")
    params = dict(prompt="private")
    quote = dict(tool="api.invoke", status="unknown", points=None,
                 items=[dict(source="comfyui", unit=None, amount=None)],
                 basis=dict(**entry, operation="api.invoke", count=1,
                            output_modality="video", specifications=[dict(steps=12, prompt="private")]))
    adapter = server.executor.comfyui
    normalized = (dict(project_id="p", workflow_params=params), "", entry, dict(caller_verified="true"))
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(adapter, "normalize", return_value=normalized),
          patch.object(adapter, "_call_headless", return_value=(200, {"structuredContent": quote})) as downstream):
        def read():
            return query("video.create", route="comfyui", project_id="p", prompt="private", model="comfyui:demo@1.0.0")

        result = read()
        downstream.assert_called_once()
        assert downstream.call_args.kwargs["tool_name"] == "measure"
        envelope = downstream.call_args.kwargs["arguments"]
        assert envelope == dict(**entry, project_id="p", params=params)
        assert result["basis"]["workflow"]["specifications"] == [{"steps": 12}]
        assert result["status"] == "unknown" and len(result["items"]) == 1
        assert "private" not in json.dumps(result)
        for reason in ("worker_image_digest_unknown", "worker_image_digest_mismatch", "workflow_source_unverified"):
            quote.update(reason=reason)
            assert read()["reason"] == reason
        quote.update(reason="private")
        assert read()["reason"] == "rate_unknown"
        quote.update(status="free", items=[], reason=None)
        assert read()["status"] != "free"
        quote["basis"].update(local_only=True, count=1, operation="api.invoke")
        free = read()
        assert free["status"] == "free" and free["items"] == [] and free["points"] is None
        quote["basis"].pop("local_only")
        quote.update(status="estimated", points="1.25", items=[dict(source="comfyui", unit="credits", amount="0")])
        result = read()
        assert result["items"] == quote["items"] and result["points"] is None
        for tool, selection in (("video.create", {}), ("video.create", {"route": "local"}),
                                ("video.generate", {"route": "local"})):
            with patch.object(server.executor, "runtime_route", "h3-fasth3"):
                downstream.reset_mock()
                implicit = query(tool, project_id="p", prompt="private", model="comfyui:demo@1.0.0",
                                 duration_seconds=5, aspect_ratio="16:9", references={}, **selection)
                downstream.assert_called_once()
                assert downstream.call_args.kwargs["tool_name"] == "measure"
                assert implicit["basis"]["route"] == "comfyui"
                assert implicit["status"] == "estimated" and implicit["items"] == quote["items"]
        for key, bad in (("operation", "other"), ("count", True), ("count", 2)):
            original = quote["basis"][key]
            quote["basis"][key] = bad
            assert read()["status"] == "unknown"
            quote["basis"][key] = original
        quote.update(reason="worker_image_digest_mismatch")
        assert read()["status"] == "unknown"
        quote.update(reason=None)
        quote["basis"]["version"] = "2.0.0"
        assert read()["status"] == "unknown"
        downstream.side_effect = PermissionError()
        assert read()["error"]["code"] == "project_access_denied"


def test_h3_start_projection_does_not_reintroduce_a_budget_requirement():
    fixed = dict(artifact_id="vfa1_01990000-0000-7000-8000-000000000001", purpose="first_frame")
    args = dict(route="h3-singularity", mode="reference_to_video", image_guidance="first_frame",
                references={"images": [fixed]})
    payload = dict(can_submit=True, paid=True, budget_limit_required=True,
                   reference_mapping=[dict(fixed, role="images", tag="<Picture 1>")])
    with (patch("app.frame_inputs.bind_pair", return_value=args),
          patch.object(server.MCPServer, "call_tool", return_value=server._result(payload))):
        result = asyncio.run(server.mcp.call_tool("video.preflight", args))
    assert not result.is_error
    assert result.structured_content["paid"] is True
    assert "budget_limit_required" not in result.structured_content


def test_pending_limit_summary_only_reports_known_fields():
    error = {"code": "unsupported_parameter", "field": "price_ceiling", "message": "private"}
    projected = server._task_summary({"error": error})["error"]
    assert projected["field"] == "price_ceiling"
    assert "video.budget" in projected["message"] and "private" not in projected["message"]
    error["field"] = "private"
    assert server._task_summary({"error": error})["error"] == {"code": "unsupported_parameter", "retryable": False}


def test_lookup_quote_requires_one_locator_without_querying_tasks():
    with patch.object(server, "authorize", return_value={"organization_id": "org"}) as auth, patch.object(server, "_active_tasks") as tasks:
        for op in ("status", "result", "cancel"):
            tool = "video." + op
            assert query(tool)["error"]["code"] == "invalid_argument"
            assert query(tool, task_id="  ")["error"]["field"] == "arguments.task_id"
            assert query(tool, task_id="task")["status"] == "free"
            assert query(tool, video_task_id="alias")["status"] == "free"
            assert query(tool, task_id="a", video_task_id="b")["error"]["field"] == "arguments.video_task_id"
        for key in (" key", "x" * 129):
            assert query("video.status", project_id="p", idempotency_key=key)["error"]["code"] == "invalid_argument"
        for args in ({"project_id": "p"}, {"idempotency_key": "key"},
                     {"project_id": "p", "idempotency_key": " "},
                     {"project_id": " ", "idempotency_key": "key"},
                     {"project_id": "p", "idempotency_key": "key", "task_id": "task"}):
            assert query("video.status", **args)["error"]["code"] == "invalid_argument"
        auth.assert_not_called()
        receipt = query("video.status", project_id="p", idempotency_key="private-key")
        assert receipt["status"] == "free" and "private-key" not in json.dumps(receipt)
        auth.assert_called_once()
        assert auth.call_args.kwargs["require_write"] is False
        assert not tasks.mock_calls

def test_grok_first_frame_quote_omits_media():
    from app.providers.grok import GrokVideoAdapter
    adapter = object.__new__(GrokVideoAdapter)
    adapter.executor = Mock()
    adapter.channel_mode = True
    adapter.model = "grok-imagine-video"
    adapter.channel_url = "https://grok.invalid"
    adapter.channel_token = "t" * 40
    adapter.source = Mock(side_effect=AssertionError("unexpected media access"))
    adapter._resolve_actor = Mock(return_value={"organization_id": "org"})
    adapter.executor.client.post.return_value.is_error = False
    adapter.executor.client.post.return_value.status_code = 200
    spec = adapter.budget_spec(project_id="p", model=None, prompt="secret", duration_seconds=5,
                               aspect_ratio=None, references={"images": [
                                   {"artifact_id": "private", "purpose": "first_frame"}]})
    reply = adapter.executor.client.post.return_value.json
    reply.return_value = dict(source="grok", models=[])
    assert adapter.budget(spec) == {}
    assert adapter.executor.client.post.call_count == 1
    reply.return_value = dict(source="grok", models=[dict(model_id=adapter.model,
                              operation="video.generate", unit="USD", duration_seconds=[5], mode=["image_to_video"],
                              resolution=["720p"], reference_count=[1])])
    adapter.budget(spec)
    assert adapter.executor.client.post.call_args.kwargs["json"] == dict(
        action="quote", operation="video.generate", count=1, model_id=adapter.model,
        spec=dict(duration_seconds=5, mode="image_to_video", resolution="720p", reference_count=1))


def test_flow_budget_model_absence_requires_valid_catalog_or_explicit_denial():
    import httpx
    from app.providers.google_flow import GoogleFlowAdapter
    executor = Mock()
    with patch("app.providers.google_flow.httpx.Client") as factory:
        channel = executor.google_flow = GoogleFlowAdapter(executor)
    channel.enabled = True
    channel.organization = "org"
    channel.url = "https://flow.invalid"
    channel.token = "x" * 32
    client = factory.return_value
    row = dict(operation="video.generate", model_id="veo-lite", unit="credits", aspect_ratio=["16:9"],
               duration_seconds=[8], reference_count=[0], video_count=[0], upscale=[])
    target = "veo-fast"

    def check(tool="video.create", model=target):
        return query(tool, route="google-flow", model=model, project_id="p", prompt="private",
                     aspect_ratio="16:9", duration_seconds=8, references={})

    binding = patch.object(server, "executor", executor)

    def listing(*rows):
        return httpx.Response(200, json=dict(source="google-flow", models=rows))

    error = {"error": {"code": "capability_not_supported"}}
    expected = {"error": dict(error["error"], field="arguments.model")}
    with binding, patch.object(server, "authorize", return_value=dict(organization_id="org", user_id="user")):
        for tool in ("video.create", "video.generate"):
            for model in ("veo-fast", "veo-quality"):
                client.post.side_effect = [listing(row)]
                assert check(tool, model) == expected
        assert not executor.tasks.mock_calls
        for rows in ([], [row, row], [dict(row, unit="USD")], [dict(row, reference_count=[False])],
                     [dict(row, extra=True)], [dict(row, aspect_ratio=["16:9", "16:9"])],
                     [dict(row, upscale=[" "])]):
            client.post.side_effect = [listing(*rows)]
            assert check()["status"] == "unknown"
        # A matching model in a malformed listing cannot authorize a price lookup.
        match = dict(row, model_id=target)
        for rows in ([{k: v for k, v in match.items() if k != "upscale"}],
                     [dict(match, reference_count=[0, False])],
                     [dict(match, aspect_ratio=["16:9", "16:9"])],
                     [dict(match, upscale=[" "])], [dict(match, points=0)],
                     [match, dict(match, operation="other")], [match, dict(row, unit="USD")]):
            client.post.reset_mock()
            client.post.side_effect = [listing(*rows), httpx.Response(503)]
            result = check()
            assert result["status"] == "unknown" and result["items"][0]["amount"] is None
            assert client.post.call_count == 1
            assert client.post.call_args.kwargs["json"]["action"] == "list"
        current = listing(dict(row, model_id=target))
        client.post.side_effect = [current, httpx.Response(422, json=error)]
        assert check() == expected
        client.post.side_effect = [current, httpx.Response(422, json=dict(error, extra=True))]
        assert check()["status"] == "unknown"
        client.post.side_effect = [httpx.Response(403, json=error)]
        assert check() == {"error": {"code": "forbidden"}}
        assert all(c.args == ("https://flow.invalid/v1/budget",) for c in client.post.call_args_list)
        client.put.assert_not_called()


def test_latent_invalid_before_source_lookup():
    executor = Mock()
    tool = "video.h3.latent.upscale.generate"
    with patch.object(server, "executor", executor), patch.object(server, "authorize") as auth:
        for field, data in (
            ("source_video_task_id", {"source_video_task_id": ""}),
            ("target_height", {"target_width": 31}),
            ("target_width", {"target_width": 33, "target_height": 32}),
            ("target_height", {"target_width": 32, "target_height": 2080}),
            ("seed", {"seed": -1}), ("seed", {"seed": 2**32}),
            ("profile_id", {"profile_id": "../private"}),
            ("idempotency_key", {"idempotency_key": " "}),
        ):
            result = query(tool, **{"source_video_task_id": "video_task_" + "0"*32, **data})
            assert result["error"]["field"] == "arguments." + field
        auth.assert_not_called()
        assert not executor.mock_calls


def test_latent_source_readonly(tmp_path):
    import sqlite3
    from contextlib import closing
    from app.tasks import TaskStore
    from app.content_rating import ContentRatingStore

    tasks = TaskStore(tmp_path)
    source = tasks.create(project_id="project-a", idempotency_key="source", input_digest="source",
                          request={"organization_id": "org"}, runtime_task_id="vdn_" + "b"*32, status="succeeded")
    source = tasks.update(source, service="h3-vdn")
    worker = Mock(url="http://video-h3-latent-upscaler:8000")
    executor = Mock(tasks=tasks, processing={"h3-latent-upscale": worker})
    tid = source.video_task_id

    def quote(**kwargs):
        return query("video.h3.latent.upscale.generate", source_video_task_id=tid, **kwargs)

    denied = {"error": {"code": "project_unavailable"}}
    with patch.object(server, "executor", executor), patch.object(server, "authorize") as auth:
        auth.return_value = {"organization_id": "org"}
        assert quote(project_id="other") == denied
        auth.assert_not_called()
        assert quote() == denied
        ContentRatingStore(tasks.db_path).ensure_ready()
        with patch.object(ContentRatingStore, "ensure_ready", side_effect=AssertionError):
            auth.reset_mock()
            result = quote(target_width=32, target_height=2048, seed=2**32-1, profile_id="private")
            auth.assert_called_once_with(executor.client, "project-a", require_write=True)
            assert result["status"] == "free" and result["basis"]["target_height"] == 2048
            assert all(k not in json.dumps(result) for k in (tid, "private", "seed", "project-a"))
            worker.url = "https://external.invalid"
            assert quote()["status"] == "unknown"
            auth.return_value = {"organization_id": "other"}
            assert quote() == denied
            auth.return_value = {"organization_id": "org"}
            auth.side_effect = PermissionError
            assert quote() == denied
            auth.side_effect = None
            with closing(sqlite3.connect(tasks.db_path)) as db, db:
                db.execute("INSERT INTO content_ratings (version_id,task_id,project_id,content_ref_json,"
                           "rating,source,reasons_json,rated_by,rated_at) VALUES (?,?,?,?,?,?,?,?,?)",
                           ("v", tid, "project-a", "{}", "nsfw", "human", "[]", "owner", "now"))
            assert quote() == denied
        assert not executor.mock_calls and not worker.mock_calls
