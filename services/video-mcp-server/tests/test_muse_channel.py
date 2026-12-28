"""Unpriced personal Muse must never fall through to another provider."""
import asyncio
import json
from unittest.mock import Mock, patch

import pytest

from app import muse, server


def test_muse_task_preserves_service_after_restart(tmp_path):
    from app.tasks import TaskStore

    store = TaskStore(tmp_path)
    with store.exclusive():
        record = store.create(project_id="project", idempotency_key="sample",
                              request={"route": "muse", "model": "muse-video-2"},
                              input_digest="a" * 64, runtime_task_id=None, status="queued")
    restored = TaskStore(tmp_path).get(record.video_task_id)
    assert restored.service == record.service == "muse"
    assert restored.request == record.request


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


def test_muse_first_frame_quote_preserves_specs_without_exposing_media():
    fixed = "vfa1_00000000-0000-7000-8000-000000000001"
    specs = dict(route="muse", model="muse-video-2", duration_seconds=5,
                 aspect_ratio="16:9", mode="reference_to_video")
    args = dict(project_id="project", prompt="private lake", **specs,
                references={"images": [{"artifact_id": fixed, "purpose": "first_frame"}]})
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(server, "executor") as provider,
          patch.object(server, "_forward_h3_generation") as submit):
        quote = call("video.budget", {"tool": "video.create", "arguments": args}).structured_content
        assert quote["basis"] == dict(specs, count=1, reference_count=1)
        assert quote["status"] == "unknown" and quote["points"] is None
        assert quote["reason"] == "estimate_unavailable"
        assert fixed not in json.dumps(quote) and args["prompt"] not in json.dumps(quote)
        assert not provider.mock_calls and not submit.mock_calls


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
        from app.providers.apimart import APIMartAdapter
        provider.apimart = APIMartAdapter(provider.client, orders=Mock(), env={
            "APIMART_VIDEO_CHANNEL_URL": "https://apimart.invalid", "APIMART_VIDEO_EXECUTION_TOKEN": "x" * 40})
        args = dict(project_id="p", prompt="private", model="muse-video-2-ext",
                    channel_account_id="private-account", duration_seconds=5,
                    mode="text_to_video", aspect_ratio="16:9")
        def price(a):
            return call("video.budget", {"tool": "video.create", "arguments": a}).structured_content
        assert price(args)["error"]["field"] == "arguments.route"
        assert price(dict(args, route="muse"))["error"]["field"] == "arguments.route"
        personal = price(dict(args, route="muse", model="muse-video-2"))
        assert personal["status"] == "unknown" and personal["points"] is None
        assert personal["items"] == [dict(source="muse", unit=None, amount=None)]
        provider.client.post.assert_not_called()

        row = dict(model_id=args["model"], operation="video.generate", unit="USD")
        spec = dict(duration_seconds=5, resolution="720p", generation_type="text_to_video",
                    audio=True, extend=False, image_count=0, video_count=0, audio_count=0, document_count=0)
        catalog_row = dict(row, **{k: [v] for k, v in spec.items()})
        response = provider.client.post.return_value
        response.status_code = 200
        for field in spec:
            incomplete = {k: v for k, v in catalog_row.items() if k != field}
            response.json.return_value = dict(source="apimart", models=[incomplete])
            unavailable = price(dict(args, route="apimart"))
            assert unavailable["status"] == "unknown" and unavailable["points"] is None
            provider.client.post.assert_called_once()
            assert provider.client.post.call_args.kwargs["json"]["action"] == "list"
            provider.client.post.reset_mock()
        response.json.side_effect = [
            dict(source="apimart", models=[catalog_row]),
            dict(row, source="apimart", count=1, status="estimated", reason=None, amount="0.50"),
        ]
        quote = price(dict(args, route="apimart"))
        assert quote["status"] == "estimated"
        assert quote["items"] == [dict(source="apimart", amount="0.50", unit="USD")]
        requests = provider.client.post.call_args_list
        assert [req.kwargs["json"]["action"] for req in requests] == ["list", "quote"]
        assert requests[1].kwargs["json"] == dict(action="quote", operation="video.generate",
                                                model_id=args["model"], count=1, spec=spec)
        assert all(req.args[0] == "https://apimart.invalid/v1/budget" for req in requests)
        assert "private" not in repr(requests)
        provider.apimart.orders.preflight.assert_not_called()
        provider.tasks.create.assert_not_called()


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


@pytest.mark.parametrize("legacy", [False, True])
def test_muse_local_history_does_not_contact_h3(tmp_path, legacy):
    from app.tasks import TaskStore
    from app.executor import VideoExecutor, ExecutionError
    owner = dict(user_id="owner", organization_id="org")
    store = TaskStore(tmp_path)
    with store.exclusive():
        rec = store.create(project_id="project", idempotency_key="key", input_digest="a"*64,
                           request=dict(route="muse", model="muse-video-2", prompt="secret"),
                           status="queued", runtime_task_id=None, authority=owner)
    if legacy:
        rec = store.update(rec, service="h3")
    tid = rec.video_task_id
    import copy
    worker = copy.copy(server.executor)
    assert isinstance(worker, VideoExecutor)
    worker.tasks = store
    worker.runtime = Mock(side_effect=AssertionError("unexpected runtime"))
    assert worker.status(tid).status == "queued"
    with pytest.raises(ExecutionError, match="channel_unavailable"):
        worker._result(tid)
    with pytest.raises(ExecutionError, match="channel_unavailable"):
        worker.cancel_generation(rec)
    worker.runtime.assert_not_called()
    with (patch.object(server, "_active_tasks", return_value=store),
          patch.object(server, "_is_task_nsfw", return_value=False) as hidden,
          patch.object(server, "_project_auth_enabled", return_value=False),
          patch.object(server, "authorize", return_value=owner) as auth,
          patch.object(server.operator_forward, "lookup_h3") as h3,
          patch.object(server, "executor") as provider):
        by_id = dict(video_task_id=tid)
        by_key = dict(project_id="project", idempotency_key="key")
        for selector in (by_id, by_key):
            reply = call("video.status", selector)
            assert not reply.is_error and reply.structured_content["task_id"] == tid
            assert "secret" not in json.dumps(reply.structured_content)
        for tool in ("video.cancel", "video.result"):
            reply = call(tool, by_id)
            assert reply.is_error and reply.structured_content == muse.unavailable()
        assert store.get(tid).status == "queued"
        for actor in (dict(owner, user_id="other"), dict(owner, organization_id="other"), {}):
            auth.return_value = actor
            for selector in (by_id, by_key):
                assert call("video.status", selector).is_error
            for tool in ("video.cancel", "video.result"):
                denied = call(tool, by_id)
                assert denied.is_error and denied.structured_content["error"]["code"] == "task_not_found"
        auth.return_value = owner
        hidden.return_value = True
        assert call("video.status", by_id).is_error
        h3.assert_not_called()
        provider.status.assert_not_called()
        provider.result.assert_not_called()
        provider.cancel_generation.assert_not_called()


@pytest.mark.parametrize("legacy", [False, True])
def test_existing_muse_key_never_reaches_another_provider(tmp_path, legacy):
    import copy
    from app.tasks import TaskConflict, TaskStore
    store = TaskStore(tmp_path)
    owner = dict(user_id="owner", organization_id="org")
    key = dict(project_id="project", idempotency_key="original")
    with store.exclusive():
        original = store.create(**key, input_digest="a"*64, request=dict(route="muse", model="muse-video-2"),
                                status="queued", runtime_task_id=None, authority=owner)
        if legacy:
            original = store.update(original, service="h3")
    worker = copy.copy(server.executor)
    worker.tasks = TaskStore(tmp_path)
    path = worker.tasks.root / f"{original.video_task_id}.json"
    before = path.read_bytes()
    worker.apimart = Mock()
    params = dict(prompt="changed", duration_seconds=5, aspect_ratio="16:9", references={})
    with (patch.object(server, "executor", worker),
          patch.object(server, "_active_tasks", return_value=worker.tasks),
          patch.object(server, "authorize", return_value=owner),
          patch.object(server.operator_forward, "operator_url", return_value="https://local.invalid"),
          patch.object(server.operator_forward, "forward", return_value={"status": "queued"}) as forward):
        for tool in ("video.create", "video.generate"):
            reply = call(tool, dict(**key, **params, route="h3-fasth3", model="minimax-h3-ref2va"))
            forward.assert_not_called()
            assert reply.is_error and reply.structured_content["error"]["code"] == "idempotency_conflict"
        with pytest.raises(TaskConflict):
            worker.generate(**key, **params, route="apimart", model="muse-video-2-ext")
        worker.apimart.create.assert_not_called()
        assert path.read_bytes() == before
        server.video_create(**dict(key, project_id="another"), **params,
                            route="h3-fasth3", model="minimax-h3-ref2va")
        forward.assert_called_once()


def test_muse_fixed_film_rejects_replaced_receipt(tmp_path):
    from app.tasks import TaskStore

    store = TaskStore(tmp_path)
    with store.exclusive():
        record = store.create(project_id="project", idempotency_key="personal", input_digest="a" * 64,
                              request={"route": "muse", "model": "muse-video-2"}, runtime_task_id=None,
                              authority=dict(user_id="user", organization_id="org"), status="queued")
    info = dict(size=64, width=1280, height=720, duration_ms=5000, frames=120, output_count=1)
    output = dict(content_ref=dict(store_id="store", artifact_id="asset", version_id="version"),
                  sha256="a"*64, info=info)
    store.sync_muse_history(record.video_task_id, lambda _: ("succeeded", "muse_registered", [output]))
    finished = store.get(record.video_task_id)
    with patch("app.film_archive._resolve_version") as resolve:
        for changes in [dict(artifact_id="vfa1_other"), dict(media=dict(finished.media, sha256="b"*64)),
                        dict(provider_state={}), dict(request={"route": "h3"}), dict(status="running")]:
            with pytest.raises(ValueError, match="result_not_ready"):
                muse.registered_result(finished.model_copy(update=changes))
        resolve.assert_not_called()
        assert "audio_tracks" not in muse.registered_result(finished)["media"]


@pytest.mark.parametrize("audio", [[], [dict(codec="aac", channels=2, frames=235)]])
def test_result_measured_specs(audio):
    # Supplier metadata must not become a public result field.
    private_tracks = [dict(track, private_key="private") for track in audio]
    info = dict(size=64, width=720, height=576, aspect_ratio="3:4", rotation=270, codec="h264",
                duration_ms=5000, frames=120, output_count=1, audio_tracks=private_tracks)
    ref = dict(store_id="store", artifact_id="asset", version_id="version")
    output = dict(content_ref=ref, sha256="a"*64, info=info)
    record = Mock(service="muse", request={"route": "muse"}, status="succeeded", delivery=None,
                  runtime_stage="muse_registered", artifact_id="vfa1_version",
                  provider_state=dict(content_ref=ref, muse_outputs=[output]),
                  media=dict(info, sha256=output["sha256"], mime="video/mp4"))
    with patch("app.film_archive._resolve_version") as resolve:
        media = muse.registered_result(record)["media"]
        assert media["audio_tracks"] == audio
        for key in ("aspect_ratio", "rotation", "codec"):
            assert media[key] == info[key]
        resolve.reset_mock()
        for key, value in [("aspect_ratio", "4:3"), ("rotation", 0), ("codec", "vp9"),
                           ("audio_tracks", None), ("output_count", True),
                           ("audio_tracks", [dict(codec="aac", channels=1, frames=235)]),
                           ("audio_tracks", [] if audio else [dict(codec="aac", channels=2, frames=235)])]:
            with patch.object(record, "media", dict(record.media, **{key: value})):
                with pytest.raises(ValueError, match="result_not_ready"):
                    muse.registered_result(record)
        resolve.assert_not_called()


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("configured", [False, True])
def test_dashboard_muse_is_owner_only_after_restart(tmp_path, monkeypatch, legacy, configured):
    from app import dashboard
    from app.tasks import TaskStore

    owner = dict(organization_id="org", user_id="owner")
    peer = dict(owner, user_id="peer")
    store = TaskStore(tmp_path)
    ids = []
    for i, actor in enumerate((owner, peer, {}, dict(owner, organization_id="other"))):
        with store.exclusive():
            rec = store.create(project_id="project", idempotency_key=str(i), input_digest="a" * 64,
                               request=dict(route="muse", model="muse-video-2"), status="queued",
                               runtime_task_id=None, authority=actor)
        if legacy:
            store.update(rec, service="h3")
        ids.append(rec.video_task_id)
    restored = TaskStore(tmp_path)
    records = [restored.get(tid) for tid in ids]
    dash = object.__new__(dashboard.Dashboard)
    dash.executor = Mock()
    monkeypatch.setenv("VIDEO_PROJECT_SERVICE_URL", "https://offline.invalid" if configured else "")
    monkeypatch.setenv("VIDEO_PROJECT_SERVICE_TOKEN", "test-only" if configured else "")
    with patch.object(dashboard, "delivery_authorize") as auth:
        for caller, expected in ((owner, records[:1]), (peer, records[1:2]), ({}, [])):
            token = dashboard.CALLER.set(caller)
            try:
                auth.return_value = caller
                assert dash._filter_authorized_records(records) == expected
                assert dash._filter_authorized_records(records[::-1]) == expected
                for rec in records:
                    for write in (True, False):
                        if rec in expected:
                            dash._authorize_record_for_caller(rec, require_write=write)
                            auth.assert_called_with(dash.executor.client, "project", require_write=write)
                        else:
                            with pytest.raises(PermissionError):
                                dash._authorize_record_for_caller(rec, require_write=write)
                auth.side_effect = PermissionError("revoked")
                assert dash._filter_authorized_records(records) == []
                auth.side_effect = None
            finally:
                dashboard.CALLER.reset(token)


@pytest.mark.parametrize("legacy", [False, True])
def test_dashboard_muse_recovery_and_cleanup_leave_original_task(tmp_path, legacy):
    from app import dashboard
    from app.tasks import TaskConflict, TaskStore

    store = TaskStore(tmp_path)
    with store.exclusive():
        rec = store.create(project_id="project", idempotency_key="pending", input_digest="a" * 64,
                           request=dict(route="muse", model="muse-video-2"), status="queued",
                           runtime_task_id="", authority=dict(organization_id="org", user_id="owner"))
    if legacy:
        rec = store.update(rec, service="h3")
    restored = TaskStore(tmp_path)
    dash = object.__new__(dashboard.Dashboard)
    dash.executor = Mock(tasks=restored)
    dash.records = lambda: [restored.get(rec.video_task_id)]
    prior = restored.get(rec.video_task_id)
    dash.recover_incomplete_submissions()
    assert restored.get(rec.video_task_id).status == prior.status == "queued"
    assert not dashboard._is_cleanup_unknown_record(prior, timeout_seconds=-1)
    for state, phase in (("queued", "muse_queued"), ("running", "muse_acceptance_unknown"),
                         ("running", "muse_collection_failed"), ("succeeded", "muse_registered")):
        current = restored.update(rec, status=state, runtime_stage=phase)
        with pytest.raises(TaskConflict, match="generation_order_retained"):
            restored.delete_task(rec.video_task_id, allow_cleanup_unknown=True)
        assert restored.find_idempotency("project", "pending", unique=True).video_task_id == current.video_task_id


def test_dashboard_muse_peer_cannot_open_task_or_media(tmp_path, monkeypatch):
    import httpx
    from starlette.applications import Starlette
    from starlette.testclient import TestClient
    from app.artifact_output import uuid7
    from app.artifacts import ArtifactStore
    from app.dashboard import Dashboard
    from app.executor import VideoExecutor
    from app.tasks import TaskStore

    monkeypatch.setenv("STUDIO_APP_VIDEO_MCP_TOKEN", "test-only")
    monkeypatch.setenv("VIDEO_PROJECT_SERVICE_TOKEN", "project-test")
    monkeypatch.setenv("VIDEO_PROJECT_SERVICE_URL", "https://offline.invalid")
    owner = dict(organization_id=uuid7(), user_id=uuid7())
    tasks = TaskStore(tmp_path)
    with tasks.exclusive():
        record = tasks.create(project_id=uuid7(), idempotency_key="private", input_digest="a" * 64,
                              request=dict(route="muse", model="muse-video-2", prompt="private lake"),
                              status="queued", runtime_task_id="", authority=owner)
    headers = {"Authorization": "Bearer test-only", "X-Organization-Id": owner["organization_id"],
               "X-User-Id": owner["user_id"]}
    peer = {**headers, "X-User-Id": uuid7()}
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={}))) as transport:
        artifacts = ArtifactStore(tmp_path)
        dash = Dashboard(VideoExecutor(artifacts, tasks, transport))
        app = Starlette(routes=dash.routes())
        app.state.tasks, app.state.artifacts = tasks, artifacts
        app.add_middleware(server.BearerAuthMiddleware)
        with TestClient(app) as client:
            url = "/api/tasks/" + record.video_task_id
            assert client.get(url, headers=headers).status_code == 200
            for suffix in ("", "/thumbnail", "/video-chunk/0", "/receipt", "/order/original"):
                result = client.get(url + suffix, headers=peer)
                assert result.status_code in (403, 404), (suffix, result.status_code)
                assert "private lake" not in result.text
