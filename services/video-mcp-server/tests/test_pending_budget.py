from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.providers.google import GoogleVideoAdapter
from app.providers.google_flow import GoogleFlowAdapter
from app.providers.grok import GrokVideoAdapter
from app.providers.higgsfield import HiggsfieldAdapter
from app.tasks import TaskStore


@pytest.fixture(params=[
    ("google", GoogleVideoAdapter, "budget_limit"),
    ("grok", GrokVideoAdapter, "budget_limit"),
    ("google-flow", GoogleFlowAdapter, "budget_limit"),
    ("higgsfield", HiggsfieldAdapter, "price_ceiling"),
])
def pending(request, tmp_path: Path):
    route, adapter, field = request.param
    tasks = TaskStore(tmp_path)
    client = Mock()
    executor = SimpleNamespace(tasks=tasks, client=client)
    provider = adapter(executor)
    if route == "grok":
        provider.channel_mode = True
        provider.download_client.close()
    provider.enabled = True
    actor = {"organization_id": "org", "user_id": "user"}
    if route in ("google-flow", "higgsfield"):
        provider.client.close()
        provider.client = client
        provider.authorize = Mock(return_value=actor)
        provider.token = "test"
    data = {"route": route, "gateway_profile": provider.profile, "endpoint_profile_id": provider.profile}
    state = {"organization_id": "org"}
    (state if route in ("google", "grok") else data)[field] = 0
    task = tasks.create(project_id="demo", idempotency_key="same", input_digest="original",
                        request=data, runtime_task_id="", status="queued", authority=actor,
                        runtime_route=route, provider_state=state)
    if route != "google-flow":
        task = tasks.update(task, runtime_stage="prepared")
    return provider, tasks, client, task, field


def test_old_pending_limit_is_non_retryable_and_does_not_submit(pending):
    provider, tasks, client, task, field = pending
    result = provider.status(task)
    assert result.status == "failed"
    assert result.error["code"] == "unsupported_parameter"
    assert result.error["field"] == field
    assert result.error["retryable"] is False and result.error["accepted"] is False
    assert "video.budget" in result.error["message"]
    original = tasks.find_idempotency("demo", "same")
    assert original.video_task_id == task.video_task_id
    assert original.input_digest == task.input_digest
    assert original.request == task.request and original.provider_state == task.provider_state
    assert provider.status(original).error == result.error
    assert not client.mock_calls


def test_pending_approval_controls_are_not_sent(pending):
    provider, tasks, client, task, field = pending
    # Exercise the order and adapter copies without touching nested crew approvals.
    for key in ("budget", "quote_id", "approval", "approved", "approval_id", "budget_approved"):
        request = dict(task.request)
        state = dict(task.provider_state)
        source = state if field in state else request
        del source[field]
        source[key] = None
        queued = tasks.create(project_id="demo", idempotency_key=key, input_digest=key,
                              request=request, runtime_task_id="", status="queued", authority=task.authority,
                              runtime_route=task.runtime_route, provider_state=state)
        if task.runtime_stage == "prepared":
            queued = tasks.update(queued, runtime_stage="prepared")
        result = provider.status(queued)
        assert result.error["code"] == "unsupported_parameter" and result.error["field"] == key
        assert not result.error["retryable"] and not client.mock_calls


def test_pending_workflow_controls_rejected_before_first_dispatch(pending):
    from app.execution_fields import LIMITS

    provider, tasks, client, task, field = pending
    request, state = dict(task.request), dict(task.provider_state)
    (state if field in state else request).pop(field)
    if task.service == "google-flow":
        request["budget_limit"] = None
    for index, key in enumerate(LIMITS):
        data, adapter = dict(request), dict(state)
        (data if index % 2 == 0 else adapter)["workflow_params"] = {key: None}
        queued = tasks.create(project_id="demo", idempotency_key=key, input_digest=key,
                              request=data, runtime_task_id="", status="queued", authority=task.authority,
                              runtime_route=task.runtime_route, provider_state=adapter)
        if task.runtime_stage == "prepared":
            queued = tasks.update(queued, runtime_stage="prepared")
        result = provider.status(queued)
        assert result.status == "failed" and result.error["code"] == "unsupported_parameter"
        assert result.error["field"] == key and result.error["accepted"] is False
        assert result.request == data and result.provider_state == adapter
        assert not client.mock_calls


def test_unknown_acceptance_only_queries_original(pending):
    provider, tasks, client, task, _ = pending
    task = tasks.update(task, status="running", runtime_stage="submission_unknown",
                        provider_state={**task.provider_state, "submission_intent": True})
    class LookupReached(Exception):
        pass
    client.get.side_effect = LookupReached
    with pytest.raises(LookupReached):
        provider.status(task)
    assert len(client.mock_calls) == 1
    assert client.get.call_args.args[0].endswith("/" + task.video_task_id)
    assert tasks.get(task.video_task_id).status == "running"


def test_stale_pending_view_cannot_overwrite_receipt(pending):
    provider, tasks, client, task, _ = pending
    from app.execution_fields import reject_pending
    current = tasks.update(task, status="running", runtime_stage="submission_unknown",
                           provider_state={**task.provider_state, "submission_intent": True})
    assert reject_pending(tasks, task) == current
    assert tasks.get(task.video_task_id) == current
    assert not client.mock_calls


def test_only_historical_flow_null_means_omitted():
    from app.execution_fields import reject_pending
    old = SimpleNamespace(service="google-flow", provider_state={}, request={"budget_limit": None})
    assert reject_pending(None, old) is None
