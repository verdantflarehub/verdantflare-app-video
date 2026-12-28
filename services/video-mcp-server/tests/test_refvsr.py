import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app import sr_fixed
from app.gpu_lease import SchedulerLeaseClient
from app.processing import ProcessingExecutor
from app.refvsr import MODEL, PROFILE, parameters, verify_result


def adapter():
    return ProcessingExecutor(SimpleNamespace(artifacts=None, tasks=None, _lock=None), "sr")


def test_discovery():
    from app.server import mcp
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    for name in ("video.sr", "video.sr.generate", "video.preflight"):
        props = tools[name].input_schema["properties"]
        assert {"backend", "reference_artifact_ids", "first_frame_artifact_id", "prompt"} <= props.keys()


def test_seedvr_default_and_refvsr_geometry():
    sr = adapter()
    assert sr.validate_parameters(dict(target_width=720, target_height=1280))["seed"] == 666
    assert sr.validate_parameters(PROFILE)["seed"] == 42
    for bad in [dict(backend="seedvr2"), dict(seed=True), dict(target_height=2048), dict(prompt="x"*2001),
                dict(seed=-1), dict(extra=1), dict(target_width=1440.0)]:
        with pytest.raises(ValueError):
            sr.validate_parameters({**PROFILE, **bad})


def test_guides_are_ordered_and_backend_specific():
    ex = SimpleNamespace(processing={"sr": adapter()})
    refs = dict(reference_artifact_ids=["a", "b"], first_frame_artifact_id="opening")
    inputs, target = sr_fixed._prepare(ex, "movie", dict(PROFILE, **refs))
    assert inputs == dict(source="movie", first="opening", reference="a", reference_2="b")
    assert "reference_artifact_ids" not in target
    for bad in [dict(PROFILE, reference_artifact_ids=["a"]*5), dict(PROFILE, reference_artifact_ids="a"),
                dict(target_width=720, target_height=1280, **refs)]:
        with pytest.raises(ValueError):
            sr_fixed._prepare(ex, "movie", bad)


def test_profile_uses_exclusive_physical_gpu():
    c = SchedulerLeaseClient()
    c.flush_pending_releases = Mock()
    c._request = Mock(return_value=(200, {}))
    identity = dict(pod_uid="pod", container_id="container", boot_id="boot", visible_gpu_uuids=["GPU-1"])
    c.acquire("task", "video-refvsr", attempt_id="attempt", runtime_identity=identity)
    body = c._request.call_args.kwargs["json_body"]
    assert (body["priority_class"], body["peak_budget_mib"], body["startup_free_min_mib"]) == ("exclusive_batch", 29696, 28672)
    assert body["consumer_kind"] == "video.refvsr" and body["candidate_gpu_uuids"] == ["GPU-1"]
    with pytest.raises(ValueError):
        c.acquire("task", "video-refvsr", attempt_id="attempt", runtime_identity={})


def test_receipt_never_exports_guide_cache_or_prompt():
    options = dict(parameters(PROFILE), guides={"first": {"artifact_id": "private"}})
    data = dict(input_media=dict(width=720, height=1280, frames=121, frame_rate="7260/301"),
                parameters=options, model=MODEL)
    result = verify_result(options, data)
    assert "private" not in str(result) and "prompt" not in result["parameters"]
    with pytest.raises(ValueError):
        verify_result(options, dict(data, model=dict(MODEL, base_revision="other")))
    with pytest.raises(ValueError):
        verify_result(options, dict(data, parameters=dict(options, guides={})))
