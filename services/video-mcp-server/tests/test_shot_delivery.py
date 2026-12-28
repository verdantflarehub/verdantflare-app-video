"""Offline MCP calls with a local cache, mock Station, real image and MP4 decoders."""
import asyncio
import hashlib
import io
import json
import shutil
import subprocess
from types import SimpleNamespace

import httpx
from PIL import Image
import pytest

from app import delivery, film_archive, frame_inputs, h3_history, image_source, result_inspection, server
from app.artifact_output import uuid7
from app.artifacts import ArtifactStore
from app.executor import VideoExecutor
from app.tasks import TaskStore

PREPARE = "video.prepare_first_frame"
INSPECT = "video.inspect_result"
TASK = "vec-20261228075351-0371"
SPEC = dict(route="h3-singularity", model="minimax-h3-ref2va", quality_profile="du-0",
            duration_seconds=8, aspect_ratio="9:16")
pytestmark = pytest.mark.skipif(not shutil.which("ffprobe") or not shutil.which("ffmpeg"), reason="requires FFmpeg")


def call(name, args, expected=None):
    reply = asyncio.run(server.mcp.call_tool(name, args))
    value = reply.structured_content
    assert "station.invalid" not in str(value) and "art_" not in str(value)
    if expected:
        assert reply.is_error and value["error"]["code"] == expected, value
    else:
        assert not reply.is_error, value
    return value


@pytest.fixture
def station(tmp_path, monkeypatch):
    actor = dict(user_id=uuid7(), organization_id=uuid7())
    project = uuid7()
    s = SimpleNamespace(project=project, actor=actor, writes={}, versions={}, content={}, puts=0,
                        deny=False, restricted=False, calls=[])
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_URL", "https://station.invalid")
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_TOKEN", "x" * 40)

    def register(raw, mime, run):
        item = dict(artifact_id=uuid7(), version_id=uuid7(), store_id=uuid7(),
                    organization_id=actor["organization_id"], created_by=actor["user_id"],
                    size=len(raw), sha256=hashlib.sha256(raw).hexdigest(), mime=mime,
                    source=dict(kind="task_output", project_id=project, run_id=run,
                                service_id="video" if mime == "video/mp4" else "image"))
        fixed = "vfa1_" + item["version_id"]
        s.versions[fixed], s.content[fixed] = item, raw
        return fixed

    def authorize(client, pid, *, require_write=True):
        s.calls.append(require_write)
        if s.deny or pid != project:
            raise PermissionError("project_access_denied")
        return actor

    def handler(req):
        assert req.headers["X-User-Id"] == actor["user_id"]
        assert req.headers["X-Organization-Id"] == actor["organization_id"]
        path = req.url.path.removeprefix("/v2/artifacts/")
        if path == "media/resolve":
            assert req.headers["X-Project-Id"] == project
            return httpx.Response(200, json=s.versions[json.loads(req.content)["artifact_id"]])
        if path.startswith("media/") and path.endswith("/content"):
            fid = path.split("/")[1]
            assert req.headers["X-Project-Id"] == project
            return httpx.Response(200, headers={"Content-Type": s.versions[fid]["mime"]}, content=s.content[fid])
        if path == "generation-originals":
            meta = json.loads(req.content)["upload"]
            assert meta["mime"] == "image/png" and meta["source"]["project_id"] == project
            meta.pop("write_id")
            run = meta["source"]["run_id"]
            if run not in s.writes:
                ref = dict(upload_id=uuid7(), artifact_id=uuid7(), version_id=uuid7())
                s.writes[run] = ref
                s.versions["vfa1_" + ref["version_id"]] = dict(meta, **ref, store_id=uuid7(),
                    organization_id=actor["organization_id"], created_by=actor["user_id"])
            ref = s.writes[run]
            state = "committed" if "vfa1_" + ref["version_id"] in s.content else "prepared"
            return httpx.Response(200, json=dict(ref, state=state))
        assert path.startswith("uploads/")
        ref, = [v for v in s.writes.values() if v["upload_id"] == path.split("/")[1]]
        fid = "vfa1_" + ref["version_id"]
        if req.method == "PUT":
            assert req.headers["Content-Type"] == "image/png"
            s.puts += 1
            s.content[fid] = req.content
            return httpx.Response(204)
        if fid not in s.content:
            return httpx.Response(409, json={"code": "CONTENT_NOT_READY"})
        return httpx.Response(200, json=s.versions[fid])

    def client():
        return httpx.Client(transport=httpx.MockTransport(handler))

    s.register, s.authorize = register, authorize
    with client() as http:
        s.executor = VideoExecutor(ArtifactStore(tmp_path), TaskStore(tmp_path), http)
        monkeypatch.setattr(server, "executor", s.executor)
        monkeypatch.setattr(delivery, "authorize", authorize)
        monkeypatch.setattr(server, "_active_ratings",
                            lambda: SimpleNamespace(is_nsfw=lambda *a, **kw: s.restricted))
        monkeypatch.setattr(server, "_is_task_nsfw", lambda r: s.restricted)
        for module in (image_source, film_archive):
            monkeypatch.setattr(module, "_client", client)
        yield s


def frame(s, size=(941, 1672)):
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, format="PNG")
    fixed = s.register(buf.getvalue(), "image/png", "imgtask-abcdef0123456789")
    return dict(SPEC, project_id=s.project, artifact_id=fixed, source_sha256=s.versions[fixed]["sha256"])


def normalize(s, fixed):
    refs = [dict(artifact_id=fixed, purpose="first_frame")]
    args = dict(SPEC, project_id=s.project, image_guidance="first_frame", mode="reference_to_video",
                references=dict(images=refs))
    bound = frame_inputs.bind_pair(s.executor, s.authorize, args, frame_inputs.frame_pair(args))
    bound.pop("mode")
    return s.executor._normalize(**bound, prompt="Test first frame")[0]


@pytest.mark.parametrize("choice", ["pad", "center_crop"])
def test_e01_requires_current_creative_choice_and_strict_preflight(station, choice):
    s = station
    args = frame(s)
    original = args["artifact_id"]
    raw = s.content[original]
    with pytest.raises(ValueError, match="first_frame_canvas_mismatch"):
        normalize(s, original)
    plan = call(PREPARE, args)
    assert plan["status"] == "decision_required" and "artifact_id" not in plan
    assert plan["resolved_output"]["frames"] == 192
    assert plan["options"]["center_crop"] == dict(resized=[768, 1365], top=10, bottom=11, left=0, right=0)
    assert plan["options"]["pad"] == dict(resized=[756, 1344], top=0, bottom=0, left=6, right=6, fill="#000000")
    call(PREPARE, dict(args, fit=choice), "frame_decision_mismatch")
    accepted = dict(args, fit=choice, decision_ref="edit-r2", plan_digest=plan["plan_digest"])
    call(PREPARE, dict(accepted, duration_seconds=9), "frame_decision_mismatch")
    call(PREPARE, dict(accepted, artifact_id=frame(s)["artifact_id"]), "frame_decision_mismatch")
    assert not s.writes
    ready = call(PREPARE, accepted)
    assert call(PREPARE, accepted) == ready and len(s.writes) == s.puts == 1
    assert ready["status"] == "ready" and ready["fit"] == choice and all(s.calls)
    derived = ready["artifact_id"]
    assert derived != original and raw == s.content[original]
    assert original[5:] in s.versions[derived]["source"]["run_id"] == ready["derivation_id"]
    assert hashlib.sha256(s.content[derived]).hexdigest() == ready["sha256"]
    with Image.open(io.BytesIO(s.content[derived])) as image:
        assert image.size == (768, 1344)
        assert image.getpixel((0, 0)) == ((0, 0, 0) if choice == "pad" else (255, 255, 255))
    assert normalize(s, derived)["resolved_output"] == plan["resolved_output"]


def test_reuse_same_ratio_and_acl(station):
    s = station
    exact = frame(s, (768, 1344))
    reuse = call(PREPARE, exact)
    assert reuse["fit"] == "reuse" and reuse["artifact_id"] == exact["artifact_id"] and not s.puts
    call(PREPARE, dict(exact, source_sha256="0"*64), "image_source_mismatch")
    call(PREPARE, dict(exact, source_url="https://station.invalid"), "invalid_media_arguments")
    call(PREPARE, dict(exact, force=True), "unsupported_parameter")
    call(PREPARE, dict(exact, duration_seconds=16), "invalid_request")
    s.deny = True
    call(PREPARE, exact, "project_access_denied")
    s.deny, s.restricted = False, True
    call(PREPARE, exact, "project_access_denied")
    s.restricted = False
    small = frame(s, (384, 672))
    resized = call(PREPARE, small)
    assert resized["fit"] == "resize" and resized["artifact_id"] != small["artifact_id"] and s.puts == 1


def result(s, monkeypatch, audio=True):
    inputs = ["-f", "lavfi", "-i", "color=blue:s=128x72:d=1:r=24"]
    if audio:
        inputs += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:d=1", "-c:a", "aac"]
    raw = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", *inputs, "-c:v", "libx264",
                                   "-threads", "1", "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "pipe:1"])
    fixed = s.register(raw, "video/mp4", TASK)
    s.record = SimpleNamespace(video_task_id=TASK, project_id=s.project, service="h3-singularity",
        runtime_route="h3-singularity", status="succeeded", authority=s.actor, artifact_id="private",
        provider_state=dict(archive_on_result=True, fixed_media_id=fixed, archive_stage="generation"),
        media=dict(sha256=hashlib.sha256(raw).hexdigest(), size=len(raw)))
    monkeypatch.setattr(h3_history, "get", lambda *args, **kw: s.record)
    monkeypatch.setattr(film_archive, "archive", lambda *a, **kw: pytest.fail("unexpected write"))
    return dict(project_id=s.project, task_id=TASK, artifact_id=fixed)


@pytest.mark.parametrize("audio", [True, False])
def test_decode_uses_fixed_task_version_and_gives_no_creative_verdict(station, monkeypatch, audio):
    s = station
    args = result(s, monkeypatch, audio)
    report = call(INSPECT, args)
    assert set(report) == {"task_id", "project_id", "artifact_id", "media", "status", "scope"}
    assert report["scope"] == "technical_only" and report["status"] == "inspected"
    m = report["media"]
    assert m["width"] == 128 and m["height"] == 72 and m["frames"] == 24
    assert 0.95 <= m["duration_seconds"] <= 1.2 and 22 <= m["fps"] <= 24
    assert m["decoded"] and m["complete_decode_verified"] and m["has_audio"] == audio and bool(m["audio_streams"]) == audio
    if audio:
        assert m["audio_streams"][0]["decoded_frames"] > 0  # digital silence, no listening claim
    assert not any(s.calls) and not s.writes
    call(INSPECT, dict(args, artifact_id="vfa1_" + uuid7()), "inspection_mismatch")
    s.restricted = True
    call(INSPECT, args, "project_access_denied")
    s.restricted = False
    s.content[args["artifact_id"]] += b"x"
    call(INSPECT, args, "inspection_mismatch")
    s.record.provider_state = {"archive_on_result": True, "archive_pending": True}
    call(INSPECT, args, "result_not_ready")


def test_decode_error_and_unavailable_are_not_no_audio(station, monkeypatch):
    s = station
    args = result(s, monkeypatch)
    fid = args["artifact_id"]
    s.content[fid] = b"broken"
    attrs = dict(sha256=hashlib.sha256(b"broken").hexdigest(), size=6)
    s.record.media.update(attrs)
    s.versions[fid].update(attrs)
    call(INSPECT, args, "inspection_decode_failed")
    monkeypatch.setattr(result_inspection.subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError()))
    call(INSPECT, args, "inspection_unavailable")


def test_adaptive_must_remain_on_same_bucket_and_deny_missing_authority(station):
    s = station
    unstable = dict(frame(s, (1920, 810)), aspect_ratio="adaptive")
    call(PREPARE, unstable, "frame_canvas_unstable")
    stable = dict(frame(s), aspect_ratio="adaptive")
    proposal = call(PREPARE, stable)
    assert proposal["status"] == "decision_required"
    s.deny = True
    call(PREPARE, dict(stable, fit="pad", decision_ref="r2", plan_digest=proposal["plan_digest"]),
         "project_access_denied")
    assert not s.writes


def test_discovery_and_budgets_never_read_or_write_media(station, monkeypatch):
    s = station
    monkeypatch.setattr(server, "authorize", s.authorize)
    args = frame(s)
    registry = {t["name"]: t["inputSchema"] for t in server.registry.tools}
    discovered = {t.name: t.input_schema for t in asyncio.run(server.mcp.list_tools())}
    monkeypatch.setattr(image_source, "_client", lambda: pytest.fail("budget may not touch media"))
    for tool, fields, write in [(PREPARE, args, True), (INSPECT, dict(project_id=s.project, task_id=TASK,
                                                                    artifact_id=args["artifact_id"]), False)]:
        assert registry[tool] == discovered[tool]
        quote = call("video.budget", {"tool": tool, "arguments": fields})
        assert quote["status"] == "free" and not quote["items"]
        assert s.calls.pop() is write
    assert not s.writes


def test_prepared_station_version_reaches_real_mcp_preflight_without_submission(station, monkeypatch):
    from app import operator_forward

    s = station
    spec = frame(s)
    plan = call(PREPARE, spec)
    ready = call(PREPARE, dict(spec, fit="pad", decision_ref="take-1-plan", plan_digest=plan["plan_digest"]))
    request = dict(SPEC, project_id=s.project, mode="reference_to_video", image_guidance="first_frame",
                   prompt="<Picture 1> Test.", references={"images": [
                       dict(artifact_id=ready["artifact_id"], purpose="first_frame")]})
    calls = []

    def control(req):
        calls.append(req.url.path)
        assert req.method == "GET" and req.url.path == "/api/v1/profile"
        return httpx.Response(200, json={"appId": "video-engine-cluster", "stopped": False})

    monkeypatch.setenv("VIDEO_ENGINE_CLUSTER_MCP_URL", "http://control.invalid/mcp")
    monkeypatch.setenv("H3_RUNTIME_ROUTES", json.dumps({"h3-singularity": {"url": "http://unused.invalid"}}))
    monkeypatch.setattr(server, "authorize", s.authorize)
    executor = VideoExecutor(s.executor.artifacts, s.executor.tasks, s.executor.client)
    monkeypatch.setattr(server, "executor", executor)
    token = delivery.CALLER.set(s.actor)
    with httpx.Client(transport=httpx.MockTransport(control)) as client:
        operator_forward.set_client(client)
        try:
            actual = call("video.preflight", request)
        finally:
            delivery.CALLER.reset(token)
            operator_forward.set_client(None)
    assert actual["status"] == "validated" and actual["resolved_output"] == ready["resolved_output"]
    assert actual["reference_mapping"] == [dict(request["references"]["images"][0], role="images", tag="<Picture 1>")]
    assert calls and not list(executor.tasks.root.glob("video_task_*.json"))
