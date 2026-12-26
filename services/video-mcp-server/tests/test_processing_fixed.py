"""Independent processing uses the registered source and returns only a final version."""
import asyncio
import hashlib
import json
import shutil
import subprocess
from types import SimpleNamespace

import httpx
import pytest

from app import film_archive, operator_forward, server, tela_inputs
from app.artifact_output import uuid7
from app.artifacts import ArtifactStore


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
@pytest.mark.parametrize("operation,chain", [
    ("depth", ["depth"]), ("interpolate", ["postprocess_rife"]),
    ("regenerate_2k", ["regenerate_2k"]), ("regenerate_2k", ["regenerate_2k", "postprocess_rife"])])
def test_processing_fixed(tmp_path, monkeypatch, operation, chain):
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_URL", "https://station.invalid")
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_TOKEN", "x"*40)
    monkeypatch.setenv("VIDEO_ENGINE_CLUSTER_MCP_URL", "https://engine.invalid/mcp")
    project, user, org = uuid7(), uuid7(), uuid7()
    task = "vec-20261226000000-0001"
    actor = dict(user_id=user, organization_id=org)
    store = ArtifactStore(tmp_path)
    monkeypatch.setattr(server, "executor", SimpleNamespace(client=None, artifacts=store, tasks=None))
    monkeypatch.setattr(server, "_is_task_nsfw", lambda _: False)
    monkeypatch.setattr(server, "authorize", lambda *a, **kw: actor)
    monkeypatch.setattr("app.delivery.authorize", lambda *a, **kw: actor)

    def clip(color):
        return subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
            f"color={color}:s=128x72:d=1:r=24", "-c:v", "libx264", "-threads", "1",
            "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "pipe:1"])

    def version(raw, run):
        return dict(artifact_id=uuid7(), store_id=uuid7(), version_id=uuid7(), organization_id=org,
                    created_by=user, size=len(raw), mime="video/mp4", sha256=hashlib.sha256(raw).hexdigest(),
                    source=dict(kind="task_output", service_id="video", run_id=run, project_id=project))

    original, final = clip("blue"), clip("green")
    if operation == "regenerate_2k":
        from app.executor import VideoExecutor
        from app.tasks import TaskStore
        executor = VideoExecutor(store, TaskStore(tmp_path), None)
        monkeypatch.setattr(server, "executor", executor)
        for capability in ("regenerate_capability", "capability"):
            monkeypatch.setattr(executor.delivery, capability, lambda: dict(configured=True, readiness="ready"))
        original = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
            "color=blue:s=1344x768:r=24", "-frames:v", "124", "-c:v", "libx264", "-threads", "2",
            "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "pipe:1"])
    src, out = version(original, uuid7()), version(final, task)
    source, fixed = ("vfa1_" + v["version_id"] for v in (src, out))
    saved = store.create_from_chunks(project_id=project, operation="videoh3." + chain[-1],
        filename="out.mp4", media_type="video/mp4", chunks=[final])
    downloads, posts, puts, writes = [], [], [], []
    upload = uuid7()
    ledger = {}

    def station(req):
        path = req.url.path
        if path.endswith("/resolve"):
            assert req.headers["X-Project-Id"] == project
            vid = json.loads(req.content)["artifact_id"]
            assert vid in (source, fixed)
            return httpx.Response(200, json=src if vid == source else out)
        if path.endswith("/generation-originals"):
            args = json.loads(req.content)["upload"]
            assert args["source"] == out["source"] and args["sha256"] == out["sha256"]
            writes.append(args["write_id"])
            return httpx.Response(200, json=dict(out, upload_id=upload, state="committed" if puts else "prepared"))
        if path.endswith("/commit"):
            if not puts:
                return httpx.Response(409, json=dict(code="CONTENT_NOT_READY"))
            if len(writes) == 1:
                raise httpx.ReadTimeout("lost response")
            return httpx.Response(200, json=out)
        if req.method == "PUT":
            assert req.content == final
            puts.append(path)
            return httpx.Response(200)
        assert path.endswith("/content") and req.method == "GET"
        downloads.append(path)
        return httpx.Response(200, content=original if source in path else final, headers={"Content-Type": "video/mp4"})

    def operator(req):
        if req.method == "GET":
            assert req.url.path.endswith("/" + task)
            return httpx.Response(200, json=ledger)
        call = json.loads(req.content)["params"]
        args = call["arguments"]
        assert args["fixed_source_id"] == source and args["source_artifact_id"].startswith("art_")
        assert args["request_id"] == "same"
        posts.append(args)
        reply = dict(task_id=task, status="succeeded", output_artifact_id=saved.artifact_id,
                     download_path="/private", stage_outputs={"private": True})
        return httpx.Response(200, json=dict(result=dict(structuredContent=reply)))

    for mod in (film_archive, tela_inputs):
        monkeypatch.setattr(mod, "_client", lambda: httpx.Client(transport=httpx.MockTransport(station)))
    base = "video." + operation
    def call(name, **args):
        token = server.CALLER.set(actor)
        try:
            return asyncio.run(server.mcp.call_tool(name, args))
        finally:
            server.CALLER.reset(token)

    with httpx.Client(transport=httpx.MockTransport(operator)) as client:
        monkeypatch.setattr(operator_forward, "_client", client)
        args = dict(source_artifact_id=source, project_id=project, idempotency_key="same")
        if len(chain) == 2:
            args["postprocess"] = {"interpolate": {"profile": "rife_2x"}}
        assert call(base, **dict(args, source_artifact_id=saved.artifact_id)).is_error
        if operation == "depth":
            invalid = call(base, **dict(args, output_format="npz"))
            assert invalid.is_error and invalid.structured_content["error"]["code"] == "unsupported_output_format"
        assert not posts and not downloads
        if operation == "regenerate_2k":
            args.update(prompt="blue", grid_mode="exact_2x")
            pre = {k: v for k, v in args.items() if k != "idempotency_key"}
            assert call("video.preflight", **dict(pre, source_artifact_id=saved.artifact_id)).is_error
            quote = call("video.preflight", **pre)
            assert not quote.is_error, quote.content
            assert "art_" not in str(quote) and "input_digest" not in str(quote)
            assert quote.structured_content["source_artifact_id"] == source
            assert quote.structured_content["resolved_output"]["width"] == 2688
            assert len(downloads) == 1 and not posts
        for name in (base, base + ".generate"):
            reply = call(name, **args)
            assert not reply.is_error, reply.content
            assert reply.structured_content["task_id"] == task
            assert "art_" not in str(reply) and "private" not in str(reply)
        assert len(downloads) == 1 and posts[0] == posts[1]
        native = posts[0]["source_artifact_id"]
        stages = dict(output_sha256=out["sha256"], media=dict(sha256=out["sha256"], size=len(final)))
        prev = src["sha256"]
        for stage in chain:
            last = stage == chain[-1]
            stages[stage] = saved.artifact_id if last else "art_" + "a"*32
            stages[stage + "_input_sha256"] = prev
            prev = stages[stage + "_sha256"] = out["sha256"] if last else "b"*64
        params = dict(source_artifact_id=native, output_format="mp4")
        if len(chain) == 2:
            params["postprocess"] = dict(rife=dict(target_fps_num=48, target_fps_den=1))
        ledger.update(taskId=task, projectId=project, userId=user, organizationId=org, source="mcp",
                      appId="video-engine-cluster", tool=operator_forward.CANONICAL_TOOLS[base], params=params,
                      status="succeeded", stage="completed", createdAt="now", updatedAt="now",
                      outputArtifactId=saved.artifact_id, stageOutputs=stages, inputArtifactId=native,
                      fixedInputs=dict(source=source))
        assert call("video.result", task_id=task).is_error
        ledger["archiveOnResult"] = True
        stages[chain[0]+"_input_sha256"] = "c"*64
        assert call("video.result", task_id=task).is_error
        stages[chain[0]+"_input_sha256"] = src["sha256"]
        assert call(base+".preview", video_task_id=task).is_error
        wrong = "video.depth" if operation != "depth" else "video.interpolate"
        assert call(wrong+".result", video_task_id=task).is_error
        assert not writes
        assert call(base+".result", video_task_id=task).is_error
        assert len(puts) == 1
        store.content_path(saved).rename(tmp_path/"offline.mp4")
        result = call("video.result", task_id=task)
        assert not result.is_error, result.content
        assert result.structured_content["artifact_id"] == fixed
        assert call(base+".result", video_task_id=task).structured_content == result.structured_content
        assert len(writes) == 2 and writes[0] == writes[1]
        assert len(puts) == 1 and len(downloads) == 2 and len(posts) == 2
        stages[chain[0]+"_input_sha256"] = "c"*64
        assert call("video.result", task_id=task).is_error
        assert len(writes) == 2 and len(downloads) == 2
