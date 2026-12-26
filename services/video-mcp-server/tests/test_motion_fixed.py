"""Fixed motion roles, validation-only admission and independent result receipts."""
import asyncio
import hashlib
import json
from types import SimpleNamespace

import httpx
import pytest

from app import motion_fixed, operator_forward, server, tela_inputs
from app.artifacts import ArtifactStore
from app.artifact_output import uuid7


def test_motion_roles_and_admission(monkeypatch, tmp_path):
    project, user, org = uuid7(), uuid7(), uuid7()
    actor = dict(user_id=user, organization_id=org)
    assets, reads, calls = {}, [], []
    ratings = SimpleNamespace(is_nsfw=lambda *a, **kw: False)
    monkeypatch.setattr(server, "_active_ratings", lambda: ratings)
    monkeypatch.setattr(server, "executor", SimpleNamespace(artifacts=ArtifactStore(tmp_path), client=None))
    monkeypatch.setattr(server, "authorize", lambda *a: actor)
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_URL", "https://station.invalid")
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_TOKEN", "test")
    fixed = {}
    for field in motion_fixed.FIELDS:
        vid = uuid7()
        fixed[field] = key = "vfa1_" + vid
        raw = field.encode()
        mime = "video/mp4" if field == "source_artifact_id" else "image/png"
        assets[key] = (dict(store_id=uuid7(), artifact_id=uuid7(), version_id=vid, organization_id=org,
                       source=dict(project_id=project), size=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                       mime=mime), raw)

    def station(req):
        if req.method == "POST":
            return httpx.Response(200, json=assets[json.loads(req.content)["artifact_id"]][0])
        key = req.url.path.split("/")[-2]
        reads.append(key)
        meta, raw = assets[key]
        return httpx.Response(200, content=raw, headers={"Content-Type": meta["mime"]})

    def preflight(payload, **kw):
        calls.append(payload)
        return dict(status="unavailable", can_submit=False, blocked_reason="RECIPE_NOT_READY",
                    source_media=dict(frames=336, path="private"), private=payload)

    def submit(alias, payload, **kw):
        calls.append(payload)
        return dict(status="queued", task_id="hmt-20261226000000-0001", download_path="private",
                    stage_outputs=payload)

    monkeypatch.setattr(tela_inputs, "_client", lambda: httpx.Client(transport=httpx.MockTransport(station)))
    monkeypatch.setattr(operator_forward, "motion_preflight", preflight)
    monkeypatch.setattr(operator_forward, "forward", submit)

    def call(name, args):
        reply = asyncio.run(server.mcp.call_tool("video." + name, args))
        assert "private" not in reply.content[0].text and "art_" not in reply.content[0].text
        assert json.loads(reply.content[0].text) == reply.structured_content
        return reply

    args = dict(project_id=project, environment_mode="reference_image", **fixed)
    pre = dict(args, operation="motion_transfer")
    assert call("preflight", dict(pre, outfit_image_artifact_id="art_local")).is_error
    assert call("preflight", dict(pre, environment_mode="model_default")).is_error
    assert not reads and not calls
    info = call("preflight", pre).structured_content
    assert info["can_submit"] is False and info["blocked_reason"] == "RECIPE_NOT_READY"
    assert info["source_media"] == dict(frames=336)
    args["idempotency_key"] = "same"
    for _ in range(2):
        assert call("motion_transfer", args).structured_content["status"] == "queued"
    assert calls[1] == calls[2] == dict(calls[0], fixed_motion_inputs=fixed)
    assert len(reads) == 4
    params = dict(calls[0], input_sha256={k: assets[v][0]["sha256"] for k, v in fixed.items()})
    for role in ("character_image_artifact_id", "outfit_image_artifact_id"):
        params[role] = calls[0]["environment_image_artifact_id"]
        with pytest.raises(ValueError, match="identity_mismatch"):
            motion_fixed.bind(server.executor.artifacts, ratings, actor, project, fixed, params=params)
        params[role] = calls[0][role]
    params["input_sha256"]["source_artifact_id"] = "0"*64
    with pytest.raises(ValueError, match="motion_input_mismatch"):
        motion_fixed.bind(server.executor.artifacts, ratings, actor, project, fixed, params=params)
    assert len(reads) == 4


    # The swap adapter accepts exactly two roles and enforces the runtime options.
    monkeypatch.setenv("H3_CHARSWAP_OPERATOR_MCP_URL", "https://swap.invalid/mcp")
    pair = {k: fixed[k] for k in ("source_artifact_id", "character_image_artifact_id")}
    swap = dict(pair, project_id=project, prompt="replace the actor")
    quote = call("preflight", dict(swap, route="character_swap")).structured_content
    assert quote["readiness"] == "operator_managed" and not quote["gpu_verified"]
    assert quote["character_image_artifact_id"] == pair["character_image_artifact_id"]
    for invalid in (dict(seed_mode="random"), dict(lora_strength=1.5), dict(prompt="<Picture 2>"),
                    dict(source_artifact_id="art_local"), dict(audio_artifact_id="art_local")):
        assert call("preflight", dict(swap, route="character_swap", **invalid)).is_error
    assert len(calls) == 3
    for name in ("character_swap", "character_swap.generate"):
        assert call(name, dict(swap, idempotency_key="swap")).structured_content["status"] == "queued"
    assert calls[3] == calls[4] and calls[3]["fixed_swap_inputs"] == pair
    assert len(reads) == 4


@pytest.mark.parametrize("swap", [False, True])
def test_two_receipts_recover_without_reupload(tmp_path, monkeypatch, swap):
    import subprocess
    from app import film_archive, h3_history, delivery
    store = ArtifactStore(tmp_path)
    user, org, project = uuid7(), uuid7(), uuid7()
    task = ("hcs" if swap else "hmt") + "-20261226000000-0001"
    role_key = "preview_artifact_id" if swap else "comparison_artifact_id"
    executor = SimpleNamespace(client=None, artifacts=store, tasks=None)
    actor = dict(user_id=user, organization_id=org)
    monkeypatch.setattr(delivery, "authorize", lambda *a, **kw: actor)
    monkeypatch.setattr(server, "_active_ratings", lambda: None)
    monkeypatch.setattr(motion_fixed, "bind", lambda *a, **kw: None)
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_URL", "https://station.invalid")
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_TOKEN", "test")
    fixed = {k: "vfa1_" + uuid7() for k in ("source_artifact_id", "character_image_artifact_id")}
    params = dict(source_artifact_id="art_" + "a"*32, character_image_artifact_id="art_" + "b"*32,
                  resolved_recipe="hmt-14s-v2", station_inputs=True)
    stages, outputs = {}, {}
    for role, color in (("output", "green"), ("comparison", "blue")):
        raw = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
            f"color={color}:s=128x72:d=1:r=24", "-c:v", "libx264", "-threads", "1",
            "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "pipe:1"])
        asset = store.create_from_chunks(project_id=project, operation=("h3charswap." if swap else "h3motion.") + role, filename=role+".mp4",
                                         media_type="video/mp4", chunks=[raw])
        outputs[role] = asset
        stages[role+"_sha256"] = asset.sha256
        stages[role+"_size"] = asset.size
    stages.update(motion_transfer=outputs["output"].artifact_id, comparison_artifact_id=asset.artifact_id)
    row = dict(source="mcp", appId=operator_forward.MOTION_TRANSFER, tool="h3motion.transfer", taskId=task,
               projectId=project, userId=user, organizationId=org, params=params, fixedInputs=fixed,
               archivePending=True, archiveOnResult=True, stage="completed", status="succeeded", createdAt="now",
               updatedAt="now", stageOutputs=stages, inputArtifactId=params["source_artifact_id"],
               outputArtifactId=stages["motion_transfer"])
    if swap:
        row.update(appId=operator_forward.CHARSWAP, tool="h3charswap.swap")
        stages["character_swap"] = stages.pop("motion_transfer")
        params.pop("resolved_recipe")
        params["input_sha256"] = {k: "a"*64 for k in fixed}
        assert motion_fixed.project_record(row, user, swap=True) is None
        stages["input_sha256"] = dict(params["input_sha256"])
    assert motion_fixed.project_record(dict(row, fixedComparisonId="partial"), user, swap=swap) is None
    assert motion_fixed.project_record(row, "other", swap=swap) is None
    assert motion_fixed.project_record(dict(row, archiveOnResult=False), user, swap=swap) is None
    monkeypatch.setattr(h3_history, "get", lambda *a, **kw: motion_fixed.project_record(row, user, swap=swap))
    versions, writes, puts = {}, [], []

    def upload(client, owner, job, path):
        assert job["task"] == task
        slot = dict(job).get("output_id", "0")
        writes.append((slot, job["write_id"]))
        if slot not in versions:
            assert path().is_file()
            puts.append(slot)
            versions[slot] = dict(artifact_id=uuid7(), version_id=uuid7(), store_id=uuid7(), mime="video/mp4",
                size=job["size"], sha256=job["sha256"], created_by=user, organization_id=org,
                source=dict(kind="task_output", service_id="video", project_id=project, run_id=task))
            if slot == "1":
                raise httpx.ReadTimeout("lost comparison commit")
        return versions[slot]

    def resolve(req):
        key = json.loads(req.content)["artifact_id"]
        return httpx.Response(200, json=next(v for v in versions.values() if "vfa1_"+v["version_id"] == key))

    monkeypatch.setattr(film_archive, "upload", upload)
    monkeypatch.setattr(film_archive, "_client", lambda: httpx.Client(transport=httpx.MockTransport(resolve)))
    with pytest.raises(httpx.ReadTimeout):
        film_archive.h3_result(executor, task, lambda _: False)
    for role, asset in outputs.items():
        store.content_path(asset).rename(tmp_path / (role+".mp4"))
    result = film_archive.h3_result(executor, task, lambda _: False)
    assert result["artifact_id"] == "vfa1_"+versions["0"]["version_id"]
    assert result[role_key] == "vfa1_"+versions["1"]["version_id"]
    assert len(writes) == 3 and writes[1] == writes[2] and puts == ["0", "1"]
    row.update(archivePending=False, fixedMediaId=result["artifact_id"], fixedComparisonId=result[role_key])
    executor.artifacts = ArtifactStore(tmp_path / "cold")
    assert film_archive.h3_result(executor, task, lambda _: False) == result
    assert len(writes) == 3
