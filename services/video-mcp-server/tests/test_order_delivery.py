import base64
import hashlib
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import json
import httpx
from app.artifact_output import uuid7

from app.dashboard import Dashboard
from app.generation_orders import snapshot, revalidate
from app.order_delivery import correct, order_receipt, read_legacy_correction, fingerprint, corrected_path
from app.tasks import TaskConflict, TaskStore


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="media tools required")
@pytest.mark.parametrize("method", ["pad", "stretch"])
def test_original_and_verified_correction(tmp_path, method, monkeypatch):
    original = tmp_path / "source.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
                    "color=red:size=1916x1080:rate=24:duration=1", "-c:v", "libx264", "-threads", "2",
                    str(original)], check=True)
    digest = fingerprint(original)
    tasks = TaskStore(tmp_path)
    req = dict(route="higgsfield", aspect_ratio="16:9", resolution="1080p", duration_seconds=1, model="kling")
    record = tasks.create(project_id="demo", request=req, idempotency_key="one", input_digest="same",
                          status="failed", runtime_task_id="remote",
                          provider_state={"content_ref":{"version_id":"original-version"}})
    record = tasks.update(record, runtime_stage="original_only", media=dict(width=1916, height=1080,
        sha256=digest, duration_ms=1000, frame_rate=24, integrity="passed", validation="mismatch"))
    original_id, corrected_id, upload_id, aid, store = [uuid7() for _ in range(5)]
    actor = dict(organization_id=uuid7(), user_id=uuid7())
    record = tasks.update(record, authority=actor, media=dict(record.media, size=original.stat().st_size),
                          provider_state={"content_ref":{"version_id":original_id}})
    adapter = SimpleNamespace(content_path=Mock(return_value=original), executor=SimpleNamespace(tasks=tasks),
                              verified_version=Mock(return_value="vfa1_"+original_id))
    record = revalidate(adapter, record, "b"*32)
    facts = snapshot(record)
    assert facts["delivery"] == "original_only" and facts["measured"]["ratio_error_px"] == 4
    assert facts["target_width"] == 1920
    body = dict(method=method, source_sha256=digest, operation_id="a"*32)
    task_id = record.video_task_id
    with pytest.raises(TaskConflict):
        correct(adapter, task_id, dict(body, source_sha256="0"*64))
    original_bytes = original.read_bytes()
    original.rename(tmp_path/"offline.mp4")
    adapter.content_path.side_effect = AssertionError("no local original")
    prepares, puts, gets = [], [], []

    def station(req):
        assert req.headers["X-User-Id"] == actor["user_id"]
        path = req.url.path
        if path.endswith("/media/vfa1_"+original_id+"/content"):
            gets.append(path)
            return httpx.Response(200, content=original_bytes)
        if path.endswith("/generation-originals"):
            value = json.loads(req.content)
            assert value["output_id"] == "1"
            upload = value["upload"]
            assert upload["source"] == dict(kind="task_output", service_id="video",
                                            project_id=record.project_id, run_id=record.order_id)
            prepares.append(upload)
            return httpx.Response(200, json=dict(state="committed" if puts else "prepared",
                                 upload_id=upload_id, artifact_id=aid, version_id=corrected_id))
        if path.endswith("/"+upload_id+"/commit"):
            if not puts:
                return httpx.Response(409, json=dict(code="CONTENT_NOT_READY"))
            if len(prepares) == 1:
                raise httpx.ReadTimeout("lost commit")
            return httpx.Response(200, json=dict(prepares[0], organization_id=actor["organization_id"],
                created_by=actor["user_id"], store_id=store, artifact_id=aid, version_id=corrected_id))
        if req.method == "PUT":
            puts.append(req.content)
            return httpx.Response(200)
        assert path.endswith("/media/vfa1_"+corrected_id+"/content")
        return httpx.Response(200, content=puts[0], headers={"content-type":"video/mp4"})

    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_URL","https://station.invalid")
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_TOKEN","s"*48)
    monkeypatch.setattr("app.image_source._client", lambda: httpx.Client(transport=httpx.MockTransport(station)))
    adapter.content_path.side_effect = ValueError("media_integrity_failed")
    adapter.authorize_record = Mock(return_value=actor)
    record = revalidate(adapter, record, "e"*32)
    assert len(gets) == 1 and not list(tmp_path.rglob("verified.mp4"))
    gets.clear()
    adapter.content_path.side_effect = AssertionError("no local original")
    with pytest.raises(httpx.ReadTimeout):
        correct(adapter, task_id, body)
    pending = tasks.get(task_id)
    assert not snapshot(pending)["correction"]
    corrected_path(tasks, pending, prepares[0]["sha256"]).rename(tmp_path/"offline-correction.mp4")
    with pytest.raises(TaskConflict):
        correct(adapter, task_id, dict(body,method="pad" if method=="stretch" else "stretch"))
    result = correct(adapter, task_id, body)
    assert len(gets) == len(puts) == 1 and len(prepares) == 2 and prepares[0] == prepares[1]
    derived = result["correction"]
    assert derived["width"] == 1920 and derived["height"] == 1080 and derived["sha256"] != digest
    assert derived["artifact_id"] == "vfa1_"+corrected_id
    assert correct(adapter, task_id, body) == result
    with pytest.raises(TaskConflict):
        correct(adapter, task_id, dict(body, operation_id="c"*32))
    current = TaskStore(tmp_path).get(task_id)
    assert current.media == record.media and fingerprint(tmp_path/"offline.mp4") == digest
    assert len(current.order_events) == len(record.order_events)+1
    assert snapshot(current)["delivery"] == "original_only"
    for version, sha in [("original",digest), ("corrected",derived["sha256"])]:
        assert order_receipt(adapter,current,version)["sha256"] == sha
        with pytest.raises(ValueError):
            read_legacy_correction(adapter, current, dict(version=version,sha256=sha,index=0), Dashboard._read_media_chunk)
    # Historical, unregistered corrections remain read-only.
    old = dict(derived)
    del old["artifact_id"]
    legacy = current.model_copy(update={"order_events":[old]})
    path = corrected_path(tasks, current, derived["sha256"])
    path.write_bytes(puts[0])
    args = dict(version="corrected", sha256=derived["sha256"], index=0)
    data = read_legacy_correction(adapter, legacy, args, Dashboard._read_media_chunk)
    assert hashlib.sha256(base64.b64decode(data["data_b64"])).hexdigest() == derived["sha256"]
    path.write_bytes(b"bad")
    with pytest.raises(ValueError):
        read_legacy_correction(adapter, legacy, args, Dashboard._read_media_chunk)
    adapter.verified_version.side_effect = PermissionError
    for role in ("original","corrected"):
        with pytest.raises(PermissionError):
            order_receipt(adapter, current, role)
