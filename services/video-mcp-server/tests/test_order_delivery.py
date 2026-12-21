import base64
import hashlib
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.dashboard import Dashboard
from app.generation_orders import snapshot, revalidate
from app.order_delivery import correct, read_chunk, fingerprint, corrected_path
from app.tasks import TaskConflict, TaskStore


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="media tools required")
@pytest.mark.parametrize("method", ["pad", "stretch"])
def test_original_and_verified_correction(tmp_path, method):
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
    adapter = SimpleNamespace(content_path=Mock(return_value=original), executor=SimpleNamespace(tasks=tasks))
    record = revalidate(adapter, record, "b"*32)
    facts = snapshot(record)
    assert facts["delivery"] == "original_only" and facts["measured"]["ratio_error_px"] == 4
    assert facts["target_width"] == 1920
    body = dict(method=method, source_sha256=digest, operation_id="a"*32)
    task_id = record.video_task_id
    with pytest.raises(TaskConflict):
        correct(adapter, task_id, dict(body, source_sha256="0"*64))
    result = correct(adapter, task_id, body)
    derived = result["correction"]
    assert derived["width"] == 1920 and derived["height"] == 1080 and derived["sha256"] != digest
    assert correct(adapter, task_id, body) == result
    with pytest.raises(TaskConflict):
        correct(adapter, task_id, dict(body, operation_id="c"*32))
    current = TaskStore(tmp_path).get(task_id)
    assert current.media == record.media and fingerprint(original) == digest
    assert len(current.order_events) == len(record.order_events)+1
    for version, sha in [("original",digest), ("corrected",derived["sha256"])]:
        data = read_chunk(adapter, current, dict(version=version, sha256=sha, index=0), Dashboard._read_media_chunk)
        assert hashlib.sha256(base64.b64decode(data["data_b64"])).hexdigest() == sha
    corrected_path(tasks, current, derived["sha256"]).write_bytes(b"bad")
    with pytest.raises(ValueError):
        read_chunk(adapter, current, dict(version="corrected", sha256=derived["sha256"], index=0),
                   Dashboard._read_media_chunk)
    assert fingerprint(original) == digest
