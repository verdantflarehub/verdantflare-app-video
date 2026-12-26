"""A new Jimeng job must complete even if the caller never asks for its result."""
import hashlib
import json
import shutil
import subprocess
from types import SimpleNamespace

import httpx
import pytest

from app import film_archive
from app.artifact_output import uuid7
from app.artifacts import ArtifactStore
from app.collection import ResultCollector
from app.providers.jimeng import JimengAdapter
from app.tasks import TaskStore


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
def test_automatic_archive_rechecks_owner_and_recovers_on_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_URL", "https://station.invalid")
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_TOKEN", "s"*40)
    monkeypatch.setenv("VIDEO_PROJECT_SERVICE_URL", "https://project.invalid")
    monkeypatch.setenv("VIDEO_PROJECT_SERVICE_TOKEN", "p"*40)
    project = uuid7()
    actor = dict(user_id=uuid7(), organization_id=uuid7())
    raw = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
        "color=red:s=1280x720:d=4:r=24", "-c:v", "libx264", "-threads", "1",
        "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "pipe:1"])
    store, tasks = ArtifactStore(tmp_path), TaskStore(tmp_path)
    access, downloads, writes, puts, gets = [], [], [], [], []
    revoked = True

    def membership(req):
        assert req.headers["X-User-Id"] == actor["user_id"]
        assert req.headers["X-Organization-Id"] == actor["organization_id"]
        body = json.loads(req.content)
        assert body["project_id"] == project
        access.append(body.get("require_write", False))
        return httpx.Response(403 if revoked else 200, json={})

    def download(*args, **kwargs):
        downloads.append(args)
        if len(downloads) == 1:
            raise httpx.ReadTimeout("private-url")
        return raw

    with tasks.exclusive():
        record = tasks.create(project_id=project, authority=actor, idempotency_key="one", input_digest="input",
            runtime_task_id="jm_1", runtime_route="jimeng", status="running",
            request=dict(route="jimeng", resolution="720p", aspect_ratio="16:9", duration_seconds=4),
            provider_state=dict(archive_on_result=True))
    task = record.video_task_id
    record = tasks.update(record, runtime_stage="collecting")
    upload = uuid7()
    version = dict(artifact_id=uuid7(), version_id=uuid7(), store_id=uuid7(), created_by=actor["user_id"],
                   organization_id=actor["organization_id"], sha256=hashlib.sha256(raw).hexdigest(),
                   size=len(raw), mime="video/mp4", source=dict(kind="task_output", service_id="video",
                   project_id=project, run_id=task))

    def station(req):
        assert req.headers["X-User-Id"] == actor["user_id"]
        path = req.url.path
        if path.endswith("/generation-originals"):
            writes.append(json.loads(req.content)["upload"]["write_id"])
            return httpx.Response(200, json=dict(version, upload_id=upload, state="committed" if puts else "prepared"))
        if path.endswith("/commit"):
            if not puts:
                return httpx.Response(409, json=dict(code="CONTENT_NOT_READY"))
            if len(writes) == 1:
                raise httpx.ReadTimeout("lost commit response")
            return httpx.Response(200, json=version)
        if req.method == "PUT":
            assert req.content == raw
            puts.append(path)
            return httpx.Response(200)
        if path.endswith("/resolve"):
            return httpx.Response(200, json=version)
        gets.append(path)
        return httpx.Response(200, content=raw, headers={"Content-Type":"video/mp4"})

    monkeypatch.setattr(film_archive, "_client", lambda: httpx.Client(transport=httpx.MockTransport(station)))
    with httpx.Client(transport=httpx.MockTransport(membership)) as client:
        executor = SimpleNamespace(client=client, artifacts=store, tasks=tasks)
        adapter = executor.jimeng = JimengAdapter(executor)
        monkeypatch.setattr(adapter, "_resolve_endpoint", lambda: ("https://gateway.invalid", "x"*40))
        monkeypatch.setattr(adapter, "download_result", download)

        def scan(due=True, scheduled=True):
            executor.tasks = TaskStore(tmp_path)
            if due and tasks.get(task).collection:
                tasks.update(record, collection=dict(tasks.get(task).collection, next_attempt_at=0))
            collector = ResultCollector(executor, workers=1)
            try:
                collector.sync()
                assert (task in collector.active) == scheduled
                if scheduled:
                    collector.active[task].result(timeout=30)
            finally:
                collector.close()
            return tasks.get(task)

        assert scan(False, False) == record  # Previous enrollment permitted foreground retrieval only.
        record = tasks.update(record, provider_state=dict(record.provider_state, auto_archive=True))
        assert adapter.status(record, defer_collect=True) == record
        assert scan().collection["state"] == "retry_wait"
        assert access == [True] and not downloads
        revoked = False
        scan(False, False)
        failed = scan()
        assert failed.status == "running" and "private-url" not in failed.model_dump_json()
        assert not writes and len(downloads) == 1
        pending = scan()
        assert pending.status == "succeeded" and pending.collection["state"] == "retry_wait"
        assert len(puts) == 1
        store.content_path(store.get(pending.artifact_id, project)).rename(tmp_path/"offline.mp4")
        ready = scan()
        assert ready.collection["state"] == "ready" and ready.collection["archived"] is True
        assert ready.collection["attempts"] == 4
        scan(False, False)
        assert len(writes) == 2 and writes[0] == writes[1]
        assert len(downloads) == 2 and len(puts) == len(gets) == 1
        assert access[-2:] == [False, True]
