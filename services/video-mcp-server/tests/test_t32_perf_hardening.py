from __future__ import annotations

import hashlib
import os
import tempfile
import threading
import time
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest import mock

import httpx

from app.artifact_output import publish, source, uuid7
from app.dashboard import Dashboard
from app.providers.higgsfield_artifact import collect as higgsfield_collect
from app.tasks import TaskRecord, TaskStore


ORG = "11111111-1111-7111-8111-111111111111"
USER = "22222222-2222-7222-8222-222222222222"


def _make_record(tasks: TaskStore, *, service: str = "higgsfield", status: str = "running",
                 runtime_stage: str = "remote_pending", error: dict | None = None,
                 provider_state: dict | None = None) -> TaskRecord:
    rec = tasks.create(
        project_id="project-t32",
        idempotency_key=f"idem-{uuid7()}",
        input_digest=hashlib.sha256(b"t32").hexdigest(),
        request={"route": service, "model": "seedance-2.0", "duration_seconds": 5, "aspect_ratio": "16:9"},
        runtime_task_id=uuid7(),
        status=status,
        authority={"organization_id": ORG, "user_id": USER},
        runtime_route=service,
        provider_state=provider_state or {},
        error=error,
    )
    return tasks.update(rec, status=status, runtime_stage=runtime_stage, error=error, provider_state=provider_state or {})


class TestT32VideoPerfHardening(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.tasks = TaskStore(self.root)
        self.env_base = {
            "VIDEO_ARTIFACT_SERVICE_URL": "https://artifact.internal",
            "VIDEO_ARTIFACT_SERVICE_TOKEN": "t" * 40,
            "VIDEO_ARTIFACT_VERIFY_READBACK": "",
        }

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _artifact_transport(self, payload: bytes, rec: TaskRecord, *,
                            fail_first_put_400: bool = False,
                            already_committed: bool = False,
                            corrupt_readback: bool = False):
        sha = hashlib.sha256(payload).hexdigest()
        store_id, art_id, ver_id = uuid7(), uuid7(), uuid7()
        upload_id = uuid7()
        counts = {"prepare": 0, "get_upload": 0, "put": 0, "commit": 0, "readback": 0}
        state_holder = {"state": "committed" if already_committed else "prepared"}

        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if request.method == "POST" and path == "/v2/artifacts/uploads":
                counts["prepare"] += 1
                return httpx.Response(200, json={"upload_id": upload_id})
            if request.method == "GET" and path == f"/v2/artifacts/uploads/{upload_id}":
                counts["get_upload"] += 1
                return httpx.Response(200, json={"upload_id": upload_id, "state": state_holder["state"]})
            if request.method == "PUT" and path == f"/v2/artifacts/uploads/{upload_id}/content":
                counts["put"] += 1
                if fail_first_put_400 and counts["put"] == 1:
                    return httpx.Response(400, json={"error": "INVALID_ARGUMENT", "message": "sha256 mismatch"})
                return httpx.Response(200, json={"ok": True})
            if request.method == "POST" and path == f"/v2/artifacts/uploads/{upload_id}/commit":
                counts["commit"] += 1
                state_holder["state"] = "committed"
                return httpx.Response(200, json={
                    "store_id": store_id,
                    "artifact_id": art_id,
                    "version_id": ver_id,
                    "sha256": sha,
                    "size": len(payload),
                    "source": source(rec),
                    "organization_id": ORG,
                    "created_by": USER,
                    "mime": "video/mp4",
                })
            if request.method == "GET" and path == f"/v2/artifacts/{ver_id}/content":
                counts["readback"] += 1
                body = b"corrupted-bytes" if corrupt_readback else payload
                return httpx.Response(200, content=body)
            return httpx.Response(404)

        return httpx.MockTransport(handler), counts, upload_id

    def test_default_publish_zero_readback_and_diagnostic_toggle(self) -> None:
        payload = b"\x00\x00\x00\x18ftypmp42" + b"A" * 4096
        media = {"mime": "video/mp4", "sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload)}
        rec = _make_record(self.tasks)
        mp4 = self.root / f"{rec.video_task_id}.higgsfield.mp4"
        mp4.write_bytes(payload)

        transport, counts, _ = self._artifact_transport(payload, rec)
        real_client = httpx.Client

        with mock.patch.dict(os.environ, self.env_base, clear=False), \
             mock.patch("app.artifact_output.httpx.Client", side_effect=lambda **kw: real_client(transport=transport)):
            done = publish(self.tasks, rec, mp4, media, preverified=True)

        self.assertEqual(done.status, "succeeded")
        self.assertEqual(counts["commit"], 1)
        self.assertEqual(counts["readback"], 0)

        # Diagnostic toggle VIDEO_ARTIFACT_VERIFY_READBACK=1 must perform streaming readback and catch corruption
        rec2 = _make_record(self.tasks)
        mp4_2 = self.root / f"{rec2.video_task_id}.higgsfield.mp4"
        mp4_2.write_bytes(payload)
        transport2, counts2, _ = self._artifact_transport(payload, rec2, corrupt_readback=True)
        with mock.patch.dict(os.environ, {**self.env_base, "VIDEO_ARTIFACT_VERIFY_READBACK": "1"}, clear=False), \
             mock.patch("app.artifact_output.httpx.Client", side_effect=lambda **kw: real_client(transport=transport2)):
            with self.assertRaisesRegex(ValueError, "artifact_readback_mismatch"):
                publish(self.tasks, rec2, mp4_2, media, preverified=True)
        self.assertEqual(counts2["readback"], 1)

    def test_put_400_deletes_corrupt_local_file_and_redownloads_same_upload_id(self) -> None:
        payload = b"\x00\x00\x00\x18ftypmp42" + b"B" * 2048
        media = {"mime": "video/mp4", "sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload)}
        rec = _make_record(self.tasks)

        download_calls = 0

        def upstream_handler(request: httpx.Request) -> httpx.Response:
            nonlocal download_calls
            download_calls += 1
            return httpx.Response(200, content=payload)

        adapter = mock.MagicMock()
        adapter.executor.tasks = self.tasks
        adapter.url = "https://higgs.internal"
        adapter.headers.return_value = {"Authorization": "Bearer test"}
        adapter.client = httpx.Client(transport=httpx.MockTransport(upstream_handler))

        transport, counts, upload_id = self._artifact_transport(payload, rec, fail_first_put_400=True)
        real_client = httpx.Client
        with mock.patch.dict(os.environ, self.env_base, clear=False), \
             mock.patch("app.artifact_output.httpx.Client", side_effect=lambda **kw: real_client(transport=transport)):
            done = higgsfield_collect(adapter, rec, media)

        self.assertEqual(done.status, "succeeded")
        self.assertEqual(download_calls, 2)
        self.assertEqual(counts["prepare"], 1)
        self.assertEqual(counts["put"], 2)
        self.assertEqual(done.provider_state["artifact_upload_id"], upload_id)

    def test_post_commit_crash_recovers_idempotently_via_commit(self) -> None:
        payload = b"\x00\x00\x00\x18ftypmp42" + b"C" * 1024
        media = {"mime": "video/mp4", "sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload)}
        rec = _make_record(self.tasks)
        mp4 = self.root / f"{rec.video_task_id}.higgsfield.mp4"
        mp4.write_bytes(payload)

        transport, counts, upload_id = self._artifact_transport(payload, rec, already_committed=True)
        rec = self.tasks.update(rec, provider_state={"artifact_write_id": uuid7(), "artifact_upload_id": upload_id})
        real_client = httpx.Client

        with mock.patch.dict(os.environ, self.env_base, clear=False), \
             mock.patch("app.artifact_output.httpx.Client", side_effect=lambda **kw: real_client(transport=transport)):
            done = publish(self.tasks, rec, mp4, media, preverified=False)

        self.assertEqual(done.status, "succeeded")
        self.assertEqual(counts["put"], 0)
        self.assertEqual(counts["commit"], 1)
        self.assertEqual(counts["readback"], 0)

    def test_probe_pool_parallel_unblocked_by_slow_media_and_restart_recovery(self) -> None:
        collecting_rec = _make_record(self.tasks, runtime_stage="collecting")
        active_recs = [_make_record(self.tasks, runtime_stage="remote_pending") for _ in range(5)]

        collect_started = threading.Event()
        collect_release = threading.Event()
        collect_calls: list[str] = []
        probe_calls: list[str] = []

        executor = mock.MagicMock()
        executor.tasks = self.tasks
        executor.grok.configured.return_value = False
        executor.google.configured.return_value = False
        executor.fal.connected.return_value = False
        executor.fal._channel_record.return_value = False
        executor.runtime_url = "http://h3.invalid"
        executor.sol_url = ""
        executor.sol_token = ""
        executor.client.get.side_effect = httpx.ConnectError("skip health")

        def fake_status(tid: str, *, defer_collect: bool = False):
            probe_calls.append(tid)
            time.sleep(0.12)
            return self.tasks.get(tid)

        def fake_collect(tid: str):
            collect_calls.append(tid)
            collect_started.set()
            collect_release.wait(timeout=3.0)
            return self.tasks.update(self.tasks.get(tid), status="succeeded", runtime_stage="completed")

        executor.status.side_effect = fake_status
        executor.collect_media.side_effect = fake_collect

        # Fresh Dashboard simulates process restart with persisted `collecting` task (M-02)
        dash = Dashboard(executor)
        t0 = time.monotonic()
        dash.sync()
        elapsed = time.monotonic() - t0

        try:
            # 1. Persisted `collecting` task was dispatched to media_executor without re-probing status
            self.assertTrue(collect_started.wait(timeout=1.0))
            self.assertEqual(collect_calls, [collecting_rec.video_task_id])
            self.assertNotIn(collecting_rec.video_task_id, probe_calls)

            # 2. All 5 active tasks probed concurrently (~0.12s, far below 5 * 0.12 = 0.60s) and unblocked by slow collect
            self.assertEqual(len(probe_calls), 5)
            self.assertLess(elapsed, 0.45)

            # 3. Second sync while collect is still running does NOT double-dispatch collect
            dash.sync()
            self.assertEqual(len(collect_calls), 1)
        finally:
            collect_release.set()
            dash._media_executor.shutdown(wait=True)
            dash._probe_executor.shutdown(wait=True)

        self.assertEqual(self.tasks.get(collecting_rec.video_task_id).status, "succeeded")

    def test_low_freq_reconcile_skips_high_freq_and_delivers_without_client(self) -> None:
        zombie = _make_record(
            self.tasks,
            runtime_stage="submission_unknown",
            error={"code": "submission_unknown", "message": "pending"},
        )
        normal = _make_record(self.tasks, runtime_stage="remote_pending")

        probed: list[str] = []
        executor = mock.MagicMock()
        executor.tasks = self.tasks
        executor.grok.configured.return_value = False
        executor.google.configured.return_value = False
        executor.fal.connected.return_value = False
        executor.fal._channel_record.return_value = False
        executor.runtime_url = "http://h3.invalid"
        executor.sol_url = ""
        executor.sol_token = ""
        executor.client.get.side_effect = httpx.ConnectError("skip")

        def fake_status(tid: str, *, defer_collect: bool = False):
            probed.append(tid)
            return self.tasks.get(tid)

        executor.status.side_effect = fake_status

        dash = Dashboard(executor)
        # Pretend low-freq reconcile just ran -> next high-freq sync must skip zombie
        dash._last_low_freq_reconcile_at = time.monotonic()
        dash.sync()
        self.assertEqual(probed, [normal.video_task_id])

        # Advance past low-freq window -> zombie IS reconciled even with zero clients
        dash._last_low_freq_reconcile_at = time.monotonic() - 61.0
        probed.clear()
        dash.sync()
        self.assertIn(zombie.video_task_id, probed)
        self.assertIn(normal.video_task_id, probed)
        dash._media_executor.shutdown(wait=True)
        dash._probe_executor.shutdown(wait=True)

    def test_adaptive_higgsfield_poll_cooldown(self) -> None:
        from app.providers.higgsfield import HiggsfieldAdapter

        fresh = _make_record(self.tasks)
        self.assertEqual(HiggsfieldAdapter._poll_cooldown(fresh), 2.0)

        older = fresh.model_copy(update={"created_at": (datetime.now(UTC) - timedelta(seconds=90)).isoformat()})
        self.assertEqual(HiggsfieldAdapter._poll_cooldown(older), 3.0)


if __name__ == "__main__":
    unittest.main()
