"""Unit tests for VF World Factory T3.2 (world-reconstruct job controller & set-package v1.2)."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

APP_DIR = Path(__file__).resolve().parents[1] / "app"
spec = importlib.util.spec_from_file_location("world_reconstruct", APP_DIR / "world_reconstruct.py")
wr = importlib.util.module_from_spec(spec)
sys.modules["world_reconstruct"] = wr
spec.loader.exec_module(wr)


@dataclass
class FakeRecord:
    video_task_id: str
    project_id: str
    idempotency_key: str
    input_digest: str
    request: dict[str, Any]
    runtime_task_id: str = ""
    status: str = "queued"
    runtime_stage: str = ""
    error: dict[str, Any] | None = None
    service: str = ""
    runtime_version: str = ""
    provider_state: dict[str, Any] = field(default_factory=dict)


class FakeTaskStore:
    def __init__(self) -> None:
        self._records: dict[str, FakeRecord] = {}
        self._by_idem: dict[tuple[str, str], str] = {}
        self._seq = 0

    def find_idempotency(self, project_id: str, key: str):
        tid = self._by_idem.get((project_id, key))
        return self._records[tid] if tid else None

    def create(self, **kwargs):
        self._seq += 1
        tid = f"vtask-{self._seq:04d}"
        rec = FakeRecord(video_task_id=tid, **kwargs)
        self._records[tid] = rec
        self._by_idem[(rec.project_id, rec.idempotency_key)] = tid
        return rec

    def update(self, record: FakeRecord, **kwargs):
        for k, v in kwargs.items():
            setattr(record, k, v)
        return record


class FakeScheduler:
    enabled = True


class FakeExecutor:
    def __init__(self) -> None:
        self.tasks = FakeTaskStore()
        self.artifacts = None
        self.scheduler = FakeScheduler()
        self.grants_acquired: list[str] = []
        self.leases_released: list[str] = []

    def acquire_scheduler_grant(self, record, service, runtime_url, bind_immediately=True):
        self.grants_acquired.append(f"{record.video_task_id}:{service}")
        return True, record, {"X-Grant": "ok"}

    def maybe_release_scheduler_lease(self, record):
        self.leases_released.append(record.video_task_id)
        return record


def _valid_v12_manifest(spz_size: int = 1024 * 1024) -> dict[str, Any]:
    sha = hashlib.sha256(b"dummy").hexdigest()
    return {
        "schema_version": "1.2",
        "kind": "world_empty",
        "lineage": {"parent_revision_id": "rev-0001"},
        "files": [
            {"path": "scene.glb", "mime": "model/gltf-binary", "size": 512000, "sha256": sha},
            {"path": "scene.spz", "mime": "model/spz", "size": spz_size, "sha256": sha, "role": "splat"},
        ],
    }


class TestWorldReconstruct(unittest.TestCase):
    def test_v12_validation_and_quotas(self) -> None:
        summary = wr.validate_set_package_v12(_valid_v12_manifest())
        self.assertEqual(summary["schema_version"], "1.2")
        self.assertEqual(summary["splat_count"], 1)

        # Reject unknown schema_version
        bad_ver = _valid_v12_manifest()
        bad_ver["schema_version"] = "9.9"
        with self.assertRaises(wr.WorldReconstructError) as ctx:
            wr.validate_set_package_v12(bad_ver)
        self.assertEqual(ctx.exception.code, "UNSUPPORTED_SCHEMA_VERSION")

        # Reject WF09 forbidden placeholder fields chunks[] / lod
        bad_chunks = _valid_v12_manifest()
        bad_chunks["chunks"] = []
        with self.assertRaises(wr.WorldReconstructError):
            wr.validate_set_package_v12(bad_chunks)

        # Reject size_bytes (must use size)
        bad_size_key = _valid_v12_manifest()
        bad_size_key["files"][0]["size_bytes"] = 123
        with self.assertRaises(wr.WorldReconstructError):
            wr.validate_set_package_v12(bad_size_key)

        # Reject .ply in delivery splat
        bad_ply = _valid_v12_manifest()
        bad_ply["files"][1]["path"] = "scene.ply"
        with self.assertRaises(wr.WorldReconstructError):
            wr.validate_set_package_v12(bad_ply)

        # Reject single .spz > 128 MiB with PACKAGE_SIZE_EXCEEDED
        over_spz = _valid_v12_manifest(spz_size=wr.V12_MAX_SPZ_BYTES + 1)
        with self.assertRaises(wr.WorldReconstructError) as ctx2:
            wr.validate_set_package_v12(over_spz)
        self.assertEqual(ctx2.exception.code, "PACKAGE_SIZE_EXCEEDED")

        # Reject intermediate .ply > 2 GiB
        with self.assertRaises(wr.WorldReconstructError) as ctx3:
            wr.check_intermediate_ply_cache_limit(wr.RECONSTRUCT_MAX_PLY_CACHE_BYTES + 1)
        self.assertEqual(ctx3.exception.code, "RECONSTRUCT_CACHE_LIMIT_EXCEEDED")

    def test_idempotency_cancel_and_atomic_upload_retry(self) -> None:
        ex = FakeExecutor()
        ctrl = wr.WorldReconstructExecutor(ex)

        # Duplicate submit runs once
        r1 = ctrl.submit(project_id="proj-1", idempotency_key="idem-e1", priors_bundle_sha256="a" * 64, lookdev_bundle_sha256="b" * 64)
        r2 = ctrl.submit(project_id="proj-1", idempotency_key="idem-e1", priors_bundle_sha256="a" * 64, lookdev_bundle_sha256="b" * 64)
        self.assertEqual(r1.video_task_id, r2.video_task_id)
        self.assertEqual(len(ex.grants_acquired), 1)
        self.assertEqual(r1.provider_state["owner"], "verdantflare-app-video")

        # Cancel waits for worker_settled before releasing lease
        r_pending = ctrl.cancel(r1, confirm_worker_settled=lambda _tid: False)
        self.assertEqual(r_pending.status, "cancelling")
        self.assertEqual(ex.leases_released, [])
        r_done = ctrl.cancel(r_pending, confirm_worker_settled=lambda _tid: True)
        self.assertEqual(r_done.status, "cancelled")
        self.assertEqual(ex.leases_released, [r1.video_task_id])

        # Upload interruption leaves 0 visible revisions; retry commits 1 and releases lease
        r3 = ctrl.submit(project_id="proj-1", idempotency_key="idem-l1", priors_bundle_sha256="c" * 64, lookdev_bundle_sha256="d" * 64)
        fail_once = {"n": 0}

        def flaky_upload(pid, path, size, sha):
            fail_once["n"] += 1
            if fail_once["n"] == 2:
                raise OSError("network interrupted")
            return f"cref-{path}"

        r3_interrupted = ctrl.finalize_and_publish(
            r3,
            manifest=_valid_v12_manifest(),
            upload_fn=flaky_upload,
            commit_revision_fn=lambda pid, m, refs: "rev-0002",
        )
        self.assertEqual(r3_interrupted.status, "retryable_upload")
        self.assertEqual(r3_interrupted.provider_state["published_revisions"], 0)

        r3_ok = ctrl.finalize_and_publish(
            r3_interrupted,
            manifest=_valid_v12_manifest(),
            upload_fn=lambda pid, path, size, sha: f"cref-{path}",
            commit_revision_fn=lambda pid, m, refs: "rev-0002",
        )
        self.assertEqual(r3_ok.status, "succeeded")
        self.assertEqual(r3_ok.runtime_stage, "completed")
        self.assertEqual(r3_ok.provider_state["published_revisions"], 1)
        self.assertIn(r3.video_task_id, ex.leases_released)

        # Project-scoped read succeeds for owner and rejects cross-project identity with 403
        owned = ctrl.get_scoped(r3_ok.video_task_id, project_id="proj-1")
        self.assertEqual(owned.video_task_id, r3_ok.video_task_id)
        with self.assertRaises(wr.WorldReconstructError) as ctx_perm:
            ctrl.get_scoped(r3_ok.video_task_id, project_id="proj-unauthorized")
        self.assertEqual(ctx_perm.exception.code, "PERMISSION_DENIED")
        self.assertEqual(ctx_perm.exception.status, 403)

    def test_route_b_stub_interface(self) -> None:
        stub = wr.RouteBProjectionStub()
        with self.assertRaises(wr.WorldReconstructError) as ctx:
            stub.run({})
        self.assertEqual(ctx.exception.code, "ENGINE_ROUTE_NOT_ENABLED_IN_PHASE1")

    def test_submit_runtime_failure_marks_failed_and_releases_lease(self) -> None:
        class FailingEngine(wr.ReconstructEngine):
            route = "route_a_worldmirror2"

            def run(self, payload, *, headers=None):
                raise wr.WorldReconstructError("RECONSTRUCT_RUNTIME_ERROR", "boom", 500)

        ex = FakeExecutor()
        ctrl = wr.WorldReconstructExecutor(ex, engine=FailingEngine())
        with self.assertRaises(wr.WorldReconstructError):
            ctrl.submit(
                project_id="proj-1",
                idempotency_key="idem-fail",
                priors_bundle_sha256="a" * 64,
                lookdev_bundle_sha256="b" * 64,
                input_dir="/tmp/inputs",
            )
        rec = ex.tasks.find_idempotency("proj-1", "idem-fail")
        self.assertEqual(rec.status, "failed")
        self.assertEqual(rec.runtime_stage, "engine_failed")
        self.assertEqual(rec.error["code"], "RECONSTRUCT_RUNTIME_ERROR")
        self.assertIn(rec.video_task_id, ex.leases_released)

    def test_submit_success_with_deferred_release_stays_succeeded(self) -> None:
        class OkEngine(wr.ReconstructEngine):
            route = "route_a_worldmirror2"

            def run(self, payload, *, headers=None):
                return {"task_id": "wr-1", "worker_settled": True, "gpu_epoch": 1, "result": {"ok": True}}

        class FlakyReleaseScheduler:
            enabled = True

            def release(self, *args, **kwargs):
                raise RuntimeError("worker_still_holding_vram")

        ex = FakeExecutor()
        ex.scheduler = FlakyReleaseScheduler()

        def grant_with_lease(record, service, runtime_url, bind_immediately=True):
            pstate = dict(record.provider_state or {})
            pstate["_gpu_lease"] = {"lease_id": "lease-1", "fencing_token": 7, "version": 2}
            record = ex.tasks.update(record, provider_state=pstate)
            return True, record, {"X-Grant": "ok"}

        ex.acquire_scheduler_grant = grant_with_lease
        ctrl = wr.WorldReconstructExecutor(ex, engine=OkEngine())
        rec = ctrl.submit(
            project_id="proj-1",
            idempotency_key="idem-ok",
            priors_bundle_sha256="a" * 64,
            lookdev_bundle_sha256="b" * 64,
            input_dir="/tmp/inputs",
        )
        self.assertEqual(rec.status, "succeeded")
        self.assertEqual(rec.runtime_stage, "completed")
        self.assertIn("worker_still_holding_vram", rec.provider_state["scheduler_release_deferred"])
        self.assertEqual(ctrl.status(rec.video_task_id).status, "succeeded")

    def test_submit_queued_does_not_preset_runtime_task_id_or_unsettled_worker(self) -> None:
        ex = FakeExecutor()

        def hold_queued(record, service, runtime_url, bind_immediately=True):
            return False, record, {}

        ex.acquire_scheduler_grant = hold_queued
        ctrl = wr.WorldReconstructExecutor(ex)
        rec = ctrl.submit(
            project_id="proj-1",
            idempotency_key="idem-queued-only",
            priors_bundle_sha256="a" * 64,
            lookdev_bundle_sha256="b" * 64,
        )
        self.assertEqual(rec.status, "queued")
        self.assertEqual(rec.runtime_task_id, "")
        self.assertNotIn("worker_settled", rec.provider_state)

    def test_status_reconciles_running_task_when_scheduler_lease_expired(self) -> None:
        class ExpiredLeaseScheduler:
            enabled = True

            def get_lease(self, lease_id: str) -> dict[str, Any]:
                return {"lease_id": lease_id, "state": "expired", "blocking_reason": "queue_ttl_or_pod_expired"}

        ex = FakeExecutor()
        ex.scheduler = ExpiredLeaseScheduler()
        reconciled: list[str] = []

        def fake_reconcile(record):
            reconciled.append(record.video_task_id)
            return ex.tasks.update(record, status="failed", error={"code": "gpu_admission_expired"})

        ex.reconcile_expired_scheduler_admission = fake_reconcile
        ctrl = wr.WorldReconstructExecutor(ex)
        rec = ctrl.submit(
            project_id="proj-1",
            idempotency_key="idem-stale-running",
            priors_bundle_sha256="a" * 64,
            lookdev_bundle_sha256="b" * 64,
        )
        rec.provider_state["_gpu_lease"] = {"lease_id": "lease-stale-1", "state": "leased"}
        updated = ctrl.status(rec.video_task_id)
        self.assertEqual(reconciled, [rec.video_task_id])
        self.assertEqual(updated.status, "failed")


if __name__ == "__main__":
    unittest.main()
