"""Unit tests for video-world-reconstruct HTTP runtime (idempotency, Route B 501, project-scoped read & 403)."""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

SVC_DIR = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("vwr_main", SVC_DIR / "main.py")
vwr_main = importlib.util.module_from_spec(spec)
sys.modules["vwr_main"] = vwr_main
spec.loader.exec_module(vwr_main)


class TestWorldReconstructService(unittest.TestCase):
    def test_reconstruct_idempotency_scoped_read_and_403(self) -> None:
        calls = {"n": 0}
        payload_bytes = b"SPZ_FAKE_DELIVERY_BYTES"
        payload_sha = hashlib.sha256(payload_bytes).hexdigest()

        def fake_runner(req, out_dir: Path):
            calls["n"] += 1
            spz = out_dir / "scene.spz"
            spz.write_bytes(payload_bytes)
            return {
                "engine_version": "HY-WorldMirror-2.0",
                "elapsed_sec": 1.95,
                "peak_vram_mib": 4428.07,
                "spz_path": str(spz),
                "spz_bytes": len(payload_bytes),
                "spz_sha256": payload_sha,
                "exported_gaussians": 250000,
            }

        with tempfile.TemporaryDirectory() as td:
            client = TestClient(vwr_main.create_app(workspace_root=td, runner=fake_runner))
            h = client.get("/health")
            self.assertEqual(h.status_code, 200)
            self.assertEqual(h.json()["owner"], "verdantflare-app-video")

            body = {
                "project_id": "proj-e1",
                "idempotency_key": "idem-001",
                "input_dir": "/inputs/e1",
                "route": "route_a_worldmirror2",
            }
            # Missing lease rejected with 403 LEASE_REQUIRED
            r_nolease = client.post("/v1/reconstruct", json=body)
            self.assertEqual(r_nolease.status_code, 403)
            self.assertEqual(r_nolease.json()["detail"]["code"], "LEASE_REQUIRED")

            r1 = client.post("/v1/reconstruct", json=body, headers={"X-Station-Lease-Id": "lease-1", "X-Station-Fencing-Token": "7"})
            r2 = client.post("/v1/reconstruct", json=body, headers={"X-Station-Lease-Id": "lease-1", "X-Station-Fencing-Token": "7"})
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.json()["task_id"], r2.json()["task_id"])
            self.assertIn("reclaim_proof", r1.json())
            self.assertEqual(calls["n"], 1)

            tid = r1.json()["task_id"]
            # Authorized project read verifies size & SHA-256
            f_ok = client.get(f"/v1/tasks/{tid}/files/scene.spz", headers={"X-Project-Id": "proj-e1"})
            self.assertEqual(f_ok.status_code, 200)
            self.assertEqual(len(f_ok.content), len(payload_bytes))
            self.assertEqual(hashlib.sha256(f_ok.content).hexdigest(), payload_sha)

            # Cross-project unauthorized read rejected with 403
            f_deny = client.get(f"/v1/tasks/{tid}/files/scene.spz", headers={"X-Project-Id": "proj-other"})
            self.assertEqual(f_deny.status_code, 403)
            self.assertEqual(f_deny.json()["detail"]["code"], "PERMISSION_DENIED")

            # Route B returns 501
            r_b = client.post("/v1/reconstruct", json={**body, "idempotency_key": "idem-rb", "route": "route_b_projection_stub"})
            self.assertEqual(r_b.status_code, 501)


if __name__ == "__main__":
    unittest.main()
