"""Offline unit tests for video-minimax-h3-fasth3 (Zero-CUDA Supervisor, pure FastH3 NVFP4)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import httpx

from h3_fasth3 import api as api_mod
from h3_fasth3.api import MAX_REQUEST_BYTES, _download_references, create_app
from h3_fasth3.contract import (
    ASPECT_RATIOS,
    check_weights_health,
    resolve_geometry,
    resolve_timing,
    validate_request,
)
from h3_fasth3.errors import RuntimeErrorCode
from h3_fasth3.queue import Queue
from h3_fasth3.worker import check_free_vram


BASE_URL = "http://video-mcp-server:8000"


class ContinuationContract(unittest.TestCase):
    def test_only_explicit_two_part_request(self):
        payload = dict(_make_video_payload(), seconds=10, continuation_prompt="walk")
        validate_request(payload, BASE_URL)
        for change in (dict(seconds=5), dict(continuation_prompt=" "),
                       dict(image_guidance="first_frame"), dict(continue_from="external")):
            with self.subTest(change=change), self.assertRaises(RuntimeErrorCode):
                validate_request(dict(payload, **change), BASE_URL)


def _make_video_payload(
    suffix: str = "a",
    profile: str | None = "fasth3-nvfp4",
    steps: int | None = 8,
) -> dict:
    payload: dict = {
        "idempotency_key": "video_task_" + (suffix * 32)[:32],
        "model": "MiniMaxAI/MiniMax-H3",
        "task": "ref2va",
        "prompt": "A dramatic courtyard sword duel",
        "seconds": 5,
        "conditions": [
            {
                "type": "image",
                "role": "reference",
                "uri": f"{BASE_URL}/runtime-artifacts/art_{'b' * 32}/content",
                "size": 3,
                "sha256": hashlib.sha256(b"abc").hexdigest(),
            }
        ],
        "target": {"aspect_ratio": "16:9"},
    }
    if profile is not None:
        payload["quality_profile"] = profile
    if steps is not None:
        payload["num_inference_steps"] = steps
    return payload


def _populate_fasth3_sparse_weights(base_root: Path) -> None:
    for name, rev, folder in (
        ("FastH3-Omni-NVFP4-QAD", "a" * 40, ""),
        ("FastH3-NVFP4-VAE-Decoder", "ddd17469cab7e490b1a04baaf26b247f0f0dcf0e", "fast-8L"),
    ):
        repo = base_root / ("models--FastVideo--" + name)
        (repo / "refs").mkdir(parents=True)
        (repo / "refs/main").write_text(rev)
        snapshot = repo / "snapshots" / rev / folder
        snapshot.mkdir(parents=True)
        (snapshot / "model.safetensors").write_bytes(b"fixture")


class FastH3ServiceTests(unittest.TestCase):
    def test_api_module_has_zero_torch_import_in_fresh_process(self):
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        env = os.environ.copy()
        env["PYTHONPATH"] = src_dir + os.pathsep + env.get("PYTHONPATH", "")
        code = (
            "import sys, h3_fasth3.api; "
            "assert 'torch' not in sys.modules, f'torch leaked into supervisor: {list(sys.modules)}'"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)

    def test_static_isolation_no_du0_regenerate_or_singularity_env_in_source(self):
        src_dir = Path(__file__).resolve().parents[1] / "src" / "h3_fasth3"
        for py_file in src_dir.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            self.assertNotIn("du-0", content, f"du-0 found in {py_file}")
            self.assertNotIn("regenerate", content.lower(), f"regenerate found in {py_file}")
            self.assertNotIn("SINGULARITY_", content, f"SINGULARITY_ env found in {py_file}")

    def test_pure_fasth3_profile_and_8_nfe_contract(self):
        validate_request(_make_video_payload("1", profile="fasth3-nvfp4", steps=8), BASE_URL)
        validate_request(_make_video_payload("2", profile=None, steps=None), BASE_URL)
        with self.assertRaisesRegex(RuntimeErrorCode, "quality_profile_not_available"):
            validate_request(_make_video_payload("3", profile="du-0", steps=4), BASE_URL)
        with self.assertRaisesRegex(RuntimeErrorCode, "fasth3_nvfp4_requires_8_nfe"):
            validate_request(_make_video_payload("4", profile="fasth3-nvfp4", steps=4), BASE_URL)

    def test_canvases_timing_and_reference_download_security(self):
        expected = {
            "21:9": (1536, 672),
            "16:9": (1344, 768),
            "4:3": (1024, 768),
            "1:1": (768, 768),
            "3:4": (768, 1024),
            "9:16": (768, 1344),
        }
        for ratio, size in expected.items():
            res = resolve_geometry(ratio)
            self.assertEqual((res["width"], res["height"]), size)
        self.assertEqual(resolve_timing(15)["frames"], 362)

        for uri in (
            "http://169.254.169.254/latest",
            BASE_URL + "/health",
            _make_video_payload()["conditions"][0]["uri"] + "?token=x",
        ):
            bad = _make_video_payload()
            bad["conditions"][0]["uri"] = uri
            with self.assertRaisesRegex(RuntimeErrorCode, "source_not_allowed"):
                validate_request(bad, BASE_URL)

        with tempfile.TemporaryDirectory() as directory:
            client = httpx.Client(
                transport=httpx.MockTransport(lambda _: httpx.Response(200, content=b"abc")),
                follow_redirects=False,
            )
            with patch("h3_fasth3.api.httpx.Client", return_value=client):
                files = _download_references(Path(directory), _make_video_payload()["conditions"])
                self.assertEqual(files["images"][0].read_bytes(), b"abc")

    def test_health_checks_only_fasth3_weights_and_has_no_regenerate_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            _populate_fasth3_sparse_weights(base)
            health = check_weights_health(
                model_root=base,
                component_root=base / "singularity",
                gpu_worker_active=True,
                active_task_ids=["fasth3_" + "a" * 32],
            )
            self.assertTrue(health["ready"])
            self.assertEqual(health["default_quality_profile"], "fasth3-nvfp4")
            self.assertEqual(health["nfe"], 8)
            self.assertEqual(health["capabilities"]["quality_profiles"], ["fasth3-nvfp4"])
            for key in health["capabilities"]:
                self.assertFalse(key.startswith("regenerate_2k"), f"unexpected key {key}")

            bad_file = base / "models--FastVideo--FastH3-Omni-NVFP4-QAD/snapshots" / ("a"*40) / "model.safetensors"
            index = bad_file.with_suffix(".safetensors.index.json")
            index.write_text('{"weight_map":{"layer":"missing.safetensors"}}')
            with self.assertRaisesRegex(RuntimeErrorCode, "weight_index_invalid"):
                check_weights_health(model_root=base)
            index.write_text('{"weight_map":{"layer":"model.safetensors"}}')
            bad_file.write_bytes(b"")
            with self.assertRaisesRegex(RuntimeErrorCode, "weight_missing:FastH3"):
                check_weights_health(model_root=base, component_root=base / "singularity")

        gpu_uuid = "GPU-798fb508-830f-b538-6733-72ed6d210d40"
        with patch.dict(os.environ, {"NVIDIA_VISIBLE_DEVICES": gpu_uuid}):
            with patch("h3_fasth3.worker.subprocess.check_output", return_value=f"{gpu_uuid}, 30500\n"):
                self.assertEqual(check_free_vram(28672), (gpu_uuid, 30500))
            with patch("h3_fasth3.worker.subprocess.check_output", return_value=f"{gpu_uuid}, 21000\n"):
                with self.assertRaisesRegex(RuntimeErrorCode, "gpu_memory_occupancy_changed"):
                    check_free_vram(28672)

    def test_cross_endpoint_404_task_id_prefix_no_kind_column_and_cancel_reap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            queue = Queue(root / "tasks")
            cols = {row["name"] for row in queue.db.execute("PRAGMA table_info(tasks)").fetchall()}
            self.assertNotIn("kind", cols)

            ready_marker = root / "worker_started.flag"
            worker_script = root / "stubborn_worker.py"
            worker_script.write_text(
                "import pathlib, signal, sys, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "if hasattr(signal, 'SIGBREAK'):\n"
                "    signal.signal(signal.SIGBREAK, signal.SIG_IGN)\n"
                "pathlib.Path(sys.argv[1]).write_text('started', encoding='utf-8')\n"
                "while True:\n"
                "    time.sleep(0.2)\n",
                encoding="utf-8",
            )

            headers = {"Authorization": "Bearer test-token"}
            try:
                app = create_app(
                    queue,
                    None,
                    "test-token",
                    worker_cmd_builder=lambda tid, _r: [
                        sys.executable,
                        str(worker_script),
                        str(ready_marker),
                        tid,
                    ],
                    health_checker=lambda **kw: {
                        "ready": True,
                        "default_quality_profile": "fasth3-nvfp4",
                        "capabilities": {"quality_profiles": ["fasth3-nvfp4"]},
                        **kw,
                    },
                    kill_grace_seconds=0.25,
                )
                with TestClient(app) as client:
                    # Cross-service regenerate-2k endpoints must return 404
                    self.assertEqual(
                        client.post("/v1/regenerate-2k", json={}, headers=headers).status_code,
                        404,
                    )
                    self.assertEqual(
                        client.get("/v1/regenerate-2k/video_task_" + "a" * 32, headers=headers).status_code,
                        404,
                    )
                    # Reject du-0 with 422 quality_profile_not_available
                    r_du0 = client.post(
                        "/v1/videos",
                        json=_make_video_payload("d", profile="du-0", steps=4),
                        headers=headers,
                    )
                    self.assertEqual(r_du0.status_code, 422)
                    self.assertEqual(r_du0.json()["detail"], "quality_profile_not_available")

                    # Valid submission creates fasth3_<32hex>
                    resp = client.post("/v1/videos", json=_make_video_payload("9"), headers=headers)
                    self.assertEqual(resp.status_code, 200)
                    task_id = resp.json()["id"]
                    self.assertRegex(task_id, r"^fasth3_[0-9a-f]{32}$")

                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline and not ready_marker.is_file():
                        time.sleep(0.05)
                    self.assertTrue(ready_marker.is_file())

                    cancel_resp = client.delete(f"/v1/videos/{task_id}", headers=headers)
                    self.assertEqual(cancel_resp.status_code, 200)
                    self.assertEqual(cancel_resp.json()["status"], "cancelled")
                    self.assertTrue(cancel_resp.json()["worker_settled"])
                    self.assertFalse(client.get("/health").json()["gpu_worker_active"])
            finally:
                queue.close()

    def test_health_validates_pinned_minimax_h3_base_vaes(self):
        base_rev = "9bfb6693f2cf6de171db46d1aa586f67d773a1da"
        with tempfile.TemporaryDirectory() as tmp:
            hub = Path(tmp)
            _populate_fasth3_sparse_weights(hub)
            qad = hub / "models--FastVideo--FastH3-Omni-NVFP4-QAD" / "snapshots" / ("a" * 40)
            (qad / "fastvideo_inference.json").write_text(
                '{"base_model_revision": "hf://MiniMaxAI/MiniMax-H3@' + base_rev + '"}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeErrorCode, "weight_missing:MiniMax-H3-video_vae"):
                check_weights_health(model_root=hub)

            ref2va = hub / "models--MiniMaxAI--MiniMax-H3" / "snapshots" / base_rev / "Ref2VA"
            (ref2va / "video_vae").mkdir(parents=True)
            (ref2va / "video_vae" / "model.safetensors").write_bytes(b"vae")
            with self.assertRaisesRegex(RuntimeErrorCode, "weight_missing:MiniMax-H3-audio_vae"):
                check_weights_health(model_root=hub)

            (ref2va / "audio_vae").mkdir(parents=True)
            (ref2va / "audio_vae" / "model.safetensors").write_bytes(b"avae")
            info = check_weights_health(model_root=hub)
            self.assertTrue(info["ready"])
            self.assertEqual(info["weight_revisions"]["MiniMax-H3"], base_rev)

    def test_omni_service_captures_stderr_detail_and_queue_formats_error(self):
        from h3_fasth3 import omni

        class FakeProc:
            def __init__(self):
                self.stderr = [
                    "INFO loading weights\n",
                    "huggingface_hub.errors.LocalEntryNotFoundError: Cannot find MiniMaxAI/MiniMax-H3\n",
                ]

            def poll(self):
                return 1

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 1

        with patch("h3_fasth3.omni.subprocess.Popen", return_value=FakeProc()):
            with self.assertRaises(RuntimeErrorCode) as ctx:
                with omni.service():
                    pass
        exc = ctx.exception
        self.assertEqual(exc.code, "omni_start_failed")
        self.assertIn("LocalEntryNotFoundError", exc.detail or "")
        self.assertIn("code 1", exc.detail or "")
        self.assertFalse(exc.retryable)

        with tempfile.TemporaryDirectory() as tmp:
            q = Queue(tmp)
            try:
                rec = q.submit(_make_video_payload("f"))
                q.update(
                    rec["id"],
                    status="failed",
                    stage="engine_failed",
                    error=exc.code,
                    runtime_metrics={
                        "failure_stage": "warming",
                        "error_detail": exc.detail,
                        "error_retryable": exc.retryable,
                    },
                    worker_settled=1,
                )
                got = q.get(rec["id"])
                self.assertEqual(got["error"]["code"], "omni_start_failed")
                self.assertEqual(got["error"]["stage"], "warming")
                self.assertFalse(got["error"]["retryable"])
                self.assertIn("LocalEntryNotFoundError", got["error"]["message"])
            finally:
                q.close()


if __name__ == "__main__":
    unittest.main()
