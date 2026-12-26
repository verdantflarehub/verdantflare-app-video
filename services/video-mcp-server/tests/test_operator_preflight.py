"""Cold H3 preflight must validate media without starting or leasing a worker."""

import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import httpx
from PIL import Image

from app import operator_forward, server
from app.artifacts import ArtifactStore
from app.delivery import CALLER
from app.executor import VideoExecutor
from app.tasks import TaskStore


class OperatorPreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.assets = ArtifactStore(root)
        self.tasks = TaskStore(root)
        self.runtime_requests = []
        self.operator_requests = []
        self.profile = {"appId": "video-engine-cluster", "stopped": False}
        self.operator_status = 200

        def runtime(request):
            self.runtime_requests.append(request)
            raise httpx.ConnectError("worker is scaled to zero", request=request)

        def operator(request):
            self.operator_requests.append(request)
            return httpx.Response(self.operator_status, json=self.profile)

        self.runtime_client = httpx.Client(transport=httpx.MockTransport(runtime))
        self.operator_client = httpx.Client(transport=httpx.MockTransport(operator))
        self.addCleanup(self.runtime_client.close)
        self.addCleanup(self.operator_client.close)
        operator_forward.set_client(self.operator_client)
        self.addCleanup(operator_forward.set_client, None)
        env = patch.dict(os.environ, {
            "VIDEO_ENGINE_CLUSTER_MCP_URL": "http://cluster.example:8080/mcp",
            "H3_FASTH3_RUNTIME_TOKEN": "test-runtime-token",
            "H3_RUNTIME_ROUTES": json.dumps({
                "h3-fasth3": {"url": "http://fasth3.example:8000", "version": "v1"},
                "h3-singularity": {"url": "http://singularity.example:8000", "version": "v1"},
            }),
        })
        env.start()
        self.addCleanup(env.stop)
        self.executor = VideoExecutor(self.assets, self.tasks, self.runtime_client)
        self.executor.scheduler = MagicMock(enabled=True)
        ep = patch.object(server, "executor", self.executor)
        ep.start()
        self.addCleanup(ep.stop)
        auth = patch.object(server, "authorize", return_value={"user_id": "user-1", "organization_id": "org-1"})
        self.auth = auth.start()
        self.addCleanup(auth.stop)
        caller = CALLER.set({"user_id": "user-1", "organization_id": "org-1"})
        self.addCleanup(CALLER.reset, caller)
        png = io.BytesIO()
        Image.new("RGB", (1344, 768), (80, 70, 60)).save(png, "PNG")
        asset = self.assets.create_from_chunks(project_id="project-1", operation="test", filename="opening.png",
            media_type="image/png", chunks=[png.getvalue()])
        self.args = {"project_id": "project-1", "prompt": "<Picture 1> Same shot.",
            "model": "minimax-h3-ref2va", "route": "h3-fasth3", "duration_seconds": 12,
            "aspect_ratio": "16:9", "image_guidance": "first_frame",
            "references": {"images": [{"artifact_id": asset.artifact_id, "purpose": "opening frame"}]}}

    def preflight(self, **extra):
        return server.video_preflight(**{**self.args, **extra})

    def assert_no_production(self):
        self.assertEqual(self.runtime_requests, [])
        self.assertTrue(all(r.method == "GET" and r.url.path == "/api/v1/profile" for r in self.operator_requests))
        self.assertFalse(self.executor.scheduler.acquire.called)
        self.assertFalse(self.executor.scheduler.release.called)
        self.assertIsNone(self.tasks.find_idempotency("project-1", "preflight"))
        self.assertEqual(list(self.tasks.root.glob("video_task_*.json")), [])

    def test_shot_tool_discovery(self):
        tools = {x["name"]: x["inputSchema"] for x in server.registry.tools}
        for name in ("video.shot_preview", "video.shot_generate"):
            self.assertIn("shot_yaml", tools[name]["required"])
        self.assertIn("preview_digest", tools["video.shot_generate"]["required"])

    def test_shot_preview_and_authorized_submit(self):
        shot = """shot_id: rain
generation: {model: FastH3 Omni, mode: ref2va, size: [1344, 768], duration: 5, fps: 24, steps: 8, seed: 42}
references:
  images:
    - {id: lead, asset: portrait, role: identity}
    - {id: room, asset: room, role: environment}
    - {id: turn, asset: pose, role: guide}
director:
  subject: lead
  environment: room
  continuous_shot: true
  scene: Rain
  beats:
    - {time: [0, 5], action: Turn, camera: {framing: medium, angle: eye, movement: dolly}}
  guides: [{time_s: 4, image_id: turn}]
"""
        asset = self.args["references"]["images"][0]["artifact_id"]
        fixed = "vfa1_01990000-0000-7000-8000-000000000001"
        bindings = dict.fromkeys(["portrait", "room", "pose"], fixed)
        preview = server.video_shot_preview(shot, bindings).structured_content
        receipt = {"status": "committed", "artifact_id": fixed, "artifact": {"artifact_id": asset}}
        with patch("app.reference_inputs.import_station", return_value=receipt), patch.object(
                operator_forward, "forward", return_value={"task_id": "vec-test"}) as send:
            draft = server.video_shot_preview(shot).structured_content
            unbound = server.video_shot_generate("project-1", "key", shot, draft["digest"])
            self.assertTrue(unbound.is_error)
            bad = server.video_shot_generate("project-1", "key", shot, "changed", bindings)
            self.assertTrue(bad.is_error)
            send.assert_not_called()
            result = server.video_shot_generate("project-1", "key", shot, preview["digest"], bindings)
            self.assertFalse(result.is_error, result.structured_content)
            self.assertEqual(result.structured_content["task_id"], "vec-test")
            sent = send.call_args.args[1]
            self.assertEqual(sent["seed"], 42)
            self.assertEqual(sent["image_guides"], [{"image_index": 2, "frame_index": 96}])
            self.assertEqual(sent["prompt"], preview["request"]["prompt"])
            two_k = shot.replace("seed: 42}", "seed: 42, second_pass: {model: Regenerate-2K, enabled: true}}")
            stale = server.video_shot_generate("project-1", "key2", two_k, preview["digest"], bindings)
            self.assertTrue(stale.is_error)
            send.assert_called_once()
            new = server.video_shot_preview(two_k, bindings).structured_content
            result = server.video_shot_generate("project-1", "key2", two_k, new["digest"], bindings)
            self.assertFalse(result.is_error, result.structured_content)
            sent = send.call_args.args[1]
            self.assertEqual(sent["postprocess"], new["request"]["postprocess"])
            self.assertEqual(sent["image_guides"], new["request"]["image_guides"])
            self.assertEqual(sent["seed"], 42)

    def test_creation_reference_preflight_submit_and_read_only_recovery(self):
        self.profile["submissionLookup"] = True
        args = dict(self.args, mode="reference_to_video", duration_seconds=5,
                    prompt="  Rain at dusk.  ", quality_profile="fasth3-nvfp4")
        del args["image_guidance"]
        check = server.video_preflight(**args).structured_content
        self.assertTrue(check["submission_lookup"])
        self.assertEqual(check["prompt"], args["prompt"].strip())
        self.assertEqual(check["resolved_output"]["video_duration_seconds"], 124 / 24)
        self.assertEqual(check["reference_mapping"][0]["artifact_id"], args["references"]["images"][0]["artifact_id"])
        self.assert_no_production()

        key = "01980000-0000-7000-8000-000000000013:" + "a" * 64
        task = "vec-20261222000000-0001"
        calls = []

        def handle(request):
            params = json.loads(request.content)["params"]
            values = params["arguments"]
            calls.append(params["name"])
            self.assertEqual(values["project_id"], "project-1")
            self.assertEqual(request.headers["X-User-Id"], "user-1")
            if params["name"] == "videoh3.generate":
                self.assertEqual(values["request_id"], key)
                self.assertEqual(request.headers["X-Idempotency-Key"], key)
                for field in ("references", "prompt", "aspect_ratio", "duration_seconds", "quality_profile", "route"):
                    self.assertEqual(values[field], args[field])
            else:
                self.assertEqual(values, {"project_id": "project-1", "idempotency_key": key})
            receipt = {"task_id": task, "project_id": "project-1", "idempotency_key": key, "status": "queued"}
            return httpx.Response(200, json={"result": {"structuredContent": receipt}})

        operator_forward.set_client(self.enterContext(httpx.Client(transport=httpx.MockTransport(handle))))
        with patch.object(server, "_active_tasks", return_value=self.tasks):
            created = server.video_create(**args, idempotency_key=key).structured_content
            self.assertEqual(created["video_task_id"], task)
            for _ in range(2):
                found = server.video_status(project_id="project-1", idempotency_key=key).structured_content
                self.assertEqual((found["task_id"], found["video_task_id"]), (task, task))
        self.assertEqual(calls, ["videoh3.generate", "videoh3.status", "videoh3.status"])
        self.assert_no_production()

    def test_scaled_zero_is_validated_using_real_media_and_expected_frame_bucket(self):
        result = self.preflight()
        self.assertFalse(result.is_error)
        out = result.structured_content
        self.assertEqual(out["status"], "validated")
        self.assertEqual(out["runtime_readiness"], "operator_managed")
        self.assertTrue(out["wake_on_task"])
        self.assertFalse(out["runtime_verified"])
        self.assertFalse(out["gpu_verified"])
        self.assertEqual(out["resolved_output"]["width"], 1344)
        self.assertEqual(out["resolved_output"]["height"], 768)
        self.assertEqual(out["resolved_output"]["frames"], 294)
        self.assertEqual(out["reference_mapping"][0]["tag"], "<Picture 1>")
        self.assertEqual(out["reference_mapping"][0]["artifact_id"], self.args["references"]["images"][0]["artifact_id"])
        self.assertEqual(out["reference_media"]["images"][0]["width"], 1344)
        req = self.operator_requests[0]
        self.assertEqual((req.headers["X-User-Id"], req.headers["X-Organization-Id"], req.headers["X-Project-Id"]),
                         ("user-1", "org-1", "project-1"))
        self.assertNotIn("X-App-Manage", req.headers)
        self.assert_no_production()

    def test_postprocess_does_not_health_probe_other_cold_workers(self):
        result = self.preflight(postprocess={"regenerate_2k": {"grid_mode": "budget_1440p"},
                                             "interpolate": {"profile": "rife_2x"}})
        self.assertFalse(result.is_error)
        self.assertEqual(set(result.structured_content["postprocess"]), {"regenerate_2k", "interpolate"})
        self.assertEqual(result.structured_content["delivery_output"]["fps"], 48)
        self.assert_no_production()

    def test_wrong_media_project_missing_artifact_and_invalid_input_still_rejected(self):
        for extra in ({"duration_seconds": 16}, {"quality_profile": "du-0"}, {"references": {}},
                      {"project_id": "different-project"}, {"aspect_ratio": "9:16"},
                      {"references": {"images": [{"artifact_id": "art_missing", "purpose": "opening"}]}}):
            with self.subTest(extra=extra):
                result = self.preflight(**extra)
                self.assertTrue(result.is_error)
        self.assert_no_production()

    def test_acl_denial_precedes_operator_or_worker_access(self):
        self.auth.side_effect = PermissionError("project access denied")
        result = self.preflight()
        self.assertTrue(result.is_error)
        self.assertEqual(self.operator_requests, [])
        self.assert_no_production()

    def test_explicitly_stopped_and_broken_control_plane_are_not_passed(self):
        cases = [(200, {"appId": "video-engine-cluster", "stopped": True}, "APP_STOPPED"),
                 (200, {"appId": "video-engine-cluster"}, "operator_unavailable"),
                 (200, {"appId": "other", "stopped": False}, "operator_unavailable"),
                 (503, {}, "operator_unavailable"), (403, {}, "PERMISSION_DENIED"),
                 (302, {}, "operator_unavailable")]
        for status, profile, code in cases:
            with self.subTest(status=status, profile=profile):
                self.operator_status, self.profile = status, profile
                result = self.preflight()
                self.assertTrue(result.is_error)
                self.assertEqual(result.structured_content["error"]["code"], code)
        self.assert_no_production()

    def test_unforwarded_guidance_options_do_not_get_false_validation(self):
        for extra in ({"audio_guidance": "reference"}, {"audio_guidance": "timeline"}, {"image_guides": []}):
            with self.subTest(extra=extra):
                self.assertTrue(self.preflight(**extra).is_error)
        self.assert_no_production()

    def test_corrupt_real_media_is_not_validated_when_worker_is_cold(self):
        asset = self.assets.create_from_chunks(project_id="project-1", operation="test", filename="corrupt.png",
            media_type="image/png", chunks=[b"not a PNG"])
        result = self.preflight(references={"images": [{"artifact_id": asset.artifact_id, "purpose": "opening"}]})
        self.assertTrue(result.is_error)
        self.assertEqual(self.operator_requests, [])
        self.assert_no_production()

    def test_operator_admission_needs_no_legacy_worker_credentials(self):
        self.executor.fasth3_token = ""
        self.executor.singularity_token = ""
        for route in ("h3-fasth3", "h3-singularity"):
            with self.subTest(route=route):
                self.assertFalse(self.preflight(route=route).is_error)
        self.assert_no_production()

    def test_unreachable_control_plane_blocks_without_waking_worker(self):
        def down(request):
            raise httpx.ConnectError("control plane unreachable", request=request)
        client = httpx.Client(transport=httpx.MockTransport(down))
        self.addCleanup(client.close)
        operator_forward.set_client(client)
        result = self.preflight()
        self.assertTrue(result.is_error)
        self.assertEqual(result.structured_content["error"]["code"], "operator_unavailable")
        self.assert_no_production()

    def test_legacy_without_operator_keeps_runtime_health_requirement(self):
        with patch.dict(os.environ, {"VIDEO_ENGINE_CLUSTER_MCP_URL": ""}):
            result = self.preflight()
        self.assertTrue(result.is_error)
        self.assertEqual(result.structured_content["error"]["code"], "runtime_not_ready")
        self.assertEqual(self.operator_requests, [])
        self.assertEqual(len(self.runtime_requests), 1)

    def test_film_real_preflight_projection(self):
        from app.film import check_preflight, FIXED
        spec = {**self.args, **FIXED}
        check_preflight(spec, self.preflight(**FIXED))
        self.assert_no_production()

    def test_singularity_uses_same_operator_admission_without_gpu_probe(self):
        result = self.preflight(route="h3-singularity")
        self.assertFalse(result.is_error)
        self.assertEqual(result.structured_content["runtime_readiness"], "operator_managed")
        self.assert_no_production()


if __name__ == "__main__":
    unittest.main()
