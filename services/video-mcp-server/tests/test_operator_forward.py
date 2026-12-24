"""Video MCP -> operator app forwarding (T3.12 Video batch and T3.13 video-engine-cluster).

Covers the D4 forwarding aliases (video.lipsync, video.character_swap,
video.regenerate_2k, video.interpolate, video.depth), FastH3 / Singularity
generation routed to video-engine-cluster, identity/idempotency pass-through,
APP_STOPPED propagation, no local queue or :5056 lease, status forwarding, the
capability projection, and the removal of Kubernetes Lease / Deployment scale code.
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx

from app import operator_forward, server
from app.delivery import CALLER

APP_DIR = Path(__file__).resolve().parents[1] / "app"
ENV = {
    "H3_MOTION_TRANSFER_OPERATOR_MCP_URL": "http://h3-motion-control:8080/mcp",
    "VIDEO_ENGINE_CLUSTER_MCP_URL": "http://video-engine-cluster-control:8080/mcp",
    "VIDEO_LIPSYNC_OPERATOR_MCP_URL": "http://video-lipsync-control:8080/mcp",
    "TELA_OPERATOR_MCP_URL": "http://tela-control:8080/mcp",
    "H3_CHARSWAP_OPERATOR_MCP_URL": "http://h3-charswap-control:8080/mcp",
}
CALLER_ID = {"user_id": "user-1", "organization_id": "org-1"}


class OperatorForwardTests(unittest.TestCase):
    def test_motion_tools_are_advertised_with_their_call_schemas(self):
        for name in ("video.motion_transfer", "video.motion_transfer.preview"):
            with self.subTest(name=name):
                schemas = [tool["inputSchema"] for tool in server.registry.tools if tool["name"] == name]
                self.assertEqual(schemas, [server.mcp._tool_manager.get_tool(name).parameters])

    def setUp(self):
        self.requests: list[httpx.Request] = []
        self.stopped = False

        def respond(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            body = json.loads(request.content)
            name = body["params"]["name"]
            if self.stopped:
                err_doc = {
                    "code": "APP_STOPPED",
                    "error_code": "APP_STOPPED",
                    "message": "APP_STOPPED: application is stopped",
                    "error": {"code": "APP_STOPPED", "message": "APP_STOPPED: application is stopped"},
                }
                return httpx.Response(409, json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_doc)}],
                        "structuredContent": err_doc,
                        "isError": True,
                    },
                })
            prefix = "vec" if name.startswith("videoh3.") else "vls" if name.startswith("videolipsync.") else "hcs"
            task_id = body["params"]["arguments"].get("task_id") or f"{prefix}-20261209000000-0001"
            ok_doc = {"task_id": task_id, "status": "queued", "canonical_tool": name, "app_id": "x"}
            return httpx.Response(200, json={
                "jsonrpc": "2.0",
                "id": body["id"],
                "result": {
                    "content": [{"type": "text", "text": json.dumps(ok_doc)}],
                    "structuredContent": ok_doc,
                    "isError": False,
                },
            })

        self.client = httpx.Client(transport=httpx.MockTransport(respond))
        operator_forward.set_client(self.client)
        self.addCleanup(operator_forward.set_client, None)
        self.addCleanup(self.client.close)
        env = patch.dict("os.environ", ENV)
        env.start()
        self.addCleanup(env.stop)
        auth = patch.object(server, "authorize", return_value=CALLER_ID)
        auth.start()
        self.addCleanup(auth.stop)
        token = CALLER.set(CALLER_ID)
        self.addCleanup(CALLER.reset, token)
        # Any local queue/lease activity would hit these mocks.
        self.scheduler = patch.object(server.executor, "scheduler", MagicMock(enabled=True))
        self.scheduler.start()
        self.addCleanup(self.scheduler.stop)

    def payload(self, i=-1) -> dict:
        return json.loads(self.requests[i].content)

    def assert_no_local_execution(self):
        sched = server.executor.scheduler
        self.assertFalse(sched.acquire.called or sched.downgrade.called or sched.release.called,
                         "forwarded alias must not hold a :5056 lease or queue locally")

    def test_lipsync_is_forwarding_alias_with_identity_and_idempotency(self):
        res = server.video_lipsync(project_id="prj-1", idempotency_key="video_task_" + "a" * 32,
                                   source_video_artifact_id="art_" + "1" * 32, audio_artifact_id="art_" + "2" * 32)
        out = res.structured_content
        self.assertEqual((out["deprecated_alias"], out["canonical_tool"], out["operator_app_id"]),
                         (True, "videolipsync.sync", "video-lipsync"))
        self.assertTrue(out["task_id"].startswith("vls-"))
        req = self.requests[-1]
        self.assertEqual(str(req.url), ENV["VIDEO_LIPSYNC_OPERATOR_MCP_URL"])
        self.assertEqual((req.headers["X-User-Id"], req.headers["X-Organization-Id"], req.headers["X-Project-Id"]),
                         ("user-1", "org-1", "prj-1"))
        args = self.payload()["params"]["arguments"]
        self.assertEqual(self.payload()["params"]["name"], "videolipsync.sync")
        self.assertEqual(args["request_id"], "video_task_" + "a" * 32)
        self.assertEqual(req.headers["X-Idempotency-Key"], args["request_id"])
        self.assertEqual((args["inference_steps"], args["audio_mix_mode"]), (20, "driver_wav"))
        self.assert_no_local_execution()

    def test_character_swap_alias_targets_its_own_operator(self):
        res = server.video_character_swap(project_id="prj-1", idempotency_key="k1", source_artifact_id="art_v",
                                          character_image_artifact_id="art_i", prompt="Replace the man.")
        out = res.structured_content
        self.assertEqual((out["canonical_tool"], out["operator_app_id"], out["deprecated_alias"]),
                         ("h3charswap.swap", "video-minimax-h3-character-swap", True))
        self.assertEqual(str(self.requests[-1].url), ENV["H3_CHARSWAP_OPERATOR_MCP_URL"])
        self.assert_no_local_execution()

    def test_engine_cluster_aliases(self):
        r2k = server.video_regenerate_2k(project_id="prj-1", idempotency_key="k2", source_artifact_id="art_m1",
                                         postprocess={"interpolate": {"profile": "rife_2x"}}).structured_content
        self.assertEqual((r2k["canonical_tool"], r2k["deprecated_alias"]), ("videoh3.regenerate2k", True))
        self.assertEqual(self.payload()["params"]["arguments"]["postprocess"], {"interpolate": {"profile": "rife_2x"}})
        rife = server.video_interpolate(source_artifact_id="art_m2", project_id="prj-1", idempotency_key="k3").structured_content
        self.assertEqual(rife["canonical_tool"], "videoh3.interpolate")
        depth = server.video_depth(source_artifact_id="art_m3", project_id="prj-1", idempotency_key="k4").structured_content
        self.assertEqual(depth["canonical_tool"], "videoh3.depth")
        self.assertTrue(all(str(r.url) == ENV["VIDEO_ENGINE_CLUSTER_MCP_URL"] for r in self.requests))
        self.assert_no_local_execution()

    def test_fasth3_and_singularity_generation_run_in_engine_cluster(self):
        for route in ("h3-fasth3", "h3-singularity"):
            out = server.video_generate(project_id="prj-1", idempotency_key=f"gen-{route}", model="minimax-h3-ref2va",
                                        prompt="rain", duration_seconds=5, aspect_ratio="16:9", references={},
                                        route=route, postprocess={"regenerate_2k": {"grid_mode": "budget_1440p"},
                                                                  "interpolate": {"profile": "rife_2x"}}).structured_content
            self.assertEqual((out["canonical_tool"], out["operator_app_id"]), ("videoh3.generate", "video-engine-cluster"))
            self.assertNotIn("deprecated_alias", out)
            args = self.payload()["params"]["arguments"]
            self.assertEqual(args["route"], route)
            self.assertEqual(set(args["postprocess"]), {"regenerate_2k", "interpolate"})
        self.assert_no_local_execution()

    def test_local_h3_first_frame_survives_both_generation_aliases(self):
        for generate in (server.video_create, server.video_generate):
            with self.subTest(alias=generate.__name__):
                references = {"images": [{"artifact_id": "art_opening", "purpose": "opening"},
                                          {"artifact_id": "art_identity", "purpose": "identity"}],
                              "videos": [], "audios": []}
                generate(project_id="prj-1", idempotency_key="first-frame-" + generate.__name__,
                         model="minimax-h3-ref2va", prompt="same shot", duration_seconds=5,
                         aspect_ratio="16:9", references=references, route="h3-fasth3",
                         image_guidance="first_frame")
                args = self.payload()["params"]["arguments"]
                self.assertEqual(args["image_guidance"], "first_frame")
                self.assertEqual(args["references"], references)
                self.assert_no_local_execution()

    def test_routes_outside_the_cluster_are_not_forwarded(self):
        with patch.object(server.titles, "create", side_effect=RuntimeError("local path")):
            with self.assertRaises(Exception):
                server.video_generate.__wrapped__(project_id="prj-1", idempotency_key="g", model="minimax-h3-ref2va",
                                                  prompt="x", duration_seconds=5, aspect_ratio="16:9", references={}, route="h3-sol")
        self.assertEqual(self.requests, [])

    def test_app_stopped_is_returned_not_bypassed(self):
        self.stopped = True
        out = server.video_lipsync(project_id="prj-1", idempotency_key="video_task_" + "b" * 32,
                                   source_video_artifact_id="art_" + "1" * 32, audio_artifact_id="art_" + "2" * 32).structured_content
        self.assertEqual((out["status"], out["error"]["code"], out["deprecated_alias"]), ("failed", "APP_STOPPED", True))
        gen_out = server.video_create(project_id="prj-1", idempotency_key="video_task_" + "c" * 32,
                                      model="minimax-h3-ref2va", prompt="x").structured_content
        self.assertEqual((gen_out["status"], gen_out["error"]["code"]), ("failed", "APP_STOPPED"))
        self.assert_no_local_execution()

    def test_unreachable_operator_control_plane_returns_app_stopped_not_channel_unavailable(self):
        def refuse(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection refused", request=request)

        down_client = httpx.Client(transport=httpx.MockTransport(refuse))
        operator_forward.set_client(down_client)
        self.addCleanup(down_client.close)
        for fn in (
            lambda: server.video_create(project_id="prj-1", idempotency_key="k-down-1", model="minimax-h3-ref2va", prompt="x"),
            lambda: server.video_depth(source_artifact_id="art_" + "1" * 32, project_id="prj-1", idempotency_key="k-down-2"),
            lambda: server.video_interpolate(source_artifact_id="art_" + "1" * 32, project_id="prj-1", idempotency_key="k-down-3"),
        ):
            out = fn().structured_content
            self.assertEqual(out["status"], "failed")
            self.assertEqual(out["error"]["code"], "APP_STOPPED")
        self.assert_no_local_execution()

    def test_external_channel_model_without_route_is_not_hijacked_to_engine_cluster(self):
        with patch.object(server.titles, "create", side_effect=RuntimeError("external_channel_path")):
            with self.assertRaises(RuntimeError):
                server.video_create.__wrapped__(project_id="prj-1", idempotency_key="k-grok",
                                                model="grok-imagine-video-1.5", prompt="x")
        self.assertEqual(self.requests, [])

    def test_operator_task_status_is_forwarded(self):
        out = server.video_status(video_task_id="vec-20261209000000-0007").structured_content
        self.assertEqual((out["task_id"], out["canonical_tool"]), ("vec-20261209000000-0007", "videoh3.status"))
        out = server.video_lipsync_status("vls-20261209000000-0001").structured_content
        self.assertEqual(out["canonical_tool"], "videolipsync.status")

    def test_operator_task_cancel_is_forwarded_for_engine_cluster_and_siblings(self):
        for tid, expected_tool in (
            ("vec-20261215020422-0243", "videoh3.cancel"),
            ("vls-20261215020422-0001", "videolipsync.cancel"),
            ("hcs-20261215020422-0002", "h3charswap.cancel"),
            ("hmt-20261215020422-0003", "h3motion.cancel"),
        ):
            with self.subTest(task_id=tid):
                out = server.video_cancel(task_id=tid).structured_content
                self.assertEqual(out["canonical_tool"], expected_tool)
                self.assertEqual(self.payload()["params"]["name"], expected_tool)
                self.assertEqual(self.payload()["params"]["arguments"]["task_id"], tid)
                self.assertNotIn("request_id", self.payload()["params"]["arguments"])
        self.assert_no_local_execution()

    def test_h3_operator_route_health_distinguishes_scaled_to_zero_degraded_and_stopped(self):
        profile_payload: dict = {"appId": "video-engine-cluster", "stopped": False, "queueState": {"busy": False}}

        def respond_profile(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/api/v1/profile"):
                return httpx.Response(200, json=profile_payload)
            return httpx.Response(404)

        prof_client = httpx.Client(transport=httpx.MockTransport(respond_profile))
        operator_forward.set_client(prof_client)
        self.addCleanup(prof_client.close)

        cold = operator_forward.h3_operator_route_health("h3-fasth3")
        self.assertEqual(cold["readiness"], "scaled_to_zero")
        self.assertTrue(cold["wake_on_task"])

        profile_payload["queueState"] = {
            "busy": True,
            "active_task_id": "vec-20261215020202-0242",
            "recent_failures": {
                "video-minimax-h3-fasth3": {
                    "workload": "video-minimax-h3-fasth3",
                    "error_code": "omni_start_failed",
                    "message": "LocalEntryNotFoundError",
                    "retryable": False,
                }
            },
        }
        degraded = operator_forward.h3_operator_route_health("h3-fasth3")
        self.assertEqual(degraded["readiness"], "degraded")
        self.assertEqual(degraded["last_error"]["error_code"], "omni_start_failed")

        preflight = operator_forward.h3_preflight_admission(project_id="prj-1", route="h3-fasth3")
        self.assertEqual(preflight["runtime_readiness"], "degraded")
        self.assertIn("omni_start_failed", preflight["engine_notice"])
        self.assertTrue(preflight["cancellable_while_queued"])

        profile_payload["stopped"] = True
        stopped = operator_forward.h3_operator_route_health("h3-fasth3")
        self.assertEqual(stopped["readiness"], "stopped")
        self.assertFalse(stopped["wake_on_task"])

    def test_motion_task_reads_use_original_task(self):
        for query, tool in ((server.video_result, "h3motion.result"),
                            (server.video_motion_transfer_preview, "h3motion.preview")):
            with self.subTest(tool=tool):
                out = query("hmt-original").structured_content
                params = self.payload()["params"]
                self.assertEqual(params["name"], tool)
                self.assertEqual(params["arguments"]["task_id"], "hmt-original")
                self.assertNotIn("request_id", params["arguments"])
                self.assertEqual(out["video_task_id"], "hmt-original")
        self.assert_no_local_execution()

    def test_explicit_motion_preflight_with_character_image(self):
        for selector in ("operation", "route", "mode"):
            with self.subTest(selector=selector):
                server.video_preflight(project_id="project-a", **{selector: "motion_transfer"},
                                       source_artifact_id="dance", character_image_artifact_id="shuning")
                params = self.payload()["params"]
                self.assertEqual(params["name"], "h3motion.preflight")
                self.assertEqual(params["arguments"]["character_image_artifact_id"], "shuning")
                self.assertNotIn("request_id", params["arguments"])
        self.assert_no_local_execution()

    def test_motion_transfer_uses_independent_operator(self):
        operator_forward.forward("video.motion_transfer", {"source_artifact_id": "source"},
                                 project_id="project-a", idempotency_key="motion-1")
        request = self.requests[-1]
        self.assertEqual(request.url.host, "h3-motion-control")
        self.assertEqual(json.loads(request.content)["params"]["name"], "h3motion.transfer")
        self.assertEqual(operator_forward.operator_for_task("hmt-example"), operator_forward.MOTION_TRANSFER)
        self.assertEqual(operator_forward.operator_for_task("hcs-example"), operator_forward.CHARSWAP)

    def test_capabilities_point_at_operator_tools(self):
        caps = operator_forward.capabilities()
        self.assertEqual(caps["video-engine-cluster"]["tools"],
                         ["videoh3.depth", "videoh3.generate", "videoh3.interpolate", "videoh3.regenerate2k"])
        self.assertEqual(caps["video-lipsync"]["tools"], ["videolipsync.sync"])
        self.assertEqual(caps["video-minimax-h3-character-swap"]["tools"], ["h3charswap.swap"])
        self.assertTrue(all(c["configured"] for c in caps.values()))
        self.assertEqual(server.executor.delivery.character_swap_capability()["readiness"], "operator_managed")

    def test_without_operator_url_alias_is_not_used(self):
        with patch.dict("os.environ", {"VIDEO_LIPSYNC_OPERATOR_MCP_URL": ""}):
            self.assertIsNone(server._operator_alias("video.lipsync", "lipsync", "prj", "k", {}))
            self.assertIsNone(operator_forward.operator_for_task("vls-1"))


class RetiredKubernetesAccessTests(unittest.TestCase):
    def test_video_mcp_has_no_k8s_lease_or_deployment_scale_code(self):
        banned = [re.compile(p) for p in (r"deployments/\{?[a-z_]*\}?/?scale", r"deployments/[^\"']*/scale",
                                          r"coordination\.k8s\.io", r"gpu-task-h3", r"kubernetes\.default\.svc",
                                          r"patch_scale|get_scale|scale_engine|engine_replicas")]
        hits = []
        for path in APP_DIR.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            hits += [f"{path.name}: {p.pattern}" for p in banned if p.search(text)]
        self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main()
