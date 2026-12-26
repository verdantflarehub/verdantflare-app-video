import asyncio
import base64
import hashlib
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from jsonschema import validate
from mcp.server.mcpserver.exceptions import ToolError

from app import server
from app.artifacts import ArtifactError, ArtifactStore
from app.executor import VideoExecutor
from app.tasks import TaskStore


class SkillContractTest(unittest.TestCase):
    def test_registration_obeys_studio_domain_operation_contract(self):
        names = [tool["name"] for tool in server.registry.tools]
        self.assertEqual(len(names), len(set(names)))
        for tool in server.registry.tools:
            self.assertRegex(tool["name"], r"^video(?:\.[a-z][a-z0-9_]*)+$")
            self.assertTrue(tool["description"])
            self.assertEqual(tool["inputSchema"]["type"], "object")

    def test_retired_transfers_absent_from_both_catalogs_and_dispatch(self):
        native = {tool.name: tool.input_schema for tool in asyncio.run(server.mcp.list_tools())}
        advertised = {tool["name"]: tool["inputSchema"] for tool in server.registry.tools}
        self.assertEqual(native["video.preflight"], advertised["video.preflight"])
        for schema in (native, advertised):
            self.assertNotIn("original", schema["video.result"]["properties"])
        for name in ("video.import", "artifact.import", "video.import_prepare", "video.import_chunk",
                     "video.import_status", "video.import_commit"):
            with self.subTest(name=name):
                self.assertNotIn(name, native)
                self.assertNotIn(name, advertised)
                self.assertIsNone(server.mcp._tool_manager.get_tool(name))
                with mock.patch.object(self.executor, "import_image", side_effect=AssertionError):
                    with self.assertRaisesRegex(ToolError, "Unknown tool"):
                        asyncio.run(server.mcp.call_tool(name, self.args))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.env = mock.patch.dict(os.environ, {"H3_RUNTIME_ROUTE": "h3", "H3_RUNTIME_ROUTES": "",
                                               "H3_SOL_RUNTIME_URL": "", "FAL_KEY": ""})
        self.env.start()
        self.addCleanup(self.env.stop)
        root = Path(self.temp.name)
        self.executor = VideoExecutor(ArtifactStore(root), TaskStore(root))
        self.addCleanup(self.executor.client.close)
        self.patch = mock.patch.object(server, "executor", self.executor)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.payload = b"\x89PNG\r\n\x1a\nfixture"
        self.args = dict(project_id="demo", filename="reference.png",
                         expected_sha256=hashlib.sha256(self.payload).hexdigest(),
                         content_base64=base64.b64encode(self.payload).decode())

    def test_internal_import_retains_project_isolation(self):
        tools = {tool.name for tool in asyncio.run(server.mcp.list_tools())}
        advertised = {tool["name"] for tool in server.registry.tools}
        self.assertTrue({"video.capabilities", "video.create"} <= tools & advertised)
        result = server.video_import(**self.args).structured_content
        record = self.executor.artifacts.get(result["artifact"]["artifact_id"], "demo")
        self.assertEqual(self.executor.artifacts.content_path(record).read_bytes(), self.payload)
        self.assertEqual(record.sha256, self.args["expected_sha256"])
        with self.assertRaises(ArtifactError):
            self.executor.artifacts.get(record.artifact_id, "other")

    def test_import_rejects_bad_hash_payload_and_ambiguous_source(self):
        for updates in ({"expected_sha256": "0" * 64}, {"content_base64": "%%%"},
                        {"content_base64": base64.b64encode(b"not an image").decode()},
                        {"content_base64": "A" * (4194304 + 4)},
                        {"source_url": "https://example.invalid/asset.png"}):
            with self.subTest(updates=list(updates)), mock.patch.object(self.executor.client, "post") as post:
                result = server.video_import(**{**self.args, **updates}).model_dump(by_alias=True)
                self.assertTrue(result["isError"])
                expected = "operation_failed" if "expected_sha256" in updates else "invalid_request"
                self.assertEqual(result["structuredContent"]["error"]["code"], expected)
                self.assertEqual(result["structuredContent"]["error"]["source"], "video")
                post.assert_not_called()
        self.assertEqual(list(self.executor.artifacts.artifacts_root.glob("art_*")), [])

    def test_capabilities_do_not_claim_configuration_is_readiness(self):
        with mock.patch.object(self.executor.client, "get", side_effect=AssertionError("network")):
            result = server.video_capabilities().structured_content
        self.assertEqual(result["default_route"], "h3")
        self.assertIn("16:9", result["model_specification"]["aspect_ratios"])
        routes = {r["route"]: r for r in result["routes"]}
        self.assertNotIn("fal", routes)
        self.assertEqual(result["channel_capabilities"]["fal"]["state"], "unavailable")
        self.assertEqual(routes["h3"]["readiness"], "not_checked")
        self.assertEqual(routes["h3"]["aspect_ratios"], ["9:16"])

    def test_schema_accepts_15_seconds_but_unsupported_combination_creates_no_task(self):
        artifact = server.video_import(**self.args).structured_content["artifact"]
        request = dict(project_id="demo", idempotency_key="shot/v1", prompt="A shot",
                       duration_seconds=15, aspect_ratio="16:9", route="h3",
                       references={"images": [{"artifact_id": artifact["artifact_id"], "purpose": "identity"}]})
        schema = next(t["inputSchema"] for t in server.registry.tools if t["name"] == "video.create")
        validate(request, schema)
        with mock.patch.object(self.executor.client, "post") as post:
            result = server.video_create(**request).model_dump(by_alias=True)
            self.assertTrue(result["isError"])
            self.assertEqual(result["structuredContent"]["error"]["code"], "invalid_request")
            post.assert_not_called()
        self.assertIsNone(self.executor.tasks.find_idempotency("demo", "shot/v1"))

    def test_create_uses_host_default_and_preserves_idempotency(self):
        artifact = server.video_import(**self.args).structured_content["artifact"]
        args = dict(project_id="demo", idempotency_key="shot/v1", prompt="A shot", duration_seconds=15, aspect_ratio="9:16",
                    references={"images": [{"artifact_id": artifact["artifact_id"], "purpose": "identity"}]})
        import httpx
        def reply(request):
            return httpx.Response(200, json={"id": "runtime-task"})
        with httpx.Client(transport=httpx.MockTransport(reply)) as client:
            self.executor.client = client
            first = server.video_create(**args).structured_content
            second = server.video_create(**args).structured_content
        self.assertEqual(first["task_id"], second["task_id"])
        record = self.executor.tasks.get(first["task_id"])
        self.assertEqual(record.request["route"], "h3")
        self.assertEqual(record.request["duration_seconds"], 15)
