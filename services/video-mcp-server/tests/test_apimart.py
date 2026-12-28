import hashlib
import json
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import httpx

from app.channel_catalog import project
from app.channel_specs import external_routes
from app.providers.apimart import APIMartAdapter, PIX, MUSE

ENV = {"APIMART_VIDEO_CHANNEL_URL": "https://channel.example", "APIMART_VIDEO_EXECUTION_TOKEN": "x"*40}
CALL = "12345678-1234-1234-1234-123456789012"


def request():
    return dict(model=PIX, project_id="project", channel_account_id="account", mode="text_to_video",
                prompt="ocean", duration_seconds=5, aspect_ratio="16:9", references={})


class APIMartAdapterTests(unittest.TestCase):
    def test_installed_models_stay_read_only_until_order_support(self):
        adapter = APIMartAdapter(None, env=ENV)
        def read(channel, *_):
            caps = [] if channel != "apimart" else [
                dict(capability_id="video.generate." + model.replace("-", "_"), model_id=model,
                     display_name="Test", type="video", operation="video.generate",
                     parameter_schema={"properties": {"mode": {"enum": ["text_to_video"]}}},
                     execution_state="enabled") for model in (PIX, MUSE)]
            return dict(schema_version=1, channel_id=channel, state="available", version="test", capabilities=caps)
        executor = SimpleNamespace(apimart=adapter, catalog=SimpleNamespace(snapshot=lambda: {"channels": []}),
            fal=SimpleNamespace(gateway_url="", gateway_token=""), grok=SimpleNamespace(channel_url="", channel_token=""),
            google=SimpleNamespace(channel_url="", channel_token=""), higgsfield=SimpleNamespace(url="", token=""))
        with patch("app.channel_catalog.read_directory", side_effect=read), patch(
                "app.channel_registry.ChannelRegistry.snapshot", return_value={"apimart": {"lease_valid": True}}):
            result = project(executor)
        routes = external_routes(adapter.capabilities(), result)
        self.assertEqual({r["model"] for r in routes}, {PIX, MUSE})
        self.assertFalse(any(r["can_submit"] for r in routes))
        with self.assertRaisesRegex(ValueError, "order_adapter_unavailable"):
            adapter.create(**request())

    def test_disconnect_only_looks_up_original(self):
        seen = []
        def handler(req):
            seen.append(req.method)
            self.assertEqual(req.headers["X-Caller-Id"], "video-mcp")
            self.assertEqual(req.headers["X-Project-Id"], "project")
            if req.method == "POST":
                self.assertEqual(req.url.path, "/v1/calls")
                self.assertEqual(json.loads(req.content)["operation_id"], "task")
                raise httpx.ReadTimeout("lost")
            self.assertEqual(req.url.path, "/v1/calls/by-idempotency/task")
            return httpx.Response(200, json=dict(task_id="task", model=PIX, call_id=CALL,
                status="queued", accepted=1, collection="pending", estimate_usd=None, rate_version="unknown",
                settlement_usd=None))
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            result = APIMartAdapter(client, env=ENV).submit("org", "task", request())
        self.assertEqual(result["call_id"], CALL)
        self.assertEqual(seen, ["POST", "GET"])

    def test_original_and_hash(self):
        with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, content=b"data"))) as client:
            adapter = APIMartAdapter(client, env=ENV)
            receipt = dict(call_id=CALL, size=4, sha256=hashlib.sha256(b"data").hexdigest())
            self.assertEqual(adapter.original("org", "project", receipt), b"data")
            with self.assertRaises(ValueError):
                adapter.original("org", "project", receipt | dict(sha256="bad"))

    def test_reference_resolution(self):
        adapter = APIMartAdapter(None, env=ENV)
        item = {"artifact_id": "asset", "ref_name": "boat"}
        value = request() | dict(mode="reference", references={"images": [item]})
        def resolve(project_id, kind, asset):
            self.assertEqual((project_id, kind, asset), ("project", "images", "asset"))
            return dict(artifact_id=asset, version="v1", url="https://media.example/item")
        self.assertEqual(adapter.prepare(value, resolve)["references"]["images"][0]["ref_name"], "boat")
        item["url"] = "https://untrusted.example"
        with self.assertRaises(ValueError):
            adapter.prepare(value, resolve)


class ReferenceAccessTests(unittest.TestCase):
    def test_only_export_preapproved_version(self):
        import base64
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock
        from app.artifacts import ArtifactNotFound, ArtifactStore
        from app.providers.apimart_inputs import resolve_input
        with tempfile.TemporaryDirectory() as directory, patch.dict(
                "os.environ", {"APIMART_VIDEO_REFERENCE_EXPORT": "versioned-s3"}), patch(
                "app.providers.apimart_inputs.S3Archive.from_environment") as factory:
            store = ArtifactStore(Path(directory))
            payload = b"%PDF-1.4 fixture"
            item = store.create_from_chunks(project_id="project", operation="video.test", filename="brief.pdf",
                                            media_type="application/pdf", chunks=[payload])
            archive = Mock(bucket="approved")
            factory.return_value = archive
            check = {"VersionId": "immutable", "ContentLength": len(payload),
                     "ChecksumSHA256": base64.b64encode(hashlib.sha256(payload).digest()).decode()}
            archive.client.head_object.return_value = check
            archive.client.generate_presigned_url.return_value = "https://media.example/fixture"
            with self.assertRaises(ArtifactNotFound):
                resolve_input(store, "other", "documents", item.artifact_id)
            factory.assert_not_called()
            result = resolve_input(store, "project", "documents", item.artifact_id)
            self.assertEqual(result["version"], "immutable")
            self.assertEqual(result["format"], "pdf")
            signed = archive.client.generate_presigned_url.call_args.kwargs
            self.assertEqual(signed["Params"]["VersionId"], "immutable")
            self.assertEqual(signed["HttpMethod"], "GET")
            for bad in ({"VersionId": "null"}, {"ChecksumSHA256": "wrong"}, {"ContentLength": 0}):
                archive.client.head_object.return_value = check | bad
                with self.assertRaisesRegex(ValueError, "reference_version_unavailable"):
                    resolve_input(store, "project", "documents", item.artifact_id)
            self.assertEqual(archive.client.generate_presigned_url.call_count, 1)
            archive.client.put_object.assert_not_called()
