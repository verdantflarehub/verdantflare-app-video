"""Tests for ComfyUI published workflow dynamic projection and execution in Video MCP."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import httpx
from PIL import Image

from app import server
from app.artifacts import ArtifactStore
from app.channel_errors import ChannelError
from app.content_rating import ContentRatingStore
from app.dashboard import public_task, task_presentation
from app.delivery import CALLER
from app.executor import VideoExecutor
from app.providers.comfyui import is_allowed_comfyui_origin
from app.tasks import TaskConflict, TaskStore

ORG_A = "0196ed00-0000-7000-8000-0000000000aa"
ORG_B = "0196ed00-0000-7000-8000-0000000000bb"
USER_A = "0196ed00-0000-7000-8000-000000000001"
PROJ_A = "0196ed00-0000-7000-8000-000000000111"
STUDIO_IN_ART = "0196ed00-0000-7000-8000-000000000222"
STUDIO_OUT_ART = "0196ed00-0000-7000-8000-000000000333"
REMOTE_TASK_ID = "0196ed00-0000-7000-8000-000000000444"
INSTANCE_ID = "0196ed00-0000-7000-8000-000000000555"


def _video_workflow_spec() -> dict[str, object]:
    return {
        "schema_version": "v1",
        "endpoint_slug": "wan-i2v-local",
        "version": "1.0.0",
        "display_name": "Wan 2.1 图生视频工作流",
        "output_modality": "video",
        "mount_channel": "video",
        "reproducibility_level": "strict",
        "seed_policy": "exposed",
        "vram_budget_mib": 18432,
        "exposed_inputs": [
            {
                "name": "prompt",
                "param_type": "string",
                "node_id": "6",
                "input_key": "text",
                "required": True,
                "min_length": 1,
                "max_length": 2000,
            },
            {
                "name": "first_frame",
                "param_type": "artifact_image",
                "node_id": "12",
                "input_key": "image",
                "required": True,
            },
            {
                "name": "steps",
                "param_type": "integer",
                "node_id": "3",
                "input_key": "steps",
                "required": False,
                "default_value": 24,
                "minimum": 4,
                "maximum": 50,
            },
            {
                "name": "motion_bucket",
                "param_type": "enum",
                "node_id": "9",
                "input_key": "motion",
                "required": False,
                "default_value": "smooth",
                "enum_values": ["calm", "smooth", "dynamic"],
            },
        ],
        "outputs": [
            {
                "name": "video",
                "node_id": "20",
                "output_kind": "video",
                "mime_type": "video/mp4",
            }
        ],
    }


class ComfyUIVideoLocalChannelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.published = True
        self.remote_state = "running"
        self.cancel_calls: list[dict[str, object]] = []
        self.invoke_calls: list[dict[str, object]] = []
        self.upload_commits: list[str] = []
        self.station_requests = []
        self.versions = {}
        self.drop_resolve = None
        self.video_bytes = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isomsynthetic-comfyui-video"
        self.video_sha256 = hashlib.sha256(self.video_bytes).hexdigest()
        self.out_version = dict(store_id=INSTANCE_ID, artifact_id=STUDIO_OUT_ART,
                                version_id="0196ed00-0000-7000-8000-000000000334", organization_id=ORG_A,
                                source=dict(project_id=PROJ_A, kind="task_output", service_id="comfyui",
                                            run_id=REMOTE_TASK_ID, task_id=REMOTE_TASK_ID),
                                sha256=self.video_sha256, size=len(self.video_bytes), mime="video/mp4")
        self.fixed_output = "vfa1_" + self.out_version["version_id"]

        self.env = mock.patch.dict(
            os.environ,
            {
                "COMFYUI_INTERNAL_ORIGIN": "http://comfyui-manager.verdantflare-app.svc.cluster.local:8091",
                "COMFYUI_INTERNAL_TOKEN": "comfy-internal-token-1234567890",
                "COMFYUI_ORGANIZATION_ID": ORG_A,
                "VIDEO_ARTIFACT_SERVICE_URL": "http://station-core.verdantflare-station.svc.cluster.local:8080",
                "VIDEO_ARTIFACT_SERVICE_TOKEN": "station-artifact-token-1234567890",
                "VIDEO_PROJECT_SERVICE_URL": "http://project.verdantflare-app.svc.cluster.local:8080",
                "VIDEO_PROJECT_SERVICE_TOKEN": "video-project-token-1234567890",
                "H3_RUNTIME_ROUTE": "h3",
                "H3_RUNTIME_ROUTES": "",
                "FAL_KEY": "",
            },
            clear=False,
        )
        self.env.start()
        self.addCleanup(self.env.stop)

        def transport_handler(req: httpx.Request) -> httpx.Response:
            path = req.url.path
            if path.startswith("/v2/artifacts/"):
                self.station_requests.append((req.method, path))
            if path == "/internal/v1/project/open" and req.method == "POST":
                if req.headers.get("Authorization") != "Bearer video-project-token-1234567890":
                    return httpx.Response(401, json={"error": "unauthorized"})
                p_body = json.loads(req.content.decode("utf-8"))
                req_org = (req.headers.get("X-Organization-Id") or "").strip().lower()
                req_uid = (req.headers.get("X-User-Id") or "").strip().lower()
                if p_body.get("project_id") != PROJ_A or req_org != ORG_A or req_uid != USER_A:
                    return httpx.Response(403, json={"error": "forbidden"})
                return httpx.Response(200, json={"ok": True, "project_id": PROJ_A})
            if path == "/internal/v1/comfyui/published-channels":
                if req.headers.get("Authorization") != "Bearer comfy-internal-token-1234567890":
                    return httpx.Response(401, json={"error": "unauthorized"})
                body = json.loads(req.content.decode("utf-8"))
                if body.get("organization_id") != ORG_A or body.get("mount_channel") != "video" or not self.published:
                    return httpx.Response(200, json={"items": []})
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "published_api_id": "0196ed00-0000-7000-8000-000000000999",
                                "catalog_model_id": "comfyui:wan-i2v-local@1.0.0",
                                "engine": "comfyui",
                                "channel_id": "local",
                                "organization_id": ORG_A,
                                "project_id": PROJ_A,
                                "endpoint_slug": "wan-i2v-local",
                                "version": "1.0.0",
                                "display_name": "Wan 2.1 图生视频工作流",
                                "output_modality": "video",
                                "mount_channel": "video",
                                "reproducibility_level": "strict",
                                "seed_policy": "exposed",
                                "vram_budget_mib": 18432,
                                "source_badge": "本地",
                                "spec": _video_workflow_spec(),
                            }
                        ]
                    },
                )
            if path == "/v2/artifacts/media/resolve":
                self.assertEqual(req.headers["X-Project-Id"], PROJ_A)
                fixed = json.loads(req.content)["artifact_id"]
                if fixed in self.versions:
                    response = httpx.Response(self.resolve_status, json=self.versions[fixed])
                    if self.drop_resolve == fixed:
                        self.drop_resolve = None
                        raise httpx.ReadTimeout("resolve response lost", request=req)
                    return response
                if json.loads(req.content) == {"project_id": PROJ_A, "artifact_id": self.fixed_output}:
                    return httpx.Response(self.resolve_status, json=self.out_version)
                self.assertEqual(json.loads(req.content), {"project_id": PROJ_A, "artifact_id": self.media_id})
                return httpx.Response(self.resolve_status, json=self.version)
            if path == "/v2/artifacts/uploads" and req.method == "POST":
                return httpx.Response(201, json={"upload_id": "upl-001"})
            if path == "/v2/artifacts/uploads/upl-001/content" and req.method == "PUT":
                return httpx.Response(204)
            if path == "/v2/artifacts/uploads/upl-001/commit" and req.method == "POST":
                self.upload_commits.append(STUDIO_IN_ART)
                return httpx.Response(200, json={"artifact_id": STUDIO_IN_ART})
            if path == f"/v2/artifacts/media/{self.fixed_output}/content" and req.method == "GET":
                self.assertEqual(req.headers["X-Project-Id"], PROJ_A)
                self.assertFalse(req.url.query)
                return httpx.Response(200, content=self.video_bytes, headers={"content-type": "video/mp4"})
            if path == "/internal/apps/comfyui-api/call" and req.method == "POST":
                payload = json.loads(req.content.decode("utf-8"))
                name = payload.get("name")
                args = payload.get("arguments") or {}
                if name == "api.invoke":
                    self.invoke_calls.append(args)
                    return httpx.Response(
                        200,
                        json={
                            "task_id": REMOTE_TASK_ID,
                            "instance_id": INSTANCE_ID,
                            "project_id": args["project_id"],
                            "state": "queued",
                        },
                    )
                if name == "task.get":
                    result_list = (
                        [
                            {
                                "artifact_id": STUDIO_OUT_ART,
                                "store_id": INSTANCE_ID, "media_id": self.fixed_output,
                                "version_id": "0196ed00-0000-7000-8000-000000000334",
                                "node_id": "20",
                                "filename": "wan_out.mp4",
                                "mime_type": "video/mp4",
                                "size_bytes": len(self.video_bytes),
                                "sha256": self.video_sha256,
                            }
                        ]
                        if self.remote_state == "succeeded"
                        else None
                    )
                    return httpx.Response(
                        200,
                        json={
                            "task_id": REMOTE_TASK_ID,
                            "instance_id": INSTANCE_ID,
                            "project_id": args["project_id"],
                            "state": self.remote_state,
                            "result": result_list,
                        },
                    )
                if name == "task.cancel":
                    self.cancel_calls.append(args)
                    self.remote_state = "cancelled"
                    return httpx.Response(
                        200,
                        json={
                            "task_id": REMOTE_TASK_ID,
                            "instance_id": INSTANCE_ID,
                            "project_id": args["project_id"],
                            "state": "cancelled",
                            "cancel_requested": True,
                        },
                    )
            return httpx.Response(404, json={"error": f"unhandled:{path}"})

        self.client = httpx.Client(transport=httpx.MockTransport(transport_handler))
        self.addCleanup(self.client.close)
        self.executor = VideoExecutor(ArtifactStore(self.root), TaskStore(self.root), self.client)
        self.executor.comfyui.probe = lambda _p: {  # type: ignore[method-assign]
            "width": 1280,
            "height": 720,
            "frame_rate": 24.0,
            "duration_ms": 5000,
            "video_codec": "h264",
            "audio_codec": None,
            "audio_channels": None,
            "audio_sample_rate": None,
        }
        self.server_patch = mock.patch.object(server, "executor", self.executor)
        self.server_patch.start()
        self.addCleanup(self.server_patch.stop)
        self.enterContext(mock.patch.object(server.dashboard, "executor", self.executor))
        for attr, val in (
            ("tasks", self.executor.tasks),
            ("artifacts", self.executor.artifacts),
            ("ratings", ContentRatingStore(self.executor.tasks.db_path, domain="video")),
        ):
            p = mock.patch.object(server.app.state, attr, val)
            p.start()
            self.addCleanup(p.stop)

        buf = io.BytesIO()
        Image.new("RGB", (64, 36), "navy").save(buf, "PNG")
        self.media_id = "vfa1_" + STUDIO_IN_ART
        self.resolve_status = 200
        self.version = dict(store_id=INSTANCE_ID, artifact_id=REMOTE_TASK_ID, version_id=STUDIO_IN_ART,
                            organization_id=ORG_A, source={"project_id": PROJ_A}, mime="image/png",
                            size=len(buf.getvalue()), sha256=hashlib.sha256(buf.getvalue()).hexdigest())
        self.ref_image = self.executor.artifacts.create_from_chunks(
            project_id=PROJ_A,
            operation="video.import",
            filename="frame0.png",
            media_type="image/png",
            chunks=(buf.getvalue(),),
        )

    def test_only_committed_station_bindings_can_replace_fixed_ids(self):
        provider = self.executor.comfyui
        actor = dict(organization_id=ORG_A, user_id=USER_A, caller_verified="true")
        resolve = lambda value: provider._resolve_media(PROJ_A, actor, value, "image/")
        for bad in (self.ref_image.artifact_id, STUDIO_IN_ART, self.media_id + " ", "vfa1_invalid"):
            with self.assertRaises(ValueError):
                resolve(bad)
        store = self.executor.imports
        ref = {k: self.version[k] for k in ("store_id", "artifact_id", "version_id")}
        prepared = store.prepare(project_id=PROJ_A, idempotency_key="station", filename="test.png",
                                 size=self.version["size"], sha256=self.version["sha256"], purpose="frame",
                                 source_content_ref=ref, station_id=self.media_id)
        saved = store.commit_image(PROJ_A, prepared["import_id"], self.executor.artifacts.content_path(self.ref_image),
                                   {"type": "image"})
        local = saved["artifact"]["artifact_id"]
        with mock.patch.object(self.executor.artifacts, "get", side_effect=AssertionError("cache read")):
            self.assertEqual(resolve(local), self.media_id)
            with self.assertRaises(ValueError):
                provider._resolve_media(ORG_B, actor, local, "image/")
            for key, value in (("sha256", "0" * 64), ("size", 123), ("artifact_id", ORG_B),
                               ("source", {"project_id": ORG_B}), ("organization_id", ORG_B)):
                with mock.patch.dict(self.version, {key: value}), self.assertRaises(ValueError):
                    resolve(local)
        self.assertEqual(self.upload_commits, [])

    def test_budget_catalog_denial_and_invalid_measurement(self):
        actor = dict(organization_id=ORG_A, user_id=USER_A, caller_verified="true")
        provider = self.executor.comfyui
        args = dict(project_id=PROJ_A, model="comfyui:wan-i2v-local@1.0.0", prompt="lantern")

        def quote():
            return asyncio.run(server.mcp.call_tool("video.budget", dict(tool="video.create", arguments=args))).structured_content

        with (mock.patch.object(server, "authorize", return_value=actor),
              mock.patch.object(provider, "_resolve_actor", return_value=actor),
              mock.patch.object(provider, "_call_headless") as measure):
            for status, code in [(401, "authorization_required"), (403, "forbidden")]:
                with mock.patch.object(self.executor.client, "post", return_value=httpx.Response(status, text="private")):
                    self.assertEqual(quote(), {"error": {"code": code}})
                    self.assertEqual(provider.discover_models(ORG_A), [])
            measure.assert_not_called()
            normalized = (dict(project_id=PROJ_A, workflow_params={}), "", dict(endpoint_slug="demo", version="1.0.0"), actor)
            with mock.patch.object(provider, "normalize", return_value=normalized):
                measure.return_value = (400, {"code": "INVALID_PARAMETERS"})
                self.assertEqual(quote()["error"]["code"], "invalid_argument")
                measure.return_value = (503, {"code": "ARTIFACT_UNAVAILABLE"})
                self.assertEqual(quote()["status"], "unknown")

    def test_budget_media_never_resolves_or_downloads(self):
        from app.delivery import BUDGET_ACCESS
        provider = self.executor.comfyui
        actor = dict(organization_id=ORG_A, user_id=USER_A, caller_verified="true")
        binding = {k: self.version[k] for k in ("store_id", "artifact_id", "version_id")}
        basis = dict(operation="lookup", count=1, size_bytes=self.version["size"], mime="image/png")
        quote = dict(tool="artifact.lookup", status="free", reason=None, points=None, items=[],
                     estimated_at="2026-12-28T00:00:00Z", basis=basis)
        paths = []
        status, echo = 200, True

        def respond(req):
            paths.append(req.url.path)
            self.assertEqual(req.headers["X-Project-Id"], PROJ_A)
            self.assertEqual(req.headers["X-Organization-Id"], ORG_A)
            self.assertEqual(req.headers["X-User-Id"], USER_A)
            body = dict(project_id=PROJ_A, artifact_id=self.media_id)
            if req.url.path == "/v2/artifacts/media/budget-ref":
                self.assertEqual(json.loads(req.content), body)
                value = dict(content_ref=binding)
            else:
                self.assertEqual(req.url.path, "/v2/artifacts/media/budget")
                self.assertEqual(json.loads(req.content), dict(tool="artifact.lookup", arguments=body))
                value = quote
            return httpx.Response(status, json=value, headers={"X-Request-Id": req.headers["X-Request-Id"] if echo else "other"})

        def read(value):
            return provider._resolve_media(PROJ_A, actor, value, "image/")

        meta = dict(source_content_ref=dict(binding), station_id=self.media_id,
                    media_type="image/png", size=self.version["size"], sha256=self.version["sha256"])
        with (mock.patch.object(provider, "_artifact_http_client",
                                side_effect=lambda: httpx.Client(transport=httpx.MockTransport(respond))),
              mock.patch.object(self.executor.imports, "managed_binding", return_value=meta)):
            args = dict(project_id=PROJ_A, model="comfyui:wan-i2v-local@1.0.0", prompt="lantern",
                        references=dict(images=[dict(artifact_id=self.media_id, purpose="first_frame")]))
            charge = dict(tool="api.invoke", status="free", items=[], reason=None, points=None,
                          basis=dict(count=1, operation="api.invoke", endpoint_slug="wan-i2v-local",
                                     version="1.0.0", output_modality="video", local_only=True))
            with (mock.patch.object(server, "authorize", return_value=actor),
                  mock.patch.object(provider, "_resolve_actor", return_value=actor),
                  mock.patch.object(provider, "_call_headless", return_value=(200, charge)) as measure):
                reply = asyncio.run(server.mcp.call_tool("video.budget", dict(tool="video.create", arguments=args)))
                self.assertEqual(reply.structured_content.get("status"), "free", reply.structured_content)
                self.assertEqual(paths, ["/v2/artifacts/media/budget"])
                self.assertFalse(BUDGET_ACCESS.get())
                measure.assert_called_once()
                self.assertEqual(measure.call_args.kwargs["tool_name"], "measure")
                self.assertNotIn(self.media_id, str(reply.structured_content))
            paths.clear()
            token = BUDGET_ACCESS.set(True)
            self.addCleanup(BUDGET_ACCESS.reset, token)
            self.assertEqual(read(self.media_id), self.media_id)
            self.assertEqual(read("local"), self.media_id)
            self.assertEqual([p.rsplit("/", 1)[1] for p in paths], ["budget", "budget-ref", "budget"])
            with mock.patch.dict(binding, version_id=ORG_B), self.assertRaises(ValueError):
                read("local")
            for bad in (dict(mime="video/mp4"), dict(size_bytes=True), dict(count=True)):
                with mock.patch.dict(basis, bad), self.assertRaises(ValueError):
                    read(self.media_id)
            status = 403
            with self.assertRaises(PermissionError):
                read(self.media_id)
            from app.channel_errors import ChannelError
            for status, echo in ((404, True), (200, False)):
                with self.assertRaises(ChannelError):
                    read(self.media_id)

    def test_mcp_fixed_workflow_retries_without_upload(self):
        from app.artifact_output import uuid7
        spec = _video_workflow_spec()
        params = {}
        for index, (name, kind, mime) in enumerate((("mask", "mask", "image/png"),
                                                   ("clip", "video", "video/mp4"),
                                                   ("last_frame", "image", "image/png"))):
            spec["exposed_inputs"].append(dict(name=name, param_type="artifact_" + kind, required=False,
                                                node_id=str(30 + index), input_key=name))
            version = dict(self.version, version_id=uuid7(), artifact_id=uuid7(), mime=mime)
            params[name] = "vfa1_" + version["version_id"]
            self.versions[params[name]] = version
        self.versions[self.media_id] = self.version
        first = dict(artifact_id=self.media_id, purpose="first_frame")
        last = dict(artifact_id=params.pop("last_frame"), purpose="last_frame")
        args = dict(project_id=PROJ_A, model="comfyui:wan-i2v-local@1.0.0", route="local",
                    prompt="lantern", references=dict(images=[first]), workflow_params=params)

        def call(tool, **kw):
            return asyncio.run(server.mcp.call_tool("video." + tool, dict(args, **kw)))

        token = CALLER.set(dict(organization_id=ORG_A, user_id=USER_A))
        self.addCleanup(CALLER.reset, token)
        self.assertTrue(call("preflight", references=dict(images=[first, last]), workflow_params={}).is_error)
        with mock.patch(__name__ + "._video_workflow_spec", return_value=spec):
            for fixed in (self.media_id, *params.values()):
                self.drop_resolve = fixed
                self.assertTrue(call("create", idempotency_key="workflow-one").is_error)
                self.assertIsNone(self.drop_resolve)
                self.assertFalse(self.invoke_calls)
            pre = call("preflight")
            self.assertFalse(pre.is_error, pre.content)
            self.assertEqual({r["slot"]: r["artifact_id"] for r in pre.structured_content["reference_mapping"]},
                             dict(params, first_frame=self.media_id))
            ids = []
            for key in ("workflow-one", "workflow-one", "workflow-two"):
                result = call("create", idempotency_key=key)
                self.assertFalse(result.is_error, result.content)
                ids.append(result.structured_content["video_task_id"])
            self.assertEqual(ids[0], ids[1])
            self.assertNotEqual(ids[1], ids[2])
            self.assertEqual(len(self.invoke_calls), 2)
            for invocation in self.invoke_calls:
                for slot, fixed in dict(params, first_frame=self.media_id).items():
                    self.assertEqual(invocation["params"][slot], fixed)
                self.assertNotIn("last_frame", invocation["params"])
            self.assertTrue(call("preflight", references=dict(images=[last])).is_error)
            self.assertTrue(call("preflight", references=dict(images=[first, first])).is_error)
            for pair in ([last, first], [first, last]):
                result = call("create", references=dict(images=pair), idempotency_key="workflow-pair")
                self.assertFalse(result.is_error, result.content)
            self.assertEqual(len(self.invoke_calls), 3)
            self.assertEqual(self.invoke_calls[-1]["params"]["first_frame"], self.media_id)
            self.assertEqual(self.invoke_calls[-1]["params"]["last_frame"], last["artifact_id"])
            self.resolve_status = 403
            self.assertTrue(call("create", idempotency_key="workflow-one").is_error)
            self.assertEqual(len(self.invoke_calls), 3)
        self.assertEqual(set(self.station_requests), {("POST", "/v2/artifacts/media/resolve")})

    def test_single_frame_can_use_one_unambiguous_image_slot(self):
        actor = dict(organization_id=ORG_A, user_id=USER_A, caller_verified="true")
        spec = dict(exposed_inputs=[dict(name="input", param_type="artifact_image", required=True)])
        args = dict(project_id=PROJ_A, actor=actor, prompt="test", duration_seconds=5, aspect_ratio=None,
                    references=dict(images=[dict(artifact_id=self.media_id, purpose="first_frame")]),
                    workflow_params={}, spec=spec)
        bind = self.executor.comfyui._validate_and_map_inputs
        self.assertEqual(bind(**args)[0], {"input": self.media_id})
        spec["exposed_inputs"].append(dict(name="other", param_type="artifact_image", required=False))
        with self.assertRaises(ValueError):
            bind(**args)

    def test_fixed_mask_video_and_revocation(self):
        provider = self.executor.comfyui
        actor = dict(organization_id=ORG_A, user_id=USER_A, caller_verified="true")

        def bind(kind):
            return provider._validate_and_map_inputs(
                project_id=PROJ_A, actor=actor, prompt="test", duration_seconds=5, aspect_ratio=None,
                references={}, workflow_params={"media": self.media_id},
                spec={"exposed_inputs": [dict(name="media", param_type=kind, required=True)]})[0]

        self.assertEqual(bind("artifact_mask"), {"media": self.media_id})
        with self.assertRaises(ValueError):
            bind("artifact_video")
        self.version["mime"] = "video/mp4"
        self.assertEqual(bind("artifact_video"), {"media": self.media_id})
        self.resolve_status = 403
        with self.assertRaises(PermissionError):
            bind("artifact_video")
        self.assertEqual(self.upload_commits, [])

    def test_origin_allowlist_enforces_internal_cluster_boundary(self) -> None:
        self.assertTrue(
            is_allowed_comfyui_origin(
                "http://comfyui-manager.verdantflare-app.svc.cluster.local:8091"
            )
        )
        self.assertFalse(is_allowed_comfyui_origin("https://evil.example.com"))
        self.assertFalse(is_allowed_comfyui_origin("http://127.0.0.1:8091", allow_loopback=False))
        self.assertTrue(is_allowed_comfyui_origin("http://127.0.0.1:8091", allow_loopback=True))

    def test_dynamic_catalog_org_isolation_and_chinese_local_badge(self) -> None:
        snapshot_before = copy.deepcopy(self.executor.catalog.snapshot())

        tok_a = CALLER.set({"organization_id": ORG_A, "user_id": USER_A})
        try:
            view_a = self.executor.catalog_view()
            caps_a = self.executor.capabilities()
        finally:
            CALLER.reset(tok_a)

        local_ch = next(ch for ch in view_a["channels"] if ch["id"] == "local")
        self.assertEqual(local_ch["display_name"], "本地")
        entry = next(m for m in local_ch["models"] if m["model_id"] == "comfyui:wan-i2v-local@1.0.0")
        self.assertEqual(entry["source_badge"], "本地")
        self.assertEqual(entry["declaration_source"], "comfyui_published_api")
        self.assertTrue(view_a["execution"]["local"][entry["id"]]["can_submit"])
        self.assertTrue(view_a["execution"]["comfyui"][entry["id"]]["can_submit"])
        comfy_route = next(r for r in caps_a["routes"] if r["route"] == "comfyui")
        self.assertEqual(comfy_route["source_badge"], "本地")
        self.assertEqual(self.executor.catalog.snapshot(), snapshot_before)

        # Cross-org isolation + malformed caller org fail-closed
        for caller in (
            {"organization_id": ORG_B, "user_id": USER_A},
            {"organization_id": "not-a-uuid", "user_id": USER_A},
        ):
            tok = CALLER.set(caller)
            try:
                isolated = self.executor.catalog_view()
            finally:
                CALLER.reset(tok)
            local_models = [
                m
                for ch in isolated["channels"]
                if ch["id"] == "local"
                for m in ch["models"]
                if m["model_id"].startswith("comfyui:")
            ]
            self.assertEqual(local_models, [])

    def test_end_to_end_artifact_bridge_presentation_and_unpublish_drain(self) -> None:
        tok = CALLER.set({"organization_id": ORG_A, "user_id": USER_A})
        try:
            pre = server.video_preflight(
                project_id=PROJ_A,
                model="comfyui:wan-i2v-local@1.0.0",
                route="local",
                prompt="A lantern drifting across dusk water",
                references={"images": [{"artifact_id": self.media_id, "purpose": "first_frame"}]},
                workflow_params={"steps": 28, "motion_bucket": "dynamic"},
            ).structured_content
            self.assertEqual(pre["status"], "validated")
            self.assertEqual(pre["source_badge"], "本地")

            created = server.video_create(
                project_id=PROJ_A,
                idempotency_key="idem-video-comfy-01",
                model="comfyui:wan-i2v-local@1.0.0",
                route="local",
                prompt="A lantern drifting across dusk water",
                references={"images": [{"artifact_id": self.media_id, "purpose": "first_frame"}]},
                workflow_params={"steps": 28, "motion_bucket": "dynamic"},
            ).structured_content
            task_id = created["video_task_id"]
            self.assertEqual(len(self.upload_commits), 0)
            self.assertEqual(self.invoke_calls[0]["params"]["first_frame"], self.media_id)
            self.assertEqual(self.invoke_calls[0]["params"]["steps"], 28)

            # Idempotent replay returns same task without re-invoking
            replayed = server.video_create(
                project_id=PROJ_A,
                idempotency_key="idem-video-comfy-01",
                model="comfyui:wan-i2v-local@1.0.0",
                route="local",
                prompt="A lantern drifting across dusk water",
                references={"images": [{"artifact_id": self.media_id, "purpose": "first_frame"}]},
                workflow_params={"steps": 28, "motion_bucket": "dynamic"},
            ).structured_content
            self.assertEqual(replayed["video_task_id"], task_id)
            self.assertEqual(len(self.invoke_calls), 1)

            # Unpublish workflow while task is still running -> new submission rejected immediately,
            # while in-flight task drains and collects output cleanly!
            self.published = False
            with self.assertRaises(ChannelError) as ctx:
                self.executor.generate(
                    project_id=PROJ_A,
                    idempotency_key="idem-video-comfy-after-unpublish",
                    model="comfyui:wan-i2v-local@1.0.0",
                    route="comfyui",
                    prompt="New submission after archive",
                    duration_seconds=5,
                    aspect_ratio="16:9",
                    references={"images": [{"artifact_id": self.media_id, "purpose": "first_frame"}]},
                )
            self.assertEqual(ctx.exception.code, "channel_unavailable")

            current = self.executor.tasks.get(task_id)
            invalid = self.executor.comfyui._collect_output(
                current, [{"node_id": "21", "mime_type": "video/mp4"}], dict(current.provider_state))
            self.assertEqual(invalid.error["code"], "provider_protocol_error")
            self.executor.tasks.update(invalid, status=current.status, runtime_stage=current.runtime_stage, error=None)
            self.remote_state = "succeeded"
            status_res = server.video_status(video_task_id=task_id).structured_content
            self.assertEqual(status_res["status"], "succeeded")

            result_res = server.video_result(video_task_id=task_id).structured_content
            self.assertEqual(result_res["status"], "succeeded")
            self.assertEqual(result_res["media"]["sha256"], self.video_sha256)
            self.assertEqual(result_res["artifact_id"], self.fixed_output)
            self.assertNotIn("download_path", result_res)
            self.assertNotIn("studio_artifact_id", result_res["media"])
            record = self.executor.tasks.get(task_id)
            saved_art = self.executor.artifacts.get(record.artifact_id, PROJ_A)
            with mock.patch.dict(self.out_version["source"], run_id=USER_A), self.assertRaises(ValueError):
                self.executor.comfyui.public_result(record)
            self.resolve_status = 403
            with self.assertRaises(PermissionError):
                self.executor.comfyui.public_result(record)
            self.resolve_status = 200
            self.assertEqual(server.video_result(video_task_id=task_id).structured_content["artifact_id"], self.fixed_output)
            self.assertEqual(self.upload_commits, [])
            self.assertEqual(self.executor.artifacts.content_path(saved_art).read_bytes(), self.video_bytes)

            # Presentation keeps Chinese `本地` label and saved display_name even after unpublish
            rec = self.executor.tasks.get(task_id)
            pres = task_presentation(rec, self.executor.catalog_view())
            self.assertEqual(pres["channel_id"], "local")
            self.assertEqual(pres["channel_label"], "本地")
            self.assertEqual(pres["model_label"], "Wan 2.1 图生视频工作流")
            pub = public_task(rec, self.executor.tasks, catalog=self.executor.catalog_view())
            self.assertEqual(pub["presentation"]["channel_label"], "本地")
        finally:
            CALLER.reset(tok)

    def test_exposed_inputs_reject_unexposed_keys_and_forward_cancel(self) -> None:
        tok = CALLER.set({"organization_id": ORG_A, "user_id": USER_A})
        try:
            for bad_params in (
                {"unexposed_node_param": 123},
                {"raw_workflow": {"1": {"class_type": "KSampler"}}},
                {"steps": 999},
                {"motion_bucket": "illegal"},
            ):
                with self.subTest(bad_params=bad_params):
                    err_res = server.video_create(
                        project_id=PROJ_A,
                        idempotency_key="idem-bad",
                        model="comfyui:wan-i2v-local@1.0.0",
                        route="comfyui",
                        prompt="Valid prompt",
                        references={"images": [{"artifact_id": self.media_id, "purpose": "first_frame"}]},
                        workflow_params=bad_params,
                    ).model_dump(by_alias=True)
                    self.assertTrue(err_res["isError"])
            self.assertEqual(self.invoke_calls, [])

            created = server.video_create(
                project_id=PROJ_A,
                idempotency_key="idem-cancel-01",
                model="comfyui:wan-i2v-local@1.0.0",
                route="comfyui",
                prompt="Cancelable task",
                references={"images": [{"artifact_id": self.media_id, "purpose": "first_frame"}]},
            ).structured_content
            with self.assertRaises(TaskConflict):
                self.executor.generate(
                    project_id=PROJ_A,
                    idempotency_key="idem-cancel-01",
                    model="comfyui:wan-i2v-local@1.0.0",
                    route="comfyui",
                    prompt="Mutated prompt",
                    duration_seconds=5,
                    aspect_ratio="16:9",
                    references={"images": [{"artifact_id": self.media_id, "purpose": "first_frame"}]},
                )

            cancelled = server.video_cancel(video_task_id=created["video_task_id"]).structured_content
            self.assertEqual(cancelled["status"], "cancelled")
            self.assertEqual(len(self.cancel_calls), 1)
            self.assertEqual(self.cancel_calls[0]["task_id"], REMOTE_TASK_ID)
        finally:
            CALLER.reset(tok)

    def test_slug_regex_parity_4_to_64_chars_and_letter_start(self) -> None:
        from app.providers.comfyui import MODEL_ID_RE

        self.assertIsNotNone(MODEL_ID_RE.fullmatch("comfyui:abcd@1.0.0"))
        self.assertIsNotNone(MODEL_ID_RE.fullmatch("comfyui:" + ("a" + "b" * 62 + "9") + "@2.3.4"))
        self.assertIsNone(MODEL_ID_RE.fullmatch("comfyui:abc@1.0.0"))
        self.assertIsNone(MODEL_ID_RE.fullmatch("comfyui:9abcd@1.0.0"))
        self.assertIsNone(MODEL_ID_RE.fullmatch("comfyui:" + ("a" * 65) + "@1.0.0"))

    def test_actor_fail_closed_and_caller_authorization_on_cancel_status_result(self) -> None:
        # 1. Missing user_id in CALLER or saved_authority never falls back to default_user_id
        tok_missing_uid = CALLER.set({"organization_id": ORG_A, "user_id": ""})
        try:
            with self.assertRaises(PermissionError):
                self.executor.comfyui._resolve_actor(PROJ_A)
        finally:
            CALLER.reset(tok_missing_uid)
        with self.assertRaises(PermissionError):
            self.executor.comfyui._resolve_actor(PROJ_A, saved_authority={"organization_id": ORG_A, "user_id": ""})

        # 2. Create task under verified ORG_A caller
        tok_a = CALLER.set({"organization_id": ORG_A, "user_id": USER_A})
        try:
            created = server.video_create(
                project_id=PROJ_A,
                idempotency_key="idem-auth-video-01",
                model="comfyui:wan-i2v-local@1.0.0",
                route="comfyui",
                prompt="Auth check task",
                references={"images": [{"artifact_id": self.media_id, "purpose": "first_frame"}]},
            ).structured_content
            task_id = created["video_task_id"]
        finally:
            CALLER.reset(tok_a)

        # Unauthenticated caller (CALLER=None) is rejected
        for fn in (server.video_cancel, server.video_status, server.video_result):
            res = fn(video_task_id=task_id).model_dump(by_alias=True)
            self.assertTrue(res["isError"])

        # Cross-org caller ORG_B is rejected
        tok_b = CALLER.set({"organization_id": ORG_B, "user_id": USER_A})
        try:
            for fn in (server.video_cancel, server.video_status, server.video_result):
                res = fn(video_task_id=task_id).model_dump(by_alias=True)
                self.assertTrue(res["isError"])
        finally:
            CALLER.reset(tok_b)
        self.assertEqual(self.cancel_calls, [])

        # Project write revocation allows status (require_write=False) but denies cancel (require_write=True)
        def fake_project_open(client, project_id, authority=None, *, require_write=True):
            if require_write:
                raise PermissionError("project access denied")
            return {"organization_id": ORG_A, "user_id": USER_A}

        with (
            mock.patch.dict(os.environ, {"VIDEO_PROJECT_SERVICE_URL": "http://project.svc:8080"}, clear=False),
            mock.patch("app.providers.comfyui.authorize", side_effect=fake_project_open),
        ):
            tok_ro = CALLER.set({"organization_id": ORG_A, "user_id": USER_A})
            try:
                ok_status = server.video_status(video_task_id=task_id).model_dump(by_alias=True)
                self.assertFalse(ok_status.get("isError", False))
                denied_cancel = server.video_cancel(video_task_id=task_id).model_dump(by_alias=True)
                self.assertTrue(denied_cancel["isError"])
            finally:
                CALLER.reset(tok_ro)
        self.assertEqual(self.cancel_calls, [])

        # Missing project authorization config MUST fail closed even for a same-org caller (R2-H01)
        other_same_org_user = "0196ed00-0000-7000-8000-000000000099"
        rec_existing = self.executor.tasks.get(task_id)
        with mock.patch.dict(
            os.environ,
            {"VIDEO_PROJECT_SERVICE_URL": "", "VIDEO_PROJECT_SERVICE_TOKEN": ""},
            clear=False,
        ):
            tok_same_org = CALLER.set({"organization_id": ORG_A, "user_id": other_same_org_user})
            try:
                with self.assertRaises(PermissionError):
                    self.executor.comfyui.authorize_record(rec_existing, require_write=True)
                with self.assertRaises(PermissionError):
                    self.executor.comfyui.authorize_record(rec_existing, require_write=False)
                for fn in (server.video_cancel, server.video_status, server.video_result):
                    res_unconf = fn(video_task_id=task_id).model_dump(by_alias=True)
                    self.assertTrue(res_unconf["isError"])
            finally:
                CALLER.reset(tok_same_org)
        self.assertEqual(self.cancel_calls, [])

    def test_workflow_controls_in_defaults_and_automatic_media_slots(self):
        from app.execution_fields import LIMITS
        provider = self.executor.comfyui
        args = dict(project_id=PROJ_A, prompt="private", duration_seconds=5, aspect_ratio=None,
                    references={}, workflow_params=None, actor={"organization_id": ORG_A, "user_id": USER_A})
        with mock.patch.object(provider, "_resolve_media", return_value=self.media_id) as resolve:
            for key in LIMITS:
                slot = dict(name=key, param_type="integer", default_value=1)
                with self.assertRaisesRegex(ValueError, "unsupported_parameter"):
                    provider._validate_and_map_inputs(**args, spec={"exposed_inputs": [slot]})
            args["references"] = {"images": [{"artifact_id": self.media_id, "purpose": "first_frame"}]}
            slot = dict(name="points", param_type="artifact_image")
            with self.assertRaisesRegex(ValueError, "unsupported_parameter"):
                provider._validate_and_map_inputs(**args, spec={"exposed_inputs": [slot]})
            resolve.assert_not_called()

    def test_retired_workflow_controls_never_replay_an_unknown_invocation(self):
        provider = self.executor.comfyui
        tasks = self.executor.tasks
        params = {"workflow_params": {"budget_limit": None}, "route": "comfyui"}
        actor = {"organization_id": ORG_A, "user_id": USER_A, "caller_verified": "true"}
        def record(key, stage, dispatched=False, remote_id=""):
            row = tasks.create(project_id=PROJ_A, idempotency_key=key, input_digest="original",
                               request=params, runtime_task_id=remote_id, status="queued", authority=actor)
            state = dict(invoke_dispatched=dispatched, endpoint_slug="demo", version="1.0.0",
                         _comfyui_entry={"spec": _video_workflow_spec()})
            return tasks.update(row, service="comfyui", runtime_stage=stage, provider_state=state)

        with (mock.patch("app.providers.comfyui.authorize", return_value=actor),
              mock.patch.object(provider, "_invoke_params", side_effect=AssertionError("bound media")),
              mock.patch.object(provider, "_call_headless", return_value=(503, {})) as remote):
            denied = record("denied", "prepared")
            with mock.patch("app.providers.comfyui.authorize", side_effect=PermissionError):
                for method in (provider.status, provider.cancel):
                    with self.assertRaises(PermissionError):
                        method(denied)
            self.assertEqual(tasks.get(denied.video_task_id).model_dump(exclude={"timing"}),
                             denied.model_dump(exclude={"timing"}))
            pending = record("pending", "prepared")
            failed = provider.status(pending)
            self.assertEqual(failed.status, "failed")
            self.assertEqual(failed.error["code"], "unsupported_parameter")
            self.assertEqual(failed.error["field"], "budget_limit")
            self.assertIs(failed.error["accepted"], False)
            for stage, dispatched in (("prepared", True), ("submitting", True), ("submission_unknown", False)):
                row = record(stage, stage, dispatched)
                self.assertEqual(provider.status(row).model_dump(exclude={"timing"}), row.model_dump(exclude={"timing"}))
                cancelled = provider.cancel(row)
                self.assertEqual(cancelled.runtime_stage, "canceling")
                self.assertFalse(cancelled.provider_state["worker_settled"])
                self.assertEqual(provider.status(cancelled).model_dump(exclude={"timing"}),
                                 cancelled.model_dump(exclude={"timing"}))
                self.assertEqual(cancelled.request, params)
                self.assertEqual(cancelled.input_digest, "original")
            unsent = record("cancel-prepared", "prepared")
            self.assertEqual(provider.cancel(unsent).status, "cancelled")
            stale = record("concurrent-receipt", "prepared")
            tasks.update(stale, runtime_task_id=REMOTE_TASK_ID, runtime_stage="remote_pending")
            self.assertEqual(provider._submit(stale).runtime_task_id, REMOTE_TASK_ID)
            self.assertEqual(tasks.get(stale.video_task_id).runtime_stage, "remote_pending")
            remote.assert_not_called()
            existing = record("remote", "remote_pending", True, REMOTE_TASK_ID)
            provider.status(existing)
            remote.assert_called_once()
            self.assertEqual(remote.call_args.kwargs["tool_name"], "task.get")
            self.assertEqual(remote.call_args.kwargs["arguments"], {"project_id": PROJ_A, "task_id": REMOTE_TASK_ID})
            remote.reset_mock()
            provider.cancel(existing)
            remote.assert_called_once()
            self.assertEqual(remote.call_args.kwargs["tool_name"], "task.cancel")
            self.assertEqual(remote.call_args.kwargs["arguments"], {
                "project_id": PROJ_A, "task_id": REMOTE_TASK_ID,
                "idempotency_key": f"cancel-{existing.video_task_id}",
            })

    def test_prepared_crash_recovery_and_unconfirmed_cancel_settlement(self) -> None:
        from starlette.testclient import TestClient

        tok = CALLER.set({"organization_id": ORG_A, "user_id": USER_A})
        try:
            created = server.video_create(
                project_id=PROJ_A,
                idempotency_key="idem-recover-unconfirmed-01",
                model="comfyui:wan-i2v-local@1.0.0",
                route="comfyui",
                prompt="Recover and unconfirmed cancel",
                references={"images": [{"artifact_id": self.media_id, "purpose": "first_frame"}]},
            ).structured_content
            task_id = created["video_task_id"]
            self.assertEqual(len(self.upload_commits), 0)
            self.assertEqual(len(self.invoke_calls), 1)

            # 1. Simulate crash in 'prepared' before runtime_task_id was saved -> status() replays _submit without re-uploading!
            rec = self.executor.tasks.get(task_id)
            pstate = dict(rec.provider_state or {})
            pstate["uploaded_refs"] = {self.media_id: STUDIO_OUT_ART}
            pstate["invoke_dispatched"] = False
            rec = self.executor.tasks.update(rec, runtime_task_id="", status="queued", runtime_stage="prepared", provider_state=pstate)
            with mock.patch("app.providers.comfyui.authorize", side_effect=PermissionError):
                with self.assertRaises(PermissionError):
                    self.executor.comfyui._submit(rec)
            self.resolve_status = 403
            with self.assertRaises(PermissionError):
                self.executor.comfyui._submit(rec)
            self.assertEqual(len(self.invoke_calls), 1)
            self.resolve_status = 200
            st_recovered = server.video_status(video_task_id=task_id).structured_content
            self.assertIn(st_recovered["status"], {"queued", "running"})
            self.assertEqual(len(self.upload_commits), 0)
            self.assertEqual(len(self.invoke_calls), 2)
            self.assertEqual(self.invoke_calls[-1]["params"]["first_frame"], self.media_id)

            # 2. Simulate timeout during api.invoke (invoke_dispatched=True, runtime_task_id="")
            #    followed by 409 OPERATION_IN_PROGRESS on replay (R2-H02) + remote reconciling on cancel
            rec = self.executor.tasks.get(task_id)
            pstate = dict(rec.provider_state or {})
            pstate["invoke_dispatched"] = True
            pstate["_cancel_requested"] = True
            pstate["worker_settled"] = False
            self.executor.tasks.update(
                rec,
                runtime_task_id="",
                status="running",
                runtime_stage="canceling",
                provider_state=pstate,
            )

            orig_call = self.executor.comfyui._call_headless
            allow_terminal_cancel = False
            return_409_in_progress = True

            def staged_headless(*, tool_name, arguments, actor, timeout=30.0):
                if tool_name == "api.invoke" and return_409_in_progress:
                    return 409, {
                        "code": "OPERATION_IN_PROGRESS",
                        "message": "idempotent invoke still executing",
                    }
                if tool_name == "task.cancel" and not allow_terminal_cancel:
                    self.cancel_calls.append(arguments)
                    return 200, {
                        "task_id": REMOTE_TASK_ID,
                        "instance_id": INSTANCE_ID,
                        "project_id": arguments["project_id"],
                        "state": "reconciling",
                        "cancel_requested": True,
                    }
                if tool_name == "task.get" and not allow_terminal_cancel:
                    return 200, {
                        "task_id": REMOTE_TASK_ID,
                        "instance_id": INSTANCE_ID,
                        "project_id": arguments["project_id"],
                        "state": "reconciling",
                        "result": None,
                    }
                return orig_call(tool_name=tool_name, arguments=arguments, actor=actor, timeout=timeout)

            with mock.patch.object(self.executor.comfyui, "_call_headless", side_effect=staged_headless):
                # Replay hitting 409 OPERATION_IN_PROGRESS MUST NOT settle as failed; keeps canceling + blocks /delete!
                in_prog_status = server.video_status(video_task_id=task_id).structured_content
                self.assertEqual(in_prog_status["status"], "running")
                self.assertEqual(in_prog_status["stage"], "canceling")
                in_prog_rec = self.executor.tasks.get(task_id)
                self.assertFalse(in_prog_rec.provider_state.get("worker_settled"))
                self.assertTrue(in_prog_rec.provider_state.get("_cancel_requested"))

                dash_app_pre = server.dashboard.routes()
                from starlette.applications import Starlette
                pre_app = Starlette(routes=dash_app_pre)
                pre_app.state.tasks = self.executor.tasks
                pre_app.state.artifacts = self.executor.artifacts
                pre_app.state.ratings = ContentRatingStore(self.executor.tasks.db_path, domain="video")
                with TestClient(pre_app) as pre_client:
                    del_409 = pre_client.post(f"/api/tasks/{task_id}/delete")
                    self.assertEqual(del_409.status_code, 409)
                    self.assertEqual(del_409.json()["error"], "task_cancel_pending")

                return_409_in_progress = False
                cancel_pending = server.video_cancel(video_task_id=task_id).structured_content
                self.assertEqual(cancel_pending["status"], "running")
                self.assertEqual(cancel_pending["stage"], "canceling")
                self.assertTrue(cancel_pending["cancel_pending"])
                mid_rec = self.executor.tasks.get(task_id)
                self.assertEqual(mid_rec.runtime_task_id, REMOTE_TASK_ID)
                self.assertFalse(mid_rec.provider_state.get("worker_settled"))

                # Dashboard /delete refuses with 409 while remote cancel is unconfirmed!
                dash_app = server.dashboard.routes()
                from starlette.applications import Starlette
                test_app = Starlette(routes=dash_app)
                test_app.state.tasks = self.executor.tasks
                test_app.state.artifacts = self.executor.artifacts
                test_app.state.ratings = ContentRatingStore(self.executor.tasks.db_path, domain="video")
                with TestClient(test_app) as client:
                    del_resp = client.post(f"/api/tasks/{task_id}/delete")
                    self.assertEqual(del_resp.status_code, 409)
                    self.assertEqual(del_resp.json()["error"], "task_cancel_pending")

                # Once ComfyUI confirms cancelled, status settles to cancelled + worker_settled=True, and delete succeeds!
                allow_terminal_cancel = True
                self.remote_state = "cancelled"
                settled = server.video_status(video_task_id=task_id).structured_content
                self.assertEqual(settled["status"], "cancelled")
                self.assertTrue(self.executor.tasks.get(task_id).provider_state.get("worker_settled"))
                with TestClient(test_app) as client:
                    del_ok = client.post(f"/api/tasks/{task_id}/delete")
                    self.assertEqual(del_ok.status_code, 200)
        finally:
            CALLER.reset(tok)


if __name__ == "__main__":
    unittest.main()
