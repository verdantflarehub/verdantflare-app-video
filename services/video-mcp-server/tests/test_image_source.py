"""Offline tests for fixed Image versions, native imports and H3 cold preflight."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from PIL import Image

from app import server, image_source
from app.delivery import CALLER
from app.artifacts import ArtifactStore
from app.executor import VideoExecutor
from app.tasks import TaskStore

REF = {"store_id": "019ac000-1111-7000-8000-000000000004", "artifact_id": "019ac000-1111-7000-8000-000000000005",
       "version_id": "019ac000-1111-7000-8000-000000000006"}
ACTOR = dict(user_id="019ac000-1111-7000-8000-000000000003",
             organization_id="019ac000-1111-7000-8000-000000000002")
PROJECT = "019ac000-1111-7000-8000-000000000001"


class SourceErrorTest(unittest.TestCase):
    def test_station_errors_are_not_project_denials(self):
        from app.channel_errors import tool_errors

        @tool_errors
        def invoke(status):
            if status is None:
                raise PermissionError("project access denied")
            image_source._check(httpx.Response(status, text="private detail"))

        for status, expected in [(401, "artifact_access_denied"), (403, "artifact_access_denied"),
                                 (404, "image_source_unavailable"), (503, "image_source_unavailable"),
                                 (None, "project_access_denied")]:
            with self.subTest(status=status):
                result = invoke(status)
                self.assertTrue(result.is_error)
                self.assertEqual(result.structured_content["error"]["code"], expected)
                self.assertEqual(json.loads(result.content[0].text), result.structured_content)
                self.assertNotIn("private detail", result.content[0].text)


class ImageImportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.asset_store = ArtifactStore(self.root)
        self.calls = []
        self.changes = {}
        self.redirect = False
        self.deny = False
        self.deny_after_read = False
        self.client = httpx.Client(transport=httpx.MockTransport(self.project))
        self.addCleanup(self.client.close)
        self.executor = VideoExecutor(self.asset_store, TaskStore(self.root), self.client)
        token = CALLER.set(ACTOR)
        self.addCleanup(CALLER.reset, token)
        for m in (patch.dict(os.environ, VIDEO_PROJECT_SERVICE_URL="https://project.test",
                             VIDEO_PROJECT_SERVICE_TOKEN="test", VIDEO_ARTIFACT_SERVICE_URL="https://store.test",
                             VIDEO_ARTIFACT_SERVICE_TOKEN="test"),
                  patch.object(server, "executor", self.executor),
                  patch.object(image_source, "_client",
                               side_effect=lambda: httpx.Client(transport=httpx.MockTransport(self.station)))):
            m.start()
            self.addCleanup(m.stop)
        buffer = io.BytesIO()
        Image.new("RGB", (1344, 768), (33, 66, 80)).save(buffer, "PNG")
        self.raw = buffer.getvalue()
        self.args = dict(project_id=PROJECT, filename="moss-image.png", size=len(self.raw),
                         sha256=hashlib.sha256(self.raw).hexdigest(), purpose="reference",
                         source_content_ref=REF, image_task_id="imgtask-1234567890abcdef",
                         idempotency_key="selected-frame")
        self.version = dict(REF, organization_id=ACTOR["organization_id"], size=len(self.raw),
                            sha256=self.args["sha256"], mime="image/png",
                            source=dict(kind="task_output", service_id="image", project_id=PROJECT,
                                        run_id=self.args["image_task_id"]))

    def project(self, request):
        self.assertEqual(request.url.host, "project.test")
        self.assertEqual(request.headers["x-user-id"], ACTOR["user_id"])
        self.calls.append("write" if json.loads(request.content).get("require_write") else "read")
        return httpx.Response(403 if self.deny else 200, json={})

    def station(self, request):
        if request.url.path == "/v2/artifacts/media/resolve":
            self.assertEqual(request.method, "POST")
            self.assertEqual(request.headers["x-project-id"], PROJECT)
            self.assertEqual(json.loads(request.content), {"project_id": PROJECT, "artifact_id": "vfa1_" + REF["version_id"]})
            self.calls.append("resolve")
            return httpx.Response(200, json={**self.version, **self.changes})
        self.assertEqual(request.method, "GET")
        self.assertEqual(request.url.host, "store.test")
        self.assertEqual(request.headers["x-organization-id"], ACTOR["organization_id"])
        if "/media/" in request.url.path:
            self.assertEqual(request.url.path, "/v2/artifacts/media/vfa1_" + REF["version_id"] + "/content")
            self.assertEqual(request.headers["x-project-id"], PROJECT)
            self.assertFalse(request.url.params)
            self.calls.append("scoped_read")
        else:
            self.assertEqual(dict(request.url.params), {k: REF[k] for k in ("store_id", "artifact_id")})
        if request.url.path.endswith("/content"):
            self.calls.append("content")
            self.deny = self.deny_after_read
            if self.redirect:
                return httpx.Response(302, headers={"Location": "https://elsewhere.test"})
            return httpx.Response(200, content=self.raw)
        self.calls.append("stat")
        return httpx.Response(200, json={**self.version, **self.changes})

    def prepare(self, **overrides):
        return server.video_import_prepare(**{**self.args, **overrides}).structured_content

    def test_direct_operator_fixed_image_binding(self):
        from starlette.applications import Starlette
        from starlette.testclient import TestClient

        app = Starlette()
        app.add_middleware(server.BearerAuthMiddleware)
        token = "b"*48
        headers = {"X-User-Id": ACTOR["user_id"], "X-Organization-Id": ACTOR["organization_id"],
                   "Authorization": "Bearer " + token}
        item = dict(kind="images", purpose="first_frame", artifact_id="vfa1_" + REF["version_id"])
        body = dict(project_id=PROJECT, tool="videoh3.generate", inputs=[item])
        with patch.dict(os.environ, VIDEO_H3_BIND_TOKEN=token), TestClient(app) as client:
            def bind():
                return client.post("/internal/h3/bind", json=body, headers=headers)
            with patch.dict(os.environ, VIDEO_H3_ARCHIVE_TOKEN=token):
                self.assertEqual(bind().status_code, 403)
            with patch.dict(item, artifact_id="art_private"):
                self.assertEqual(bind().status_code, 400)
            self.assertFalse(self.calls)
            first = bind()
            self.assertEqual(first.status_code, 200, first.text)
            self.assertEqual(first.headers["cache-control"], "no-store")
            native = first.json()["bindings"][0]["native_id"]
            self.assertRegex(native, "^art_[0-9a-f]{32}$")
            self.assertEqual(first.json()["bindings"], [dict(item, native_id=native)])
            body["inputs"].append(dict(item, purpose="identity"))
            retry = bind()
            self.assertEqual(retry.json()["bindings"][0]["native_id"], native)
            self.assertEqual(retry.json()["bindings"][1]["purpose"], "identity")
            self.assertEqual(self.calls.count("content"), 1)
            self.deny = True
            self.assertEqual(bind().status_code, 403)

    def test_shot_mcp_fixed_bindings_and_revocation(self):
        import asyncio
        from test_crew_shot import SETTINGS, DRAFT
        from app.shot_preflight import delivery_digest

        def call(op, **args):
            return asyncio.run(server.mcp.call_tool("video." + op, args))

        fixed = "vfa1_" + REF["version_id"]
        bindings = dict.fromkeys(("actor", "desk", "start"), fixed)
        preview = dict(shot_yaml=SETTINGS, crew_yaml=DRAFT, bindings=bindings)
        for invalid in ("art_" + "a" * 32, "file:///private", "https://private", "data:image/png;base64,QQ==", "vfa1_bad"):
            with self.subTest(invalid=invalid):
                bad = dict(preview, bindings=dict(bindings, actor=invalid))
                self.assertTrue(call("shot_preview", **bad).is_error)
                self.assertTrue(call("shot_preview", shot_yaml=SETTINGS, crew_yaml=DRAFT.replace("asset: actor", "asset: " + invalid)).is_error)
        plan = call("shot_preview", **preview).structured_content
        self.assertEqual(plan["unbound_assets"], [])
        self.assertEqual(self.calls, [])
        submit = dict(preview, project_id=PROJECT, preview_digest=plan["digest"], idempotency_key="shot-1")
        quote = call("budget", tool="video.shot_generate", arguments=submit)
        self.assertFalse(quote.is_error, quote.structured_content)
        self.assertNotIn("resolve", self.calls)
        self.assertNotIn("content", self.calls)
        with patch.object(server, "_forward_h3_generation", return_value=server._result({
                "task_id": "vec-shot", "reference_mapping": [{"artifact_id": "art_private"}],
                "download_path": "private"})) as send:
            stale = dict(submit, bindings=dict(bindings, actor=fixed[:-1] + "7"))
            self.assertTrue(call("shot_generate", **stale).is_error)
            send.assert_not_called()
            self.assertNotIn("resolve", self.calls)
            for attempt in range(2):
                reply = call("shot_generate", **submit)
                self.assertFalse(reply.is_error, reply.structured_content)
                self.assertEqual(reply.structured_content["preview_digest"], plan["digest"])
                self.assertNotIn("private", reply.content[0].text)
                sent = send.call_args.kwargs
                images = sent["references"]["images"]
                self.assertEqual([r["purpose"] for r in images], ["identity", "environment", "guide"])
                self.assertTrue(all(r["artifact_id"].startswith("art_") for r in images))
                self.assertEqual(sent["shot_delivery_sha256"], delivery_digest(sent))
                self.assertEqual(sent["image_guides"], plan["request"]["image_guides"])
                if not attempt:
                    first = sent
                else:
                    self.assertEqual(sent, first)
                self.assertEqual(self.calls.count("content"), 1)
            self.deny = True
            self.assertTrue(call("shot_generate", **submit).is_error)
            self.assertEqual(send.call_count, 2)
            self.assertEqual(self.calls.count("content"), 1)

    def test_history_only_returns_committed_images_in_actual_order(self):
        import asyncio
        fixed = "vfa1_" + REF["version_id"]
        imported = image_source.import_station(
            self.executor, server.authorize, **dict(self.args, artifact_id=fixed, image_task_id=None,
                                                   source_content_ref=None, filename=None, size=None, sha256=None))
        native = imported["artifact"]["artifact_id"]
        task = "vec-20261201000000-0012"
        row = dict(role="images", tag="<Picture 1>", artifact_id=native, purpose="private")
        raw = dict(status="succeeded", task_id=task, video_task_id=task, project_id=PROJECT,
                   reference_mapping=[row])
        def status(**changes):
            with (patch.object(server.operator_forward, "operator_url", return_value="https://operator.test"),
                  patch.object(server.operator_forward, "status", return_value=dict(raw, **changes))):
                result = asyncio.run(server.mcp.call_tool("video.status", {"task_id": task}))
            self.assertFalse(result.is_error)
            for secret in (native, "private", REF["store_id"]):
                self.assertNotIn(secret, result.content[0].text)
                self.assertNotIn(secret, str(result.structured_content))
            return result.structured_content
        self.assertEqual(status()["reference_mapping"],
                         [dict(role="images", artifact_id=fixed, sha256=self.args["sha256"])])
        for change in (dict(project_id=ACTOR["user_id"]), dict(task_id="other"), dict(error={"code":"denied"}),
                       dict(reference_mapping=[dict(row, tag="<Picture 2>")]),
                       dict(reference_mapping=[dict(row, sha256="0"*64)]),
                       dict(reference_mapping=[row, dict(row, tag="<Picture 2>", artifact_id="unknown")])):
            self.assertNotIn("reference_mapping", status(**change))

    def test_approved_single_frame_resolves_image_provenance(self):
        frame = dict(artifact_id="vfa1_" + REF["version_id"], content_ref=REF,
                     sha256=self.args["sha256"], image_task_id=self.args["image_task_id"])

        def bind():
            return image_source.import_station(
                self.executor, server.authorize, **dict(self.args, approved_frame=frame, artifact_id=frame["artifact_id"],
                                                       source_content_ref=None, filename=None, size=None, sha256=None))

        self.changes["source"] = dict(self.version["source"], run_id="wrong")
        with self.assertRaisesRegex(ValueError, "image_source_mismatch"):
            bind()
        self.assertNotIn("content", self.calls)
        self.changes.clear()
        first = bind()
        self.assertEqual(first["artifact_id"], frame["artifact_id"])
        self.assertEqual(bind()["artifact"], first["artifact"])
        self.assertEqual(self.calls.count("content"), 1)

    def test_h3_reference_receipt_must_match_bound_role_tag_and_identity(self):
        from app.reference_inputs import project_reply
        public = dict(artifact_id="vfa1_" + REF["version_id"], purpose="voice", role="audios", tag="<Audio 2>")
        expected = [("art_local", public)]
        row = dict(public, artifact_id="art_local")
        for key, value in (("artifact_id", "art_other"), ("purpose", "music"),
                           ("role", "video_soundtrack"), ("tag", "<Audio 1>")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "reference_mapping_mismatch"):
                project_reply(dict(reference_mapping=[{**row, key: value}]), expected, False)
        with self.assertRaisesRegex(ValueError, "reference_mapping_mismatch"):
            project_reply({}, expected, True)
        payload = dict(reference_mapping=[dict(row, path="private")], input_digest="private")
        self.assertEqual(project_reply(payload, expected, False), dict(reference_mapping=[public]))

    def mixed_sources(self):
        import subprocess
        video, sound = self.root / "test.mp4", self.root / "test.wav"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=blue:s=320x240:r=24",
                        "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "3", "-c:v", "libx264",
                        "-c:a", "aac", str(video), "-t", "3", "-vn", "-c:a", "pcm_s16le", str(sound)], check=True)
        assets = {}
        refs = {}
        for index, (kind, mime, raw) in enumerate([("images", "image/png", self.raw),
                                                   ("videos", "video/mp4", video.read_bytes()),
                                                   ("audios", "audio/wav", sound.read_bytes())]):
            version = REF["version_id"][:-1] + str(6 + index)
            fixed = "vfa1_" + version
            assets[fixed] = (dict(self.version, version_id=version, mime=mime, size=len(raw),
                                  sha256=hashlib.sha256(raw).hexdigest()), raw)
            refs[kind] = [dict(artifact_id=fixed, purpose="reference")]
        refs["images"].append(dict(refs["images"][0], purpose="identity"))
        reads = []

        def station(request):
            self.assertEqual(request.headers["x-project-id"], PROJECT)
            if request.method == "POST":
                key = json.loads(request.content)["artifact_id"]
                return httpx.Response(200, json=assets[key][0])
            key = request.url.path.split("/")[-2]
            reads.append(key)
            return httpx.Response(200, content=assets[key][1])

        self.station = station
        return assets, refs, reads

    def test_jimeng_mixed_fixed_references(self):
        import asyncio
        assets, refs, reads = self.mixed_sources()
        adapter = self.executor.jimeng
        submitted = []

        def gateway(request):
            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "ok", "authorized": True})
            self.assertEqual(request.url.path, "/v1/calls")
            submitted.append(json.loads(request.content))
            return httpx.Response(200, json=dict(call_id="jm_0123456789abcdef", state="accepted", accepted=1))

        args = dict(project_id=PROJECT, prompt="move", route="jimeng", model="seedance_2_6",
                    duration_seconds=6, aspect_ratio="16:9", references=refs)

        def call(tool, **kw):
            result = asyncio.run(server.mcp.call_tool("video." + tool, dict(args, **kw)))
            self.assertNotIn("art_", result.content[0].text)
            self.assertNotIn("base64", result.content[0].text)
            self.assertEqual(json.loads(result.content[0].text), result.structured_content)
            return result

        with (httpx.Client(transport=httpx.MockTransport(gateway)) as client,
              patch.object(adapter, "client", client),
              patch.object(adapter, "_resolve_endpoint", return_value=("https://jimeng.test", "test")),
              patch.object(self.executor, "require_channel")):
            self.assertTrue(call("preflight", references=dict(images=refs["images"]*16)).is_error)
            self.assertTrue(call("preflight", references=dict(images=refs["images"], audios=[
                dict(artifact_id="art_local", purpose="voice")])).is_error)
            self.assertEqual(reads, [])
            pair = call("preflight", references=dict(images=refs["images"]))
            self.assertFalse(pair.is_error, pair.content)
            self.assertEqual(pair.structured_content["resolved_output"]["mode"], "reference_to_video")
            many = call("preflight", references=dict(images=refs["images"]*5))
            self.assertFalse(many.is_error, many.content)
            quote = call("preflight")
            self.assertFalse(quote.is_error, quote.content)
            self.assertEqual(quote.structured_content["reference_mapping"], refs)
            first = call("create", idempotency_key="jimeng-mixed")
            self.assertFalse(first.is_error, first.content)
            self.assertEqual(first.structured_content["reference_mapping"], refs)
            tid = first.structured_content["task_id"]
            with (patch.object(server, "_active_tasks", return_value=self.executor.tasks),
                  patch.object(self.executor, "status", side_effect=self.executor.tasks.get)):
                history = asyncio.run(server.mcp.call_tool("video.status", dict(task_id=tid)))
            self.assertFalse(history.is_error, history.content)
            self.assertEqual(history.structured_content["project_id"], PROJECT)
            self.assertEqual(history.structured_content["reference_mapping"],
                             [dict(role="images", artifact_id=r["artifact_id"],
                                   sha256=hashlib.sha256(assets[r["artifact_id"]][1]).hexdigest())
                              for r in refs["images"]])
            self.assertNotIn("art_", history.content[0].text)
            again = call("generate", idempotency_key="jimeng-mixed")
            self.assertEqual(first.structured_content["task_id"], again.structured_content["task_id"])
            self.assertEqual(len(submitted), 1)
            for kind, items in refs.items():
                sent = submitted[0]["references"][kind]
                self.assertEqual([x["purpose"] for x in sent], [x["purpose"] for x in items])
                for row, item in zip(sent, items):
                    self.assertEqual(base64.b64decode(row["data_base64"]), assets[item["artifact_id"]][1])
            self.assertEqual(reads, list(assets))
            self.deny = True
            self.assertTrue(call("create", idempotency_key="jimeng-mixed").is_error)
            self.assertEqual(len(submitted), 1)

    def test_jimeng_rechecks_cached_bytes_before_submit(self):
        first = dict(artifact_id="vfa1_" + REF["version_id"], purpose="reference")
        args = dict(project_id=PROJECT, route="jimeng", references=dict(images=[first]))
        from app.reference_inputs import bind
        bound, _ = bind(self.executor, server.authorize, args, cloud=True)
        refs = bound["references"]
        record = self.asset_store.get(refs["images"][0]["artifact_id"], PROJECT)
        path = self.asset_store.content_path(record)
        path.write_bytes(bytes(record.size))
        with self.assertRaisesRegex(ValueError, "source_integrity_failed"):
            self.executor.jimeng._resolve_reference_artifacts(PROJECT, refs, include_bytes=True)

    def test_apimart_named_fixed_references(self):
        import asyncio
        import uuid
        from app.providers import apimart_inputs
        from app.providers.apimart import PIX, MUSE

        adapter = self.executor.apimart
        fixed = "vfa1_" + REF["version_id"]
        images = [dict(artifact_id=fixed, ref_name=name) for name in ("boat", "ship")]
        args = dict(project_id=PROJECT, route="apimart", model=PIX, mode="reference", prompt="move",
                    references=dict(images=images), duration_seconds=5, aspect_ratio="16:9",
                    channel_account_id="account")
        sent = []

        def gateway(request):
            data = json.loads(request.content)
            refs = data["parameters"]["references"]["images"]
            if data["model"] == MUSE:
                self.assertEqual(len(refs), 1)
                self.assertEqual(refs[0]["artifact_id"], fixed)
                self.assertNotIn("ref_name", refs[0])
                return httpx.Response(200, json=dict(model=MUSE, reserved=False, estimate_usd="1"))
            self.assertEqual([r["ref_name"] for r in refs], ["boat", "ship"])
            self.assertTrue(all(r["artifact_id"] == fixed and r["version"] == "verified" for r in refs))
            if request.url.path.endswith("/preflight"):
                return httpx.Response(200, json=dict(model=PIX, reserved=False, estimate_usd="1", private=refs))
            sent.append(data)
            return httpx.Response(200, json=dict(model=PIX, call_id=str(uuid.uuid4()), task_id=data["task_id"],
                accepted=1, status="queued", collection="pending", estimate_usd="1", rate_version="test",
                settlement_usd=None))

        def call(name, **kw):
            result = asyncio.run(server.mcp.call_tool("video." + name, dict(args, **kw)))
            self.assertNotIn("https://", result.content[0].text)
            self.assertNotIn("art_private", result.content[0].text)
            return result

        with (patch.object(self.executor, "require_channel"),
              patch.dict(os.environ, APIMART_VIDEO_REFERENCE_EXPORT="versioned-s3"),
              patch.object(apimart_inputs.S3Archive, "from_environment") as factory,
              httpx.Client(transport=httpx.MockTransport(gateway)) as client,
              patch.object(adapter, "client", client), patch.object(adapter, "token", "a"*32),
              patch.object(adapter, "url", "https://apimart.test")):
            s3 = factory.return_value.client
            s3.head_object.return_value = dict(VersionId="verified", ContentLength=len(self.raw),
                ChecksumSHA256=base64.b64encode(hashlib.sha256(self.raw).digest()).decode())
            s3.generate_presigned_url.return_value = "https://media.test/temporary"
            self.assertTrue(call("preflight", references=dict(images=images + [dict(artifact_id="art_private")])).is_error)
            pdf = call("preflight", model=MUSE, references=dict(documents=[dict(artifact_id=fixed)]))
            self.assertTrue(pdf.is_error)
            self.assertEqual(pdf.structured_content["error"]["code"], "document_resolution_unavailable")
            self.assertNotIn("resolve", self.calls)
            quote = call("preflight")
            self.assertFalse(quote.is_error, quote.content)
            self.assertEqual(quote.structured_content, {"model": PIX, "reserved": False})
            task = call("create", idempotency_key="named")
            self.assertFalse(task.is_error, task.content)
            retry = call("generate", idempotency_key="named")
            self.assertFalse(retry.is_error, retry.content)
            self.assertEqual(task.structured_content["task_id"], retry.structured_content["task_id"])
            self.assertEqual(s3.head_object.call_count, 2)
            self.assertIn("/" + fixed + "/", s3.head_object.call_args.kwargs["Key"])
            single = call("preflight", model=MUSE, mode="image_to_video",
                          references=dict(images=[dict(artifact_id=fixed)]))
            self.assertFalse(single.is_error, single.content)
            self.assertEqual(single.structured_content, {"model": MUSE, "reserved": False})
            s3.head_object.return_value["VersionId"] = "null"
            refused = call("preflight")
            self.assertTrue(refused.is_error)
            self.assertEqual(refused.structured_content["error"]["code"], "reference_version_unavailable")
            s3.put_object.assert_not_called()
            self.assertEqual(self.calls.count("content"), 1)
            self.deny = True
            self.assertTrue(call("create", idempotency_key="named").is_error)
            self.assertEqual(len(sent), 1)

    def test_cloud_adapter_preflights(self):
        import asyncio
        _, refs, reads = self.mixed_sources()
        executor = self.executor

        post = executor.client.post

        def gateway(url, *, json, **kwargs):
            if not str(url).startswith("https://fal.test/"):
                return post(url, json=json, **kwargs)
            import json as codec
            model = json["model_id"]
            digest = hashlib.sha256(codec.dumps([model, json["payload"]], sort_keys=True,
                separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
            return httpx.Response(200, json=dict(schema_version=1, channel_id="fal", can_submit=True,
                model_id=model, input_digest=digest, pricing=dict(model_id=model, input_digest=digest, amount=2)))

        with (patch.object(executor, "require_channel"),
              patch.object(executor.higgsfield, "authorize"),
              patch.object(executor.higgsfield, "quote", return_value=dict(credits=2)),
              patch.object(executor.google_flow, "authorize"),
              patch.object(executor.google_flow, "check", return_value=2),
              patch.object(executor.google, "preflight", return_value=dict(quoted_credits=2)),
              patch.object(executor.fal, "gateway_url", "https://fal.test"),
              patch.object(executor.fal, "gateway_token", "test"),
              patch.object(executor.client, "post", side_effect=gateway)):
            for route, model in (("higgsfield", "happy_wan"), ("google-flow", "veo-fast"),
                                 ("google", None), ("fal", "minimax-h3-ref2va")):
                with self.subTest(route=route):
                    images = refs["images"][:1]
                    args = dict(project_id=PROJECT, route=route, prompt="move", model=model,
                                duration_seconds=8, aspect_ratio="16:9", references=dict(images=images))
                    result = asyncio.run(server.mcp.call_tool("video.preflight", args))
                    self.assertFalse(result.is_error, result.content)
                    data = result.structured_content
                    self.assertRegex(data["input_digest"], "^sha256:[a-f0-9]{64}$")
                    self.assertEqual(data["reference_mapping"]["images"], images)
                    self.assertNotIn("quoted_credits", data)
                    self.assertNotIn("pricing", data)
                    self.assertNotIn("art_", result.content[0].text)
        self.assertEqual(len(reads), 1)

    def test_cloud_admission_keeps_quota_without_prices(self):
        from app.cloud_inputs import channel_admission
        payload = dict(can_submit=False, reason_code="daily_limit", pricing={"amount": "2"}, quoted_credits=9,
                       input_digest="foreign", parameters=dict(duration=5, amount="2"),
                       video_quota=dict(status="known", concurrent=None, daily=dict(limit=5, remaining=0, price=3)))
        self.assertEqual(channel_admission(payload), dict(can_submit=False, reason_code="daily_limit",
            parameters=dict(duration=5), video_quota=dict(status="known", concurrent=None,
                                                           daily=dict(limit=5, remaining=0))))

    def test_cloud_reference_projection(self):
        from app.cloud_inputs import project_reply
        item = dict(artifact_id="vfa1_" + REF["version_id"], purpose="subject", role="images",
                    sha256="a"*64, size=99)
        expected = [("art_private", item)]
        row = dict(item, artifact_id="art_private")
        for key in ("artifact_id", "role", "purpose", "sha256", "size"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "reference_mapping_mismatch"):
                project_reply(dict(reference_mapping=[{**row, key: "wrong"}]), expected, "jimeng", True)
        for route in ("higgsfield", "google", "google-flow", "fal"):
            data = dict(reference_mapping=dict(images=[dict(artifact_id="art_private", purpose="subject")]),
                        resolved_output=dict(mode="reference_to_video", path="private"),
                        can_submit=False, blocked_reason="not_ready", download_url="private",
                        input_digest="art_private", pricing=dict(amount=5), quoted_credits=2, price=3, currency="USD")
            public = project_reply(data, expected, route, True)
            self.assertFalse(public["can_submit"])
            self.assertFalse({"pricing", "quoted_credits", "price", "currency"} & public.keys())
            self.assertEqual(project_reply(data, expected, route, False)["quoted_credits"], 2)
            self.assertNotIn("private", str(public))
            data["reference_mapping"]["images"][0]["purpose"] = "wrong"
            with self.assertRaisesRegex(ValueError, "reference_mapping_mismatch"):
                project_reply(data, expected, route, True)

    def test_h3_mixed_fixed_references(self):
        import asyncio
        assets, refs, reads = self.mixed_sources()
        seen = []

        def forward(alias, payload, **kwargs):
            seen.append(payload["references"])
            return dict(status="queued", task_id="task", private=payload)

        args = dict(project_id=PROJECT, model="minimax-h3-ref2va", prompt="move", route="h3-singularity",
                    aspect_ratio="16:9", duration_seconds=6, references=refs,
                    mode="reference_to_video", quality_profile="du-0")

        def invoke(name):
            reply = asyncio.run(server.mcp.call_tool("video." + name, args))
            self.assertNotIn("art_", reply.content[0].text)
            self.assertEqual(reply.structured_content, json.loads(reply.content[0].text))
            return reply

        with (patch.object(server.operator_forward, "operator_url", return_value="https://operator.test"),
              patch.object(server.operator_forward, "h3_preflight_admission", return_value=dict(
                  operator_app_id="video-engine-cluster", submission_lookup=True, wake_on_task=True)),
              patch.object(server.operator_forward, "forward", side_effect=forward)):
            refs["audios"].append(dict(artifact_id="art_private", purpose="bad"))
            self.assertTrue(invoke("preflight").is_error)
            self.assertEqual(self.calls, [])
            refs["audios"].pop()
            reply = invoke("preflight")
            self.assertFalse(reply.is_error, reply.structured_content)
            preflight = reply.structured_content
            self.assertRegex(preflight["input_digest"], "^sha256:[a-f0-9]{64}$")
            self.assertEqual(preflight["operator_app_id"], "video-engine-cluster")
            self.assertIs(preflight["submission_lookup"], True)
            self.assertIs(preflight["wake_on_task"], True)
            mapping = reply.structured_content["reference_mapping"]
            self.assertEqual([m["tag"] for m in mapping],
                             ["<Picture 1>", "<Picture 2>", "<Audio 1>", "<Video 1>", "<Audio 2>"])
            self.assertEqual(mapping[2]["artifact_id"], refs["videos"][0]["artifact_id"])
            self.assertEqual(mapping[2]["role"], "video_soundtrack")
            args["idempotency_key"] = "same-request"
            for name in ("create", "generate"):
                self.assertEqual(invoke(name).structured_content, dict(status="queued", task_id="task"))
            self.assertEqual(seen[0], seen[1])
            self.assertEqual(seen[0]["images"][0]["artifact_id"], seen[0]["images"][1]["artifact_id"])
            self.assertEqual(reads, list(assets))
            refs["audios"] = refs["videos"]
            self.assertTrue(invoke("create").is_error)
            refs.pop("audios")
            self.deny = True
            self.assertTrue(invoke("create").is_error)
            self.assertEqual(len(seen), 2)

    def test_h3_fixed_start_keeps_actual_mapping(self):
        import asyncio
        first = dict(artifact_id="vfa1_" + REF["version_id"], purpose="first_frame")
        args = dict(project_id=PROJECT, model="minimax-h3-ref2va", prompt="move", route="h3-singularity",
                    aspect_ratio="16:9", duration_seconds=6, references=dict(images=[first]),
                    mode="reference_to_video", image_guidance="first_frame", quality_profile="du-0")
        mapping = [dict(first, role="images", tag="<Picture 1>")]
        seen = []

        def forward(alias, payload, **kw):
            ref = payload["references"]["images"][0]
            self.assertTrue(ref["artifact_id"].startswith("art_"))
            seen.append(ref)
            return dict(status="queued", project_id=PROJECT, request_id=kw["idempotency_key"],
                        route=args["route"], task_id="task", image_guidance="first_frame",
                        reference_mapping=[dict(ref, role="images", tag="<Picture 1>" if len(seen)==1 else "bad")])

        with (patch.object(server.operator_forward, "operator_url", return_value="https://operator.test"),
              patch.object(server.operator_forward, "h3_preflight_admission", return_value=dict(
                  operator_app_id="video-engine-cluster", submission_lookup=True, wake_on_task=True)),
              patch.object(server.operator_forward, "forward", side_effect=forward)):
            quote = asyncio.run(server.mcp.call_tool("video.preflight", args))
            self.assertFalse(quote.is_error, quote.structured_content)
            preflight = quote.structured_content
            self.assertRegex(preflight["input_digest"], "^sha256:[a-f0-9]{64}$")
            self.assertEqual(preflight["operator_app_id"], "video-engine-cluster")
            self.assertIs(preflight["submission_lookup"], True)
            self.assertIs(preflight["wake_on_task"], True)
            self.assertEqual(quote.structured_content["reference_mapping"], mapping)
            self.assertEqual(quote.structured_content["reference_media"]["images"][0]["width"], 1344)
            args["idempotency_key"] = "h3-fixed"
            result = asyncio.run(server.mcp.call_tool("video.create", args))
            self.assertFalse(result.is_error, result.structured_content)
            self.assertEqual(result.structured_content["reference_mapping"], mapping)
            self.assertEqual(result.structured_content["request_id"], "h3-fixed")
            args["idempotency_key"] = "h3-invalid"
            self.assertTrue(asyncio.run(server.mcp.call_tool("video.create", args)).is_error)
            args["references"]["images"].append(dict(first, purpose="last_frame"))
            self.assertTrue(asyncio.run(server.mcp.call_tool("video.create", args)).is_error)
            self.assertEqual(len(seen), 2)

    def test_member_fixed_upload_preview_and_start_reuse_one_read(self):
        from app.dashboard import Dashboard
        from app.member_dashboard import MemberDashboard
        from starlette.applications import Starlette
        from starlette.testclient import TestClient
        buffer = io.BytesIO()
        Image.new("RGB", (1280, 720)).save(buffer,"PNG")
        self.raw = buffer.getvalue()
        self.version.update(size=len(self.raw),sha256=hashlib.sha256(self.raw).hexdigest())
        member = MemberDashboard(Dashboard(self.executor))
        member.adapter.organization = ACTOR["organization_id"]
        member.adapter.members = frozenset()
        member.adapter.client.close()
        member.adapter.client = self.client
        fixed = "vfa1_" + REF["version_id"]
        asset = dict(project_id=PROJECT, artifact_id=fixed, kind="image")
        self.changes["source"] = dict(kind="user_import", project_id=PROJECT)
        with TestClient(Starlette(routes=member.routes())) as client:
            path = "/api/higgsfield/assets"
            self.changes["size"] = (10 << 20) + 1
            self.assertEqual(client.post(path+"/bind", json=asset).status_code,400)
            self.assertNotIn("content",self.calls)
            del self.changes["size"]
            # A normal task may pick the same purpose string. It must not publish a member asset.
            image_source.import_station(self.executor, server.authorize, project_id=PROJECT, artifact_id=fixed,
                image_task_id=None, source_content_ref=None, filename=None, size=None, sha256=None,
                purpose="member_reference", idempotency_key="video-reference-test")
            self.assertEqual(client.get(path,params={"project_id":PROJECT}).json()["items"],[])
            for _ in range(2):
                bound = client.post(path+"/bind",json=asset)
                self.assertEqual(bound.json(),dict(artifact_id=fixed,sha256=self.version["sha256"]))
            listed = client.get(path,params={"project_id":PROJECT}).json()["items"]
            self.assertEqual([a["artifact_id"] for a in listed],[fixed])
            self.assertNotIn("content_ref",json.dumps(listed))
            preview = path+"/"+fixed+"/thumbnail"
            self.assertEqual(client.get(path+"/"+fixed+"/content",params={"project_id":PROJECT}).status_code,404)
            thumb = client.get(preview,params={"project_id":PROJECT})
            self.assertEqual(thumb.headers["content-type"], "image/jpeg")
            self.assertEqual(Image.open(io.BytesIO(thumb.content)).size, (320, 180))
            body = dict(project_id=PROJECT, route="higgsfield", model="minimax_h3", mode="image_to_video",
                        duration_seconds=5, prompt="move", idempotency_key="member-ref",
                        references={"images":[dict(artifact_id=fixed,purpose="first_frame")]})
            with (patch.object(member.adapter,"enabled",True),patch.object(member.adapter,"configured",return_value=True),
                  patch.object(self.executor,"require_channel"),
                  patch.object(member.adapter,"quote",return_value=dict(credits=1,can_submit=True,blocked_reason=None,observed_at="now",expires_at="later")) as quote):
                result = client.post("/api/higgsfield/preflight",json=body)
                self.assertEqual(result.status_code,200,result.text)
                self.assertEqual(quote.call_args.args[0]["mode"],"image_to_video")
                self.assertNotIn("end_source",quote.call_args.args[0])
                tasks = "/api/higgsfield/tasks"
                created = client.post(tasks,json=body)
                self.assertEqual(created.status_code,200,created.text)
                task = created.json()["video_task_id"]
                self.assertEqual(client.post(tasks,json=body).json()["video_task_id"],task)
                self.assertEqual(len(member.dashboard.records()),1)
                self.deny=True
                self.assertEqual(client.get(preview,params={"project_id":PROJECT}).status_code,403)
                self.assertEqual(client.post("/api/higgsfield/tasks",json=body).status_code,403)
            self.assertEqual(self.calls.count("content"),1)

    def test_dashboard_binds_fixed_start_without_inventing_an_end(self):
        from app.dashboard import bind_dashboard_references, Submission
        from app.frame_inputs import MODE
        first = dict(artifact_id="vfa1_" + REF["version_id"], purpose="first_frame")
        args = Submission(project_id=PROJECT, model="seedance_2_6", prompt="move", route="jimeng",
                          aspect_ratio="16:9", duration_seconds=8, mode=MODE, idempotency_key="web",
                          references=dict(images=[first])).model_dump()
        for route, model, mode in (("jimeng", "seedance_2_6", MODE), ("jimeng", "seedance_2_6_flash", MODE),
                                   ("h3-singularity", "minimax-h3-ref2va", None)):
            bound = bind_dashboard_references(self.executor, dict(args, route=route, model=model, mode=mode))
            if mode is None:
                self.assertEqual(bound["image_guidance"], "first_frame")
            self.assertEqual(bound["mode"], mode or "reference_to_video")
            images = bound["references"]["images"]
            self.assertEqual([i["purpose"] for i in images], ["first_frame"])
            self.assertTrue(images[0]["artifact_id"].startswith("art_"))
        self.assertEqual(self.calls.count("content"), 1)
        before = list(self.calls)
        with self.assertRaisesRegex(ValueError, "dual_frame_not_supported"):
            bind_dashboard_references(self.executor, dict(args, route="h3-singularity",
                references=dict(images=[first, dict(first, purpose="last_frame")], videos=[], audios=[])))
        self.assertEqual(self.calls, before)
        self.deny = True
        with self.assertRaises(PermissionError):
            bind_dashboard_references(self.executor, args)
        self.assertEqual(self.calls.count("content"), 1)

    def test_single_fixed_start_frame_preserves_seedance_mode(self):
        import asyncio
        from types import SimpleNamespace
        from app.frame_inputs import MODE
        first = dict(artifact_id="vfa1_" + REF["version_id"], purpose="first_frame")
        args = dict(project_id=PROJECT, model="seedance_2_6", prompt="move", route="jimeng",
                    aspect_ratio="16:9", duration_seconds=8, references=dict(images=[first]))
        adapter = self.executor.jimeng
        published = []

        def normalize(kw):
            request = adapter.normalize(**{k: kw[k] for k in
                ("model", "prompt", "duration_seconds", "aspect_ratio", "mode", "references")})
            self.assertEqual(request["parameters"]["mode"], args["mode"])
            images = request["references"]["images"]
            self.assertEqual([i["purpose"] for i in images], ["first_frame"])
            self.assertTrue(images[0]["artifact_id"].startswith("art_"))
            published.append(images)
            return request

        def submit(executor, **kw):
            request = normalize(kw)
            return SimpleNamespace(service="fixture", video_task_id="video-test", request=request,
                                   created_at="now", status="queued", error=None, delivery=None), {}

        def preflight(**kw):
            normalize(kw)
            return dict(can_submit=True)

        with (patch.object(self.executor, "require_channel"), patch.object(adapter, "preflight", side_effect=preflight),
              patch.object(server.titles, "create", side_effect=submit)):
            for mode in (MODE, "image_to_video"):
                args["mode"] = mode
                for name, extra in (("video.preflight", {}), ("video.create", dict(idempotency_key=mode))):
                    reply = asyncio.run(server.mcp.call_tool(name, dict(args, **extra)))
                    self.assertFalse(reply.is_error, reply.structured_content)
                    self.assertEqual(reply.structured_content["reference_mapping"]["images"], [first])
        self.assertEqual(len(published), 4)
        self.assertTrue(all(images == published[0] for images in published))
        self.assertEqual(self.calls.count("content"), 1)

    def test_fixed_frames_to_archived_result_with_lost_replies(self):
        import asyncio
        import subprocess
        from app import film_archive
        from app.artifact_output import uuid7
        from app.frame_inputs import MODE

        output = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
            "color=blue:s=1280x720:d=4:r=24", "-c:v", "libx264", "-threads", "1",
            "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "pipe:1"])
        digest = hashlib.sha256(output).hexdigest()
        inputs, frames = {}, []
        for color, role in (("red", "first_frame"), ("blue", "last_frame")):
            buf = io.BytesIO()
            Image.new("RGB", (1280, 720), color).save(buf, "PNG")
            raw = buf.getvalue()
            version = dict(self.version, artifact_id=uuid7(), version_id=uuid7(), size=len(raw),
                           sha256=hashlib.sha256(raw).hexdigest())
            fixed = "vfa1_" + version["version_id"]
            inputs[fixed] = (version, raw)
            frames.append(dict(artifact_id=fixed, purpose=role))

        submissions, downloads, lookups = [], [], []
        reads, writes, puts, commits = [], [], [], []
        receipt = dict(call_id="jm_0123456789abcdef", accepted=1)

        def gateway(req):
            path = req.url.path
            if path == "/health":
                return httpx.Response(200, json=dict(status="ok", authorized=True))
            if path == "/v1/calls" and req.method == "POST":
                submissions.append(json.loads(req.content))
                raise httpx.ReadTimeout("accepted but reply lost", request=req)
            if path == "/v1/calls/by-idempotency/fixed-pair":
                lookups.append(path)
                return httpx.Response(200, json=dict(receipt, state="accepted"))
            if path == "/v1/calls/" + receipt["call_id"]:
                return httpx.Response(200, json=dict(receipt, state="succeeded", resource_id="res-1"))
            self.assertEqual(path, "/v1/calls/" + receipt["call_id"] + "/result")
            downloads.append(path)
            return httpx.Response(200, content=output, headers={"Content-Type": "video/mp4"})

        upload = dict(upload_id=uuid7(), version_id=uuid7(), artifact_id=uuid7())
        final = dict(store_id=uuid7(), version_id=upload["version_id"], artifact_id=upload["artifact_id"],
                     organization_id=ACTOR["organization_id"], created_by=ACTOR["user_id"],
                     sha256=digest, size=len(output), mime="video/mp4")

        def station(req):
            path = req.url.path
            self.assertEqual(req.headers["X-User-Id"], ACTOR["user_id"])
            if path.endswith("/resolve"):
                fixed = json.loads(req.content)["artifact_id"]
                if fixed in inputs:
                    return httpx.Response(200, json=inputs[fixed][0])
                self.assertEqual(fixed, "vfa1_" + final["version_id"])
                return httpx.Response(200, json=final)
            if req.method == "GET":
                fixed = path.split("/")[-2]
                reads.append(fixed)
                if fixed in inputs:
                    return httpx.Response(200, content=inputs[fixed][1], headers={"Content-Type": "image/png"})
                self.assertEqual(fixed, "vfa1_" + final["version_id"])
                return httpx.Response(200, content=output, headers={"Content-Type": "video/mp4"})
            if path.endswith("/generation-originals"):
                meta = json.loads(req.content)["upload"]
                writes.append(meta["write_id"])
                final["source"] = meta["source"]
                return httpx.Response(200, json=dict(upload, state="committed" if commits else "prepared"))
            if req.method == "PUT":
                self.assertEqual(req.read(), output)
                puts.append(path)
                return httpx.Response(204)
            self.assertTrue(path.endswith("/commit"))
            if not puts:
                return httpx.Response(409, json=dict(code="CONTENT_NOT_READY"))
            commits.append(path)
            if len(commits) == 1:
                raise httpx.ReadTimeout("committed but reply lost", request=req)
            return httpx.Response(200, json=final)

        send = httpx.Client.send
        blocked = []

        def guarded_send(client, request, **kwargs):
            req = request
            if (req.url.path.startswith(("/artifacts/", "/video/artifacts/", "/runtime-artifacts/"))
                    or "/video-chunk/" in req.url.path or "/chunk/" in req.url.path):
                blocked.append(req.url.path)
                raise AssertionError("business media transfer forbidden")
            return send(client, req, **kwargs)

        async def verify_tools():
            tools = await server.mcp.list_tools()
            self.assertFalse(any(t.name.startswith("video.import") for t in tools))

        asyncio.run(verify_tools())

        def call(name, **args):
            reply = asyncio.run(server.mcp.call_tool("video." + name, args))
            text = reply.content[0].text
            self.assertEqual(json.loads(text), reply.structured_content)
            for private in ("art_", "download_path", "base64", "https://", "content_ref", "upload_id"):
                self.assertNotIn(private, text)
            return reply

        args = dict(project_id=PROJECT, route="jimeng", model="seedance_2_6", prompt="move", mode=MODE,
                    resolution="720p", aspect_ratio="16:9", duration_seconds=4)
        adapter = self.executor.jimeng
        self.station = station
        with (httpx.Client(transport=httpx.MockTransport(gateway)) as client,
              patch.object(adapter, "client", client), patch.object(self.executor, "require_channel"),
              patch.object(adapter, "_resolve_endpoint", return_value=("https://jimeng.test", "test")),
              patch.object(server, "_active_tasks", return_value=self.executor.tasks),
              patch.object(server, "_active_artifacts", return_value=self.asset_store),
              patch.object(server, "_is_task_nsfw", return_value=False),
              patch.object(httpx.Client, "send", guarded_send),
              patch.object(self.asset_store, "download_path", side_effect=AssertionError("native download forbidden")),
              patch.object(film_archive, "_client", side_effect=image_source._client)):
            quotes = []
            for order in (frames, frames[::-1]):
                preflight = call("preflight", **args, references=dict(images=order))
                self.assertFalse(preflight.is_error, preflight.content)
                quotes.append(preflight.structured_content)
                self.assertEqual(quotes[-1]["reference_mapping"]["images"], frames)
            self.assertEqual(quotes[0]["input_digest"], quotes[1]["input_digest"])
            self.assertFalse(submissions)
            tasks = []
            for order in (frames[::-1], frames):
                created = call("create", **args, references=dict(images=order), idempotency_key="fixed-pair")
                self.assertFalse(created.is_error, created.content)
                tasks.append(created.structured_content["task_id"])
            task = tasks[0]
            self.assertEqual(task, tasks[1])
            self.assertEqual(self.executor.tasks.get(task).input_digest, quotes[0]["input_digest"])
            self.assertEqual(len(lookups), 1)
            sent = submissions[0]
            self.assertEqual(sent["domain_task_id"], task)
            self.assertEqual(sent["parameters"]["mode"], MODE)
            self.assertEqual([(item["purpose"], base64.b64decode(item["data_base64"]))
                              for item in sent["references"]["images"]],
                             [(f["purpose"], inputs[f["artifact_id"]][1]) for f in frames])
            self.assertTrue(call("result", task_id=task).is_error)
            self.assertEqual(len(commits), 1)
            record = self.executor.tasks.get(task)
            path = self.asset_store.content_path(self.asset_store.get(record.artifact_id, PROJECT))
            path.rename(path.with_suffix(".offline"))
            for _ in range(2):
                result = call("result", task_id=task)
                self.assertFalse(result.is_error, result.content)
                self.assertEqual(result.structured_content["artifact_id"], "vfa1_" + final["version_id"])
                self.assertEqual(result.structured_content["media"]["sha256"], digest)
            self.assertEqual(blocked, [])
            self.assertEqual(final["source"]["run_id"], task)
            self.assertEqual(reads, [*inputs, "vfa1_" + final["version_id"]])
            self.assertEqual((len(submissions), len(downloads), len(puts)), (1, 1, 1))
            self.assertEqual((len(writes), len(set(writes)), len(set(commits))), (2, 1, 1))

    def test_fixed_pair_preflight_and_create_reverse_order(self):
        import asyncio
        from types import SimpleNamespace
        from app.frame_inputs import MODE
        ids = ["vfa1_" + REF["version_id"][:-1] + suffix for suffix in ("6", "7")]
        frames = [dict(artifact_id=key, purpose=purpose)
                  for key, purpose in zip(ids, ("first_frame", "last_frame"))]
        data = {}
        for key, color in zip(ids, ("red", "blue")):
            buf = io.BytesIO()
            Image.new("RGB", (640, 360), color).save(buf, "PNG")
            data[key] = buf.getvalue()
        reads = []

        def station(request):
            self.assertEqual(request.headers["x-project-id"], PROJECT)
            if request.method == "POST":
                key = json.loads(request.content)["artifact_id"]
                return httpx.Response(200, json=dict(self.version, version_id=key[5:], size=len(data[key]),
                    sha256=hashlib.sha256(data[key]).hexdigest()))
            key = request.url.path.split("/")[-2]
            reads.append(key)
            return httpx.Response(200, content=data[key])

        adapter = self.executor.higgsfield
        args = dict(project_id=PROJECT, model="kling_4_5_preview", prompt="move", route="higgsfield",
                    aspect_ratio="16:9", duration_seconds=5, mode=MODE, references=dict(images=frames[::-1]))
        def call(name, **overrides):
            return asyncio.run(server.mcp.call_tool(name, dict(args, **overrides)))

        def submit(executor, **kw):
            request, digest = adapter.normalize(**{k: kw[k] for k in
                ("project_id", "model", "prompt", "duration_seconds", "aspect_ratio", "mode", "references")})
            self.assertEqual(digest, preflight["input_digest"])
            sent = adapter.generation_payload(request)
            self.assertEqual([base64.b64decode(sent[k]["content_base64"]) for k in ("source", "end_source")],
                             list(data.values()))
            return SimpleNamespace(service="fixture", video_task_id="video-test", request=request,
                                   created_at="now", status="queued", error=None, delivery=None), {}

        with (patch.object(image_source, "_client", side_effect=lambda: httpx.Client(transport=httpx.MockTransport(station))),
              patch.object(adapter, "authorize", return_value=ACTOR), patch.object(self.executor, "require_channel"),
              patch.object(adapter, "quote", return_value=dict(credits=1, can_submit=True)),
              patch.object(server.titles, "create", side_effect=submit) as create):
            for change in (dict(route="google"), dict(model="seedance_2_5"), dict(references=dict(images=frames[:1])),
                           dict(references=dict(images=[frames[1]]*2)), dict(mode="image_to_video"),
                           dict(references=dict(images=[frames[0], dict(frames[1], artifact_id="art_local")]))):
                self.assertTrue(call("video.create", idempotency_key="same", **change).is_error)
            self.assertFalse(reads)
            create.assert_not_called()
            reply = call("video.preflight")
            preflight = reply.structured_content
            self.assertFalse(reply.is_error, preflight)
            self.assertEqual(preflight["reference_mapping"]["images"], frames)
            for name in ("video.create", "video.generate"):
                result = call(name, idempotency_key="same", references=dict(images=frames))
                self.assertFalse(result.is_error, result.structured_content)
                self.assertEqual(result.structured_content["reference_mapping"]["images"], frames)
                self.assertNotIn("art_", result.content[0].text)
            self.assertEqual(reads, ids)
            self.deny = True
            self.assertTrue(call("video.create", idempotency_key="same").is_error)
            self.assertEqual(create.call_count, 2)

    def test_station_binding_shared_across_slots(self):
        aid = "vfa1_" + REF["version_id"]
        request = dict(artifact_id=aid, image_task_id=None, source_content_ref=None)
        self.version["source"] = dict(kind="user_import", project_id=PROJECT)
        start = self.prepare(**request, purpose="start_frame")
        end = self.prepare(**request, purpose="end_frame", filename="renamed.png", idempotency_key="second")
        self.assertEqual(start["status"], "committed")
        self.assertEqual(start["artifact_id"], aid)
        self.assertEqual(start["artifact"]["artifact_id"], end["artifact"]["artifact_id"])
        self.assertEqual(start["import_id"], end["import_id"])
        self.assertEqual((start["purpose"], end["purpose"]), ("start_frame", "end_frame"))
        self.assertNotIn("source_content_ref", end)
        self.assertNotIn("image_task_id", end)
        self.assertEqual(self.calls.count("content"), 1)
        self.assertEqual(self.calls.count("resolve"), 2)
        self.assertEqual(self.calls.count("scoped_read"), 1)
        with self.executor.imports._transaction(write=False) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM imports").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT count(*) FROM station_uses").fetchone()[0], 2)
        self.assertIn("error", self.prepare(**request, purpose="other"))
        self.deny = True
        self.assertIn("error", self.prepare(**request, purpose="start_frame"))
        self.assertEqual(self.calls.count("content"), 1)

    def test_station_binding_rechecks_cached_bytes(self):
        request = dict(artifact_id="vfa1_" + REF["version_id"], image_task_id=None,
                       source_content_ref=None, purpose="start_frame")
        self.version["source"] = dict(kind="user_import", project_id=PROJECT)
        start = self.prepare(**request)
        item = self.asset_store.get(start["artifact"]["artifact_id"], PROJECT)
        self.asset_store.content_path(item).write_bytes(b"x" * len(self.raw))
        self.assertIn("error", self.prepare(**request, idempotency_key="another"))
        self.assertEqual(self.calls.count("resolve"), 2)
        self.assertEqual(self.calls.count("scoped_read"), 1)

    def test_station_binding_rejects_mismatch_and_spoofed_origin(self):
        aid = "vfa1_" + REF["version_id"]
        self.assertIn("error", self.prepare(artifact_id=aid))
        for change in (dict(version_id=REF["store_id"]), dict(size=42), dict(sha256="0"*64),
                       dict(source={"project_id": "other"}), dict(organization_id="other")):
            self.changes = change
            self.assertIn("error", self.prepare(artifact_id=aid, source_content_ref=None, image_task_id=None))
        self.changes = dict(source={"project_id": PROJECT, "kind": "user_import"})
        self.assertIn("error", self.prepare(artifact_id=aid, source_content_ref=None))
        self.assertNotIn("content", self.calls)
        self.changes = {}
        original = self.prepare()
        by_id = self.prepare(artifact_id=aid, source_content_ref=None)
        self.assertEqual(original["import_id"], by_id["import_id"])
        self.assertEqual(self.calls.count("content"), 1)

    def test_schema_and_original_provenance_only_path(self):
        self.assertNotIn("video.import_prepare", {x["name"] for x in server.VIDEO_TOOLS_SCHEMA})
        original = self.prepare(image_task_id=None)
        self.assertEqual((original["source_verification"], original["offset"]), ("caller_supplied", 0))
        self.assertEqual(self.calls, [])
        self.assertIn("error", self.prepare())

    def test_wrong_origin_project_version_or_metadata(self):
        source = self.version["source"]
        for change in ({"organization_id": REF["store_id"]}, {"source": dict(source, service_id="video")},
                       {"source": dict(source, kind="user_import")}, {"source": dict(source, project_id="other")},
                       {"source": dict(source, run_id="other")}, {"size": 42}, {"sha256": "0"*64},
                       {"artifact_id": REF["store_id"]}, {"mime": "image/jpeg"}):
            with self.subTest(change=change):
                self.changes = change
                self.assertEqual(self.prepare()["error"]["code"], "image_source_mismatch")
        self.changes = {}
        self.assertIn("error", self.prepare(source_content_ref=None))
        self.assertIn("error", self.prepare(source_content_ref=dict(REF, version_id=REF["store_id"])))
        self.assertIn("error", self.prepare(image_task_id=""))
        self.assertIn("error", self.prepare(purpose="other"))
        self.assertNotIn("content", self.calls)
        self.assertFalse(self.asset_store.artifacts_root.exists())

    def test_retries_and_manual_upload_cannot_interfere(self):
        self.redirect = True
        self.assertIn("error", self.prepare())
        store = self.executor.imports
        with store._transaction(write=False) as db:
            iid = db.execute("SELECT id FROM imports").fetchone()[0]
        key = dict(project_id=PROJECT, import_id=iid)
        self.assertEqual(server.video_import_status(**key).structured_content["source_verification"], "pending")
        for result in (server.video_import_chunk(**key, offset=0, sha256=self.args["sha256"],
                                                content_base64=base64.b64encode(self.raw).decode()),
                       server.video_import_commit(**key)):
            self.assertEqual(result.structured_content["error"]["code"], "image_source_managed")
        self.redirect = False
        good = self.raw
        for bad in (good[:-1], good+b"x", b"x"*len(good)):
            self.raw = bad
            self.assertEqual(self.prepare()["error"]["code"], "image_source_mismatch")
        self.raw = good
        self.assertFalse(list(store.root.glob("*.image")))
        result = self.prepare()
        self.assertEqual(result["import_id"], iid)
        self.assertEqual(result["status"], "committed")
        self.assertEqual(result["source_verification"], "station_artifact")
        reads = self.calls.count("content")
        self.assertEqual(self.prepare(), result)
        self.assertEqual(reads, self.calls.count("content"))
        self.assertIn("error", server.video_import_commit(**key).structured_content)
        self.assertIn("error", self.prepare(filename="changed.png"))
        self.deny = True
        self.assertIn("error", server.video_import_status(**key).structured_content)

    def test_denial_and_revocation_during_transfer(self):
        self.deny = True
        self.assertIn("error", self.prepare())
        self.assertEqual(self.calls, ["write"])
        self.deny = False
        self.deny_after_read = True
        self.assertIn("error", self.prepare())
        self.assertFalse(self.asset_store.artifacts_root.exists())

    def test_corrupt_native_bytes_not_reused(self):
        row = self.prepare()
        key = dict(project_id=PROJECT, import_id=row["import_id"])
        asset = self.asset_store.get(row["artifact"]["artifact_id"])
        self.asset_store.content_path(asset).write_bytes(b"x"*len(self.raw))
        self.assertIn("error", self.prepare())
        self.assertIn("error", server.video_import_status(**key).structured_content)

    def test_concurrent_retries_publish_once(self):
        def begin(_):
            token = CALLER.set(ACTOR)
            try:
                return self.prepare()
            finally:
                CALLER.reset(token)
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(begin, range(3)))
        self.assertEqual(len({r["import_id"] for r in results}), 1)
        self.assertEqual(len({r["artifact"]["artifact_id"] for r in results}), 1)
        self.assertEqual(len(list(self.asset_store.artifacts_root.glob("art_*"))), 1)

    def test_matching_hash_cannot_replace_real_image_decode(self):
        self.raw = b"not an image"
        self.args.update(size=len(self.raw), sha256=hashlib.sha256(self.raw).hexdigest())
        self.version.update(size=len(self.raw), sha256=self.args["sha256"])
        self.assertIn("error", self.prepare())
        self.assertFalse(self.asset_store.artifacts_root.exists())
