"""Exercise Video's normal task entry points with a fake Flow gateway and Station."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import secrets
import tempfile
import unittest
import uuid
from unittest.mock import patch

import httpx

from app.artifact_output import uuid7
from app.artifacts import ArtifactStore
from app.dashboard import task_channel, channel_label
from app.delivery import CALLER
from app.executor import VideoExecutor
from app.tasks import TaskStore, TaskConflict


class GoogleFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "sample.mp4"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=s=32x18:r=5",
                            "-t", "4", "-c:v", "mpeg4", "-movflags", "+faststart", str(target)], check=True)
            cls.media = target.read_bytes()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.org, self.user, self.project, self.call = uuid7(), uuid7(), uuid7(), secrets.token_hex(16)
        env = {"GOOGLE_FLOW_GATEWAY_URL":"http://flow.invalid","GOOGLE_FLOW_INTERNAL_TOKEN":secrets.token_hex(),
               "GOOGLE_FLOW_ORGANIZATION_ID":self.org,"VIDEO_PROJECT_SERVICE_URL":"http://project.invalid",
               "VIDEO_PROJECT_SERVICE_TOKEN":secrets.token_hex(),"VIDEO_ARTIFACT_SERVICE_URL":"http://artifact.invalid",
               "VIDEO_ARTIFACT_SERVICE_TOKEN":secrets.token_hex()}
        self.enterContext(patch.dict(os.environ,env))
        ctx = CALLER.set({"user_id":self.user,"organization_id":self.org})
        self.addCleanup(CALLER.reset,ctx)
        self.client = httpx.Client(transport=httpx.MockTransport(self.respond))
        self.addCleanup(self.client.close)
        self.exe = VideoExecutor(ArtifactStore(root), TaskStore(root), self.client)
        self.adapter = self.exe.google_flow
        self.adapter.client.close()
        self.adapter.client = self.client
        self.gate = self.enterContext(patch.object(self.exe,"require_channel"))
        self.loss = None
        self.lost = self.denied = False
        self.reading_film = False
        self.project_opens = []
        self.posts = self.reads = self.checks = 0
        self.payloads, self.uploads, self.prepares = [], [], []
        self.digest = hashlib.sha256(self.media).hexdigest()
        self.upload, self.receipt = uuid7(), dict(store_id=uuid7(),artifact_id=uuid7(),version_id=uuid7())
        self.committed = False
        self.accepted, self.stage = True,"succeeded"
        self.transport = httpx.MockTransport(self.artifact)
        self.client_type = httpx.Client

    def artifact(self, req):
        path = req.url.path
        self.assertEqual(req.headers["X-User-Id"],self.user)
        if path.endswith("/generation-originals"):
            data = json.loads(req.content)["upload"]
            self.prepares.append(data["write_id"])
            self.assertEqual(data["source"], {"kind":"task_output","service_id":"video","run_id":self.exe.tasks.get(self.key).order_id,
                                             "task_id":str(uuid.UUID(self.call)),"project_id":self.project})
            self.source = data["source"]
            phase, result = "prepare", {"upload_id":self.upload}
        elif path == "/v2/artifacts/" + self.receipt["version_id"]:
            return httpx.Response(200, json=self.receipt | dict(source=self.source, organization_id=self.org,
                created_by=self.user, mime="video/mp4", sha256=self.digest, size=len(self.media)))
        elif path.endswith(self.upload):
            return httpx.Response(200,json={"state":"committed" if self.committed else "prepared"})
        elif req.method=="PUT":
            self.assertEqual(req.content,self.media)
            phase,result = "put", {}
        elif path.endswith("/commit"):
            self.committed = True
            phase,result = "commit", self.receipt | dict(source=self.source,organization_id=self.org,
                created_by=self.user,mime="video/mp4",sha256=self.digest,size=len(self.media))
        else:
            return httpx.Response(200,content=self.media)
        if self.loss == phase and not self.lost:
            self.lost = True
            raise httpx.ReadTimeout("fixture")
        return httpx.Response(200,json=result)

    def respond(self, req):
        path = req.url.path
        if path.endswith("/project/open"):
            expected = {"project_id": self.project}
            if not self.reading_film:
                expected["require_write"] = True
            body = json.loads(req.content)
            self.assertEqual(body, expected)
            self.project_opens.append(body)
            return httpx.Response(403 if self.denied else 200,json={})
        self.checks += 1
        self.assertEqual((req.headers["X-Organization-Id"],req.headers["X-User-Id"],req.headers["X-Project-Id"],
                          req.headers["X-Project-Write"]), (self.org,self.user,self.project,"true"))
        if path=="/v1/capabilities":
            return httpx.Response(200,json={"models":{"video":["veo-lite","omni-1.2-flash"]}})
        if path=="/v1/account":
            return httpx.Response(200,json={"authorized":True})
        if path=="/v1/budget":
            payload = json.loads(req.content)
            row = dict(operation="video.generate", model_id="veo-lite", unit="credits")
            if payload["action"] == "list":
                return httpx.Response(200, json=dict(source="google-flow", models=[
                    dict(row, duration_seconds=[4], aspect_ratio=["16:9"], reference_count=[0, 1], video_count=[0], upscale=[])]))
            return httpx.Response(200, json=dict(row, source="google-flow", status="estimated",
                                                  amount="3", reason=None, count=1))
        if path=="/v1/inputs":
            digest=hashlib.sha256(req.content).hexdigest()
            self.uploads.append(digest)
            return httpx.Response(200,json={"sha256":digest,"size":len(req.content)})
        if path.endswith("/content"):
            self.reads += 1
            return httpx.Response(200,content=self.media,headers={"Content-Type":"video/mp4","X-Content-SHA256":self.digest})
        if req.method=="POST":
            self.assertEqual(path,"/v1/jobs")
            self.posts += 1
            data = json.loads(req.content)
            self.payloads.append(data)
            self.key = data["request_id"]
            if self.loss=="submit":
                raise httpx.ReadTimeout("fixture")
        else:
            self.assertEqual(path,"/v1/jobs/"+self.key)
        return httpx.Response(200,json=dict(request_id=self.key,call_id=self.call,accepted=self.accepted,
                                           state=self.stage,credits=3))

    def create(self, **changes):
        args = dict(route="google-flow",project_id=self.project,idempotency_key="scene",model="veo-lite",
                    prompt="paper boat",duration_seconds=4,aspect_ratio="16:9",references={})
        return self.exe.generate(**(args | changes))

    def poll(self, record):
        with patch("app.artifact_output.httpx.Client",side_effect=lambda **kw:self.client_type(transport=self.transport,**kw)):
            return self.exe.status(record.video_task_id)

    def test_create_does_not_request_or_store_a_quote(self):
        with patch.object(self.client, "post", wraps=self.client.post) as post:
            record = self.create()
        self.assertFalse(any(call.args[0].endswith(("/v1/budget", "/v1/cost")) for call in post.call_args_list))
        self.assertNotIn("quoted_credits", record.provider_state or {})
        self.assertNotIn("budget_limit", record.request)

    def test_budget_stops_at_gateway_denial(self):
        from app.budget import price
        from app.channel_errors import ChannelError
        actor = dict(organization_id=self.org, user_id=self.user)
        args = dict(project_id=self.project, model="veo-lite", prompt="secret", references={})
        basis = dict(reference_count=0, duration_seconds=4)
        send = self.client.post
        for status, code in [(401, "authorization_required"), (403, "forbidden")]:
            for phase in ("list", "quote"):
                def reply(url, **kwargs):
                    if kwargs["json"]["action"] == phase:
                        return httpx.Response(status, json={"error": {"code": "private"}})
                    return send(url, **kwargs)

                with patch.object(self.client, "post", side_effect=reply) as post:
                    with self.assertRaises(ChannelError) as caught:
                        price(self.exe, actor, "google-flow", args, basis)
                    self.assertEqual(caught.exception.code, code)
                    self.assertEqual(post.call_count, 1 if phase == "list" else 2)

    def test_price_with_reference_never_reads_or_uploads_it(self):
        from app.budget import price
        actor = dict(organization_id=self.org, user_id=self.user)
        args = dict(project_id=self.project, model="veo-lite", prompt="secret",
                    references={"images": [dict(artifact_id="vfa1_" + uuid7(), purpose="subject")]})
        basis = dict(reference_count=1, duration_seconds=4)
        with patch.object(self.adapter, "reference_source", side_effect=AssertionError), \
                patch.object(self.client, "post", wraps=self.client.post) as post:
            self.assertEqual(price(self.exe, actor, "google-flow", args, basis)["amount"], "3")
            self.assertEqual(post.call_count, 2)
            listing, quote = post.call_args_list
            self.assertEqual(listing.args[0], self.adapter.url + "/v1/budget")
            self.assertEqual(listing.args, quote.args)
            self.assertEqual(listing.kwargs["json"], dict(action="list", operation="video.generate"))
            self.assertEqual(quote.kwargs["json"], dict(action="quote", operation="video.generate",
                model_id="veo-lite", count=1, spec=dict(duration_seconds=4, aspect_ratio="16:9",
                                                       reference_count=1, video_count=0)))
            with self.assertRaises(PermissionError):
                price(self.exe, dict(actor, organization_id="other"), "google-flow", args, basis)
            self.assertEqual(post.call_count, 2)
            post.return_value = httpx.Response(404)
            self.assertIsNone(price(self.exe, actor, "google-flow", args, basis))
            self.assertEqual(post.call_count, 3)
        self.assertEqual((self.posts, self.uploads), (0, []))

    def test_mismatch_is_preserved_without_another_fetch(self):
        from app.generation_orders import snapshot
        actual = {"width": 1916, "height": 1080, "frame_rate": 24, "duration_ms": 4000}
        rec = self.create()
        with patch("app.providers.grok.GrokVideoAdapter.probe", return_value=actual):
            saved = self.poll(rec)
        self.assertEqual(snapshot(saved)["delivery"], "original_only")
        self.assertEqual(saved.provider_state["content_ref"], self.receipt)
        self.assertEqual(self.poll(saved).status, "failed")
        self.assertEqual(self.reads, 1)

    def test_project_preflight_and_reference_bytes(self):
        asset = self.exe.artifacts.create_from_chunks(project_id=self.project,operation="import",filename="ref.png",
                                                      media_type="image/png",chunks=[b"fixture"])
        rec=self.create(references={"images":[{"artifact_id":asset.artifact_id,"purpose":"subject"}]})
        self.assertFalse(self.uploads)
        self.assertEqual(self.poll(rec).status,"succeeded")
        self.assertEqual(self.payloads,[dict(request_id=rec.video_task_id,capability="video",model="veo-lite",
            parameters=dict(prompt="paper boat",duration=4,aspect="16:9",reference_images=self.uploads))])
        self.assertEqual(self.uploads,[asset.sha256])
        self.assertEqual(channel_label(task_channel(rec)),"Google Flow")

    def test_unknown_polls_original_job_and_rejects_changed_intent(self):
        self.accepted,self.stage=None,"dispatching"
        rec=self.create()
        self.assertEqual(self.create().video_task_id,rec.video_task_id)
        with self.assertRaises(TaskConflict):
            self.create(prompt="changed intent")
        self.assertEqual(self.poll(rec).runtime_stage,"submission_unknown")
        self.assertEqual(self.poll(rec).runtime_stage,"submission_unknown")
        self.assertEqual(self.posts,1)

    def test_flow_credits_require_a_generation_receipt(self):
        from app.generation_orders import snapshot
        self.accepted, self.stage = None, "submission_unknown"
        rec = self.poll(self.create())
        self.assertIsNone(snapshot(rec)["charged_credits"])
        original = self.client.get

        def read(stage, amount, reason=None, accepted=True):
            def respond(url, **kwargs):
                if "/v1/jobs/" not in url:
                    return original(url, **kwargs)
                self.assertTrue(url.endswith("/v1/jobs/" + self.key))
                return httpx.Response(200, json=dict(
                    request_id=self.key, call_id=self.call, state=stage, accepted=accepted,
                    reason_code=reason, credits=amount, reserved=10))
            with patch.object(self.client, "get", side_effect=respond):
                return self.adapter.status(rec, defer_collect=True)

        for amount, reason in [(0, None), (3, "charge_unconfirmed"), (None, None),
                               (False, "charge_confirmed"), (-1, "charge_confirmed"),
                               ("10", "charge_confirmed"), (2**31, "charge_confirmed")]:
            current = read("running", amount, reason)
            self.assertEqual(current.runtime_stage, "running")
            self.assertIsNone(snapshot(current)["charged_credits"])
        self.assertEqual(snapshot(read("running", 7, "charge_confirmed"))["charged_credits"], 7)
        regressed = read("submission_unknown", 0, accepted=None)
        self.assertEqual(regressed.runtime_stage, "running")
        self.assertEqual(snapshot(regressed)["charged_credits"], 7)
        for amount in (None, 99):
            self.assertEqual(snapshot(read("running", amount, "charge_confirmed"))["charged_credits"], 7)
        collected = read("succeeded", None)
        self.assertEqual(collected.runtime_stage, "collecting")
        self.assertEqual(snapshot(collected)["charged_credits"], 7)
        self.assertEqual((self.posts, self.reads), (1, 0))

    def test_flow_confirmed_zero_is_not_an_unknown_charge(self):
        from app.generation_orders import snapshot
        rec = self.create()
        post = self.client.post

        def zero(url, **kwargs):
            result = post(url, **kwargs)
            if url.endswith("/v1/jobs"):
                return httpx.Response(200, json=dict(result.json(), credits=0))
            return result

        with patch.object(self.client, "post", side_effect=zero):
            current = self.adapter.status(rec, defer_collect=True)
        self.assertEqual(current.runtime_stage, "collecting")
        self.assertEqual(snapshot(current)["charged_credits"], 0)
        self.assertEqual((self.posts, self.reads), (1, 0))

    def test_ambiguous_flow_receipts_only_recover_original_job(self):
        self.loss = "submit"
        rec = self.create()
        self.assertEqual(self.poll(rec).runtime_stage, "submission_unknown")
        body = dict(request_id=self.key, call_id="b"*32, accepted=False, state="failed")
        raw = json.dumps(body).encode()
        bad = [b'{"request_id":"other",' + raw[1:], b'{"accepted":true,' + raw[1:],
               json.dumps(dict(body, accepted=None)).encode(),
               json.dumps(dict(body, capability="image")).encode(),
               json.dumps(dict(body, model="other")).encode()]
        original = self.adapter.client.get
        for status, content in [(200, value) for value in bad] + [(307, raw)]:
            def respond(url, **kwargs):
                if "/v1/jobs/" not in url:
                    return original(url, **kwargs)
                self.assertTrue(url.endswith("/v1/jobs/" + self.key))
                return httpx.Response(status, content=content)
            with patch.object(self.adapter.client, "get", side_effect=respond):
                current = self.poll(rec)
                self.assertEqual(current.runtime_stage, "submission_unknown")
                self.assertFalse(current.runtime_task_id)
                self.assertEqual(self.reads, 0)
        self.assertEqual(self.poll(rec).status, "succeeded")
        self.assertEqual(self.posts, 1)

    def test_submit_response_lost_reopens_original_task(self):
        self.loss="submit"
        rec=self.create()
        self.assertEqual(self.poll(rec).runtime_stage,"submission_unknown")
        self.assertEqual(self.poll(rec).status,"succeeded")
        self.assertEqual(self.posts,1)

    def test_denied_project_and_foreign_org_never_reach_gateway(self):
        self.denied=True
        with self.assertRaises(PermissionError):
            self.create()
        token=CALLER.set({"organization_id":uuid7(),"user_id":self.user})
        try:
            with self.assertRaises(PermissionError):
                self.create()
        finally:
            CALLER.reset(token)
        self.assertEqual(self.checks,0)

    def check_artifact_loss(self,phase):
        self.loss=phase
        rec=self.create()
        partial=self.poll(rec)
        self.assertNotEqual(partial.status,"succeeded")
        self.assertTrue(self.lost)
        if phase in ("put", "commit"):
            cache = self.exe.tasks.root / (rec.video_task_id + ".google-flow.mp4")
            cache.rename(cache.with_suffix(".offline"))
        self.assertEqual(self.poll(partial).runtime_stage, "collection_failed")
        from app.generation_orders import action
        self.project_opens.clear()
        with patch("app.artifact_output.httpx.Client",side_effect=lambda **kw:self.client_type(transport=self.transport,**kw)):
            result = action(self.exe.google_flow, rec.video_task_id, "recover", "a"*32)
        self.assertIn({"project_id": self.project, "require_write": True}, self.project_opens)
        self.assertEqual(result["delivery"], "validated")
        ready=self.exe.tasks.get(rec.video_task_id)
        self.assertEqual(ready.status,"succeeded")
        from app.native_orders import film_receipt
        self.project_opens.clear()
        self.reading_film = True
        with patch("app.providers.membership.httpx.Client",
                   side_effect=lambda **kw:self.client_type(transport=self.transport,**kw)):
            film = film_receipt(self.exe, ready)
            self.assertEqual(self.project_opens, [{"project_id": self.project}])
            self.assertEqual(film, dict(task_id=rec.video_task_id, project_id=self.project,
                artifact_id="vfa1_"+self.receipt["version_id"], source=self.source,
                sha256=self.digest, size=len(self.media)))
            self.denied = True
            with self.assertRaises(PermissionError):
                film_receipt(self.exe, ready)
        self.assertEqual(self.project_opens, [{"project_id": self.project}] * 2)
        self.assertEqual(self.posts,1)
        self.assertEqual(self.reads,1)
        self.assertEqual(set(self.prepares),{partial.provider_state["artifact_write_id"]})
        self.assertEqual(ready.provider_state["artifact_upload_id"],self.upload)
        self.assertEqual(ready.provider_state["content_ref"],self.receipt)

    def test_prepare_response_lost(self):
        self.check_artifact_loss("prepare")

    def test_put_response_lost(self):
        self.check_artifact_loss("put")

    def test_commit_response_lost(self):
        self.check_artifact_loss("commit")

    def test_veo_quality_rejects_references_and_catalog_exposes_limits(self):
        from app.channel_catalog import read_directory, declaration_profiles
        from app.channel_specs import reference_limits

        asset = self.exe.artifacts.create_from_chunks(
            project_id=self.project, operation="import", filename="face.png",
            media_type="image/png", chunks=[b"fixture"],
        )
        with self.assertRaisesRegex(ValueError, "unsupported_references"):
            self.create(model="veo-quality", references={"images": [{"artifact_id": asset.artifact_id, "purpose": "character"}]})
        with self.assertRaisesRegex(ValueError, "mode_reference_mismatch"):
            self.create(model="veo-quality", mode="reference_to_video", references={})
        self.assertEqual(self.checks, 0)

        directory = read_directory("google-flow", "http://flow.invalid", "t" * 32)
        by_id = {cap["model_id"]: cap for cap in directory["capabilities"]}
        self.assertEqual(by_id["veo-quality"]["parameter_schema"]["properties"]["mode"]["enum"], ["text_to_video"])
        self.assertEqual(by_id["veo-quality"]["parameter_schema"]["properties"]["references"]["properties"]["images"]["maxItems"], 0)
        self.assertIn("ref_cap=0", by_id["veo-quality"]["input_summary"])
        self.assertEqual(by_id["veo-fast"]["parameter_schema"]["properties"]["references"]["properties"]["images"]["maxItems"], 3)
        self.assertNotIn("omni-flash", by_id)
        self.assertEqual(by_id["omni-1.2-flash"]["display_name"], "Omni 1.2 Flash")
        self.assertEqual(by_id["omni-1.2-flash"]["parameter_schema"]["properties"]["references"]["properties"]["images"]["maxItems"], 7)
        self.assertEqual(by_id["omni-1.2-flash"]["parameter_schema"]["properties"]["duration_seconds"]["enum"], list(range(3, 16)))

        q_profiles = declaration_profiles(by_id["veo-quality"])
        self.assertEqual([p["mode"] for p in q_profiles], ["text_to_video"])
        self.assertEqual(q_profiles[0]["input_limits"], {"images": 0, "videos": 0, "audio_files": 0})
        f_profiles = {p["mode"]: p for p in declaration_profiles(by_id["veo-fast"])}
        self.assertEqual(f_profiles["reference_to_video"]["input_limits"], {"images": 3, "videos": 0, "audio_files": 0})

        from app.channel_catalog import flow_supplier_profiles
        for model_id, cap in by_id.items():
            with self.subTest(model=model_id):
                official = {p["mode"]: p for p in flow_supplier_profiles(cap)}
                self.assertEqual(official["image_to_video"]["input_limits"]["images"], 1)
                self.assertEqual(official["first_last_frame_to_video"]["input_limits"]["images"], 2)
                self.assertEqual("video_editing" in official, model_id == "omni-1.2-flash")
                self.assertEqual("reference_to_video" in official, model_id != "veo-quality")
                if model_id in ("veo-fast", "veo-lite"):
                    self.assertEqual(official["reference_to_video"]["duration_choices_seconds"], [8])
                self.assertEqual(cap["parameter_schema"]["properties"]["references"]["properties"]["videos"]["maxItems"],
                                 1 if model_id == "omni-1.2-flash" else 0)

        q_limits = reference_limits("google-flow", "veo-quality")
        self.assertEqual(q_limits["images"], 0)
        self.assertEqual(q_limits["videos"], 0)
        self.assertNotIn("reference_to_video", q_limits["by_mode"])
        self.assertEqual(reference_limits("google-flow", "veo-fast")["images"], 3)
        self.assertEqual(reference_limits("google-flow", "veo-fast")["videos"], 0)
        self.assertEqual(reference_limits("google-flow", "omni-1.2-flash")["images"], 7)
        self.assertEqual(reference_limits("google-flow", "omni-1.2-flash")["videos"], 1)

        vid_asset = self.exe.artifacts.create_from_chunks(
            project_id=self.project, operation="import", filename="source.mp4",
            media_type="video/mp4", chunks=[b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"],
        )
        with self.assertRaisesRegex(ValueError, "unsupported_references"):
            self.create(model="veo-fast", references={"videos": [{"artifact_id": vid_asset.artifact_id, "purpose": "source_video"}]})
        rec = self.create(
            model="omni-1.2-flash", duration_seconds=6, upscale="1080p",
            references={"images": [{"artifact_id": asset.artifact_id, "purpose": "character"}],
                        "videos": [{"artifact_id": vid_asset.artifact_id, "purpose": "source_video"}]},
        )
        self.assertEqual(rec.request["mode"], "video_editing")
        self.assertEqual(rec.request["upscale"], "1080p")
        self.assertEqual(self.adapter.payload(rec.request)["parameters"]["upscale"], "1080p")
        self.assertEqual(len(rec.request["video_sources"]), 1)
        self.assertEqual(len(rec.request["sources"]), 1)
        with self.assertRaisesRegex(ValueError, "unsupported_upscale"):
            self.create(model="veo-lite", idempotency_key="lite-up", upscale="1080p")
        self.assertNotIn("upscale", by_id["veo-lite"]["parameter_schema"]["properties"])
        self.assertEqual(by_id["omni-1.2-flash"]["parameter_schema"]["properties"]["upscale"]["enum"], ["1080p"])

    def test_pre_send_rejection_marks_failed_with_rejected_error(self):
        from app.dashboard import task_presentation

        self.accepted, self.stage = False, "failed"
        orig_respond = self.respond

        def _respond_rejected(req):
            resp = orig_respond(req)
            if req.url.path.startswith("/v1/jobs"):
                data = resp.json()
                data["reason_code"] = "rejected"
                data["reserved"] = 0
                data["credits"] = 0
                return httpx.Response(200, json=data)
            return resp

        self.adapter.client = httpx.Client(transport=httpx.MockTransport(_respond_rejected))
        self.addCleanup(self.adapter.client.close)
        asset = self.exe.artifacts.create_from_chunks(
            project_id=self.project, operation="import", filename="face.png",
            media_type="image/png", chunks=[b"fixture"],
        )
        vid_asset = self.exe.artifacts.create_from_chunks(
            project_id=self.project, operation="import", filename="source.mp4",
            media_type="video/mp4", chunks=[b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"],
        )
        rec = self.create(
            idempotency_key="edit-refused",
            model="omni-1.2-flash",
            duration_seconds=3,
            references={
                "images": [{"artifact_id": asset.artifact_id, "purpose": "character"}],
                "videos": [{"artifact_id": vid_asset.artifact_id, "purpose": "source_video"}],
            },
        )
        pres = task_presentation(rec)
        self.assertEqual((pres["generation_code"], pres["generation_label"]), ("VED", "原片视频编辑"))
        settled = self.poll(rec)
        self.assertEqual(settled.status, "failed")
        self.assertEqual(settled.runtime_stage, "failed")
        self.assertEqual(settled.error["code"], "rejected")
        self.assertIs(settled.error["accepted"], False)
