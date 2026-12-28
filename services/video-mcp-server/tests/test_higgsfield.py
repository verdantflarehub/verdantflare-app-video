from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import uuid

import httpx

from app.artifacts import ArtifactStore
from app.delivery import CALLER
from app.executor import VideoExecutor
from app.dashboard import Dashboard
from app.artifact_compat import read_output_evidence
from app.providers.higgsfield_artifact import collect
from app.artifact_output import source, uuid7
from app.tasks import TaskStore, TaskConflict

ORG = "0199abcd-0000-7000-8000-000000000001"
USER = "0199abcd-0000-7000-8000-000000000002"
PROJECT = "0199abcd-0000-7000-8000-000000000003"
REMOTE = "11111111-1111-4111-8111-111111111111"


class HiggsfieldTest(unittest.TestCase):
    @patch("app.providers.higgsfield.validate_reference_media")
    def test_draft_requires_r2v_and_advertises_only_480p(self, probe):
        cap = next(c for c in self.executor.higgsfield.capabilities() if c["model"] == "seedance_2_5_draft")
        self.assertEqual(cap["modes"], ["reference_to_video"])
        self.assertEqual(cap["resolutions"], ["480p"])
        with self.assertRaisesRegex(ValueError, "reference_to_video_required"):
            self.create(model="seedance_2_5_draft", duration_seconds=4)
        refs = {"images": [], "videos": []}
        for group, mime, name in (("images", "image/png", "identity.png"), ("videos", "video/mp4", "motion.mp4")):
            asset = self.executor.artifacts.create_from_chunks(project_id=PROJECT, operation="import",
                filename=name, media_type=mime, chunks=[b"synthetic-media"])
            refs[group].append({"artifact_id": asset.artifact_id, "purpose": "reference"})
        record = self.create(model="seedance_2_5_draft", duration_seconds=4, references=refs)
        self.assertEqual(record.request["mode"], "reference_to_video")
        self.assertEqual(record.request["resolution"], "480p")
        self.assertEqual([v["kind"] for v in record.request["sources"]], ["image", "video"])
        full = self.create(idempotency_key="full-r2v", model="seedance_2_5", duration_seconds=4,
                           resolution="480p", references=refs)
        self.assertEqual(full.request["mode"], "reference_to_video")
        self.assertEqual(full.request["resolution"], "480p")
        self.assertEqual([v["kind"] for v in full.request["sources"]], ["image", "video"])
        from app import server
        with patch.object(server, "executor", self.executor), patch.object(self.executor.higgsfield, "quote", return_value={
                'credits':12, 'can_submit': True, 'blocked_reason':None, 'expires_at':'test-expiry'}) as quote:
            preview = server.video_preflight(project_id=PROJECT, route="higgsfield", model="seedance_2_5_draft",
                prompt="dance", duration_seconds=4, references=refs).structured_content
            self.assertNotIn("quoted_credits", preview)
            self.assertEqual(preview["resolved_output"]["mode"], "reference_to_video")
            quote.assert_not_called()
        for changes in ({"mode": "image_to_video"}, {"resolution": "720p"}):
            with self.assertRaises(ValueError):
                self.create(model="seedance_2_5_draft", duration_seconds=4, references=refs, **changes)
        refs["images"][0]["purpose"] = "first_frame"
        with self.assertRaisesRegex(ValueError, "invalid_reference"):
            self.create(model="seedance_2_5_draft", duration_seconds=4, references=refs)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.env = patch.dict(os.environ, {"HIGGSFIELD_GATEWAY_URL": "http://gateway.internal",
            "HIGGSFIELD_INTERNAL_TOKEN": "synthetic-internal-" + "x" * 32, "HIGGSFIELD_BINDING_ID": "team",
            "HIGGSFIELD_ORGANIZATION_ID": ORG, "HIGGSFIELD_ALLOWED_USERS": "", "HIGGSFIELD_ENABLED": "true",
            "VIDEO_PROJECT_SERVICE_URL": "http://project.internal", "VIDEO_PROJECT_SERVICE_TOKEN": "synthetic-project"})
        self.env.start()
        self.calls = []
        self.gateway_status = "running"
        self.gateway_stage = "remote_pending"
        self.deny_project = False
        self.fail_submit = False
        self.actor = CALLER.set({"organization_id": ORG, "user_id": USER})
        self.client = httpx.Client(transport=httpx.MockTransport(self.respond))
        self.executor = VideoExecutor(ArtifactStore(self.root), TaskStore(self.root), self.client)
        # Directory/lease behavior has independent tests. These tests exercise
        # the adapter after a real registry gate has admitted the exact model.
        gate = patch.object(self.executor, 'require_channel')
        self.registry_gate = gate.start()
        self.addCleanup(gate.stop)
        self.executor.higgsfield.client.close()
        self.executor.higgsfield.client = self.client

    def test_mcp_preflight_rejects_disabled_draft_without_quoting(self):
        from app import server
        from app.channel_errors import ChannelError
        asset = self.executor.artifacts.create_from_chunks(project_id=PROJECT, operation='import',
            filename='identity.png', media_type='image/png', chunks=[b'synthetic-media'])
        self.registry_gate.side_effect = ChannelError('provider_not_found', source='higgsfield', accepted=False)
        with patch.object(server, 'executor', self.executor), patch.object(self.executor.higgsfield, 'quote') as quote:
            result = server.video_preflight(project_id=PROJECT, route='higgsfield', model='seedance_2_5_draft',
                prompt='dance', duration_seconds=4,
                references={'images':[{'artifact_id':asset.artifact_id, 'purpose':'reference'}]})
        self.assertTrue(result.is_error)
        self.assertEqual(result.structured_content['error']['code'], 'provider_not_found')
        self.assertFalse(result.structured_content['error']['accepted'])
        self.registry_gate.assert_called_once_with('higgsfield', 'seedance_2_5_draft')
        quote.assert_not_called()

    def tearDown(self):
        CALLER.reset(self.actor)
        self.client.close()
        self.env.stop()
        self.temp.cleanup()

    def respond(self, req):
        self.calls.append(req)
        if req.url.host == "project.internal":
            self.assertEqual(uuid.UUID(req.headers["X-Request-Id"]).version, 7)
            return httpx.Response(403 if self.deny_project else 200, json={})
        if req.method == "POST":
            self.task_id = json.loads(req.content)["request_id"]
            if self.fail_submit:
                raise httpx.ReadTimeout("synthetic", request=req)
        return httpx.Response(200, json={"request_id": self.task_id, "binding_id": "team",
            "remote_id": None if self.gateway_stage in {"submission_unknown", "not_accepted"} else REMOTE,
            "error": "provider_not_accepted" if self.gateway_stage == "not_accepted" else None,
            "stage": self.gateway_stage, "status": self.gateway_status, "quoted_credits": 2,
            "media": {"sha256": "0" * 64, "size": 10},
            "created_at": "2026-10-14T00:00:00+00:00"})

    def create(self, **updates):
        args = dict(project_id=PROJECT, idempotency_key="attempt", route="higgsfield", model="grok_video_v15_lite",
                    prompt="paper boat", duration_seconds=2, aspect_ratio="16:9", references={})
        args.update(updates)
        return self.executor.generate(**args)

    def poll(self, record):
        state = dict(record.provider_state or {})
        state["next_poll_at"] = 0
        self.executor.tasks.update(record, provider_state=state)
        return self.executor.status(record.video_task_id)

    def test_order_capabilities_and_alias_replay_across_restart(self):
        from app import server
        from app.generation_orders import capabilities
        hf = capabilities(self.executor.higgsfield.capabilities()[0])
        self.assertTrue(hf["track_original_request"] and hf["read_original"] and hf["recover_in_dashboard"])
        self.assertFalse(hf["cancel"])
        self.assertTrue(capabilities({"route": "fal"})["recover_in_dashboard"])
        self.assertFalse(capabilities({"route": "comfyui"})["recover_in_dashboard"])
        self.assertEqual(self.calls, [])
        args = dict(project_id=PROJECT, idempotency_key="attempt", route="higgsfield",
                    model="grok_video_v15_lite", prompt="paper boat", duration_seconds=2,
                    aspect_ratio="16:9", references={})
        with patch.object(server, "executor", self.executor):
            first = server.video_create(**args).structured_content
            self.assertTrue(first["order_id"].startswith("video_order_"))
            self.assertIsNone(first["order"]["charged_credits"])
            self.fail_submit = True
            pending = self.poll(self.executor.tasks.get(first["task_id"]))
            self.assertEqual(pending.runtime_stage, "submission_unknown")
            self.executor.tasks = TaskStore(self.root)
            self.fail_submit = False
            duplicate = server.video_generate(**args).structured_content
            self.assertEqual(duplicate["order_id"], first["order_id"])
            self.assertEqual(duplicate["task_id"], first["task_id"])
            for change in (dict(prompt="another"), dict(duration_seconds=3)):
                self.assertTrue(server.video_generate(**{**args, **change}).is_error)
            self.poll(self.executor.tasks.get(first["task_id"]))
            self.assertEqual([r.method for r in self.calls if r.url.host == "gateway.internal"], ["POST", "GET"])

    def test_create_is_deferred_and_project_authorized(self):
        record = self.create()
        self.assertEqual(record.service, "higgsfield")
        self.assertTrue(all(r.url.host == "project.internal" for r in self.calls))
        self.assertEqual(self.create().video_task_id, record.video_task_id)
        with self.assertRaises(TaskConflict):
            self.create(prompt="different")
        ready = self.poll(record)
        self.assertEqual(ready.runtime_task_id, REMOTE)
        payload = json.loads(next(r.content for r in self.calls if r.url.host == "gateway.internal" and r.method == "POST"))
        self.assertEqual(payload["organization_id"], ORG)
        self.assertNotIn("authorization", payload)

    def test_missing_or_foreign_identity_never_reaches_provider(self):
        for actor in (None, {"user_id": USER, "organization_id": str(uuid.uuid4())}):
            token = CALLER.set(actor)
            try:
                with self.assertRaises(PermissionError):
                    self.create()
            finally:
                CALLER.reset(token)
        self.assertEqual(self.calls, [])

    def test_project_revocation_blocks_status_and_new_submit(self):
        record = self.create()
        self.deny_project = True
        with self.assertRaises(PermissionError):
            self.executor.higgsfield.authorize_record(record)
        observed = self.poll(record)
        self.assertEqual(observed.error["code"], "higgsfield_recovery_pending")
        self.assertTrue(all(r.url.host == "project.internal" for r in self.calls))

    def test_gateway_timeout_keeps_original_id_for_idempotent_recovery(self):
        record = self.create()
        self.fail_submit = True
        record = self.poll(record)
        self.assertEqual(record.runtime_stage, "submission_unknown")
        self.fail_submit = False
        self.poll(record)
        payloads = [json.loads(r.content) for r in self.calls if r.url.host == "gateway.internal" and r.method == "POST"]
        self.assertEqual(len(payloads), 1)
        self.assertTrue(any(r.method == 'GET' and r.url.path.endswith(record.video_task_id) for r in self.calls))

    def test_unknown_provider_submission_only_queries_existing_gateway_task(self):
        self.gateway_stage = "submission_unknown"
        record = self.poll(self.create())
        self.poll(record)
        gateway_calls = [r for r in self.calls if r.url.host == "gateway.internal"]
        self.assertEqual([r.method for r in gateway_calls], ["POST", "GET"])

    def test_original_id_reports_confirmed_nonacceptance_without_resubmission(self):
        self.gateway_stage = "submission_unknown"
        original = self.poll(self.create())
        self.gateway_stage = "not_accepted"
        self.gateway_status = "failed"
        terminal = self.poll(original)
        self.assertEqual(terminal.status, "failed")
        self.assertEqual(terminal.error["code"], "provider_not_accepted")
        self.assertIs(terminal.error["accepted"], False)
        self.assertEqual(self.create().video_task_id, original.video_task_id)
        calls = [r for r in self.calls if r.url.host == "gateway.internal"]
        self.assertEqual([r.method for r in calls], ["POST", "GET"])
        self.assertEqual(calls[-1].url.path, "/v1/jobs/" + original.video_task_id)

    def test_higgsfield_poll_preserves_original_quote_and_remote_id(self):
        record = self.poll(self.create())
        adapter = self.executor.higgsfield
        calls = []
        reply = dict(request_id=record.video_task_id, binding_id="team", remote_id=REMOTE,
                     status="running", stage="remote_pending", lifecycle={"acceptance": "accepted"})

        def respond(req):
            if req.url.host == "project.internal":
                return self.respond(req)
            calls.append((req.method, req.url.path))
            return httpx.Response(200, content=body)

        with httpx.Client(transport=httpx.MockTransport(respond)) as client, patch.object(adapter, "client", client):
            for change in ({}, {"quoted_credits": None}):
                body = json.dumps(dict(reply, **change))
                record = self.poll(record)
                self.assertEqual(record.provider_state["quoted_credits"], 2)
                self.assertIsNone(record.error)
            for body in [json.dumps(dict(reply, quoted_credits=value)) for value in (False, -1, 3, "2")] + [
                json.dumps(reply)[:-1] + ',"quoted_credits":9,"quoted_credits":2}',
                json.dumps(dict(reply, lifecycle={"acceptance": "rejected"})),
                json.dumps(dict(reply, status="failed", stage="not_accepted")),
                json.dumps(dict(reply, remote_id=42)),
                json.dumps(dict(reply, stage="completed", status="completed", media={})),
            ]:
                before = record.order_events
                record = self.poll(record)
                self.assertEqual(record.error["code"], "higgsfield_recovery_pending")
                self.assertEqual(record.runtime_task_id, REMOTE)
                self.assertEqual(record.provider_state["quoted_credits"], 2)
                self.assertEqual(record.order_events, before)
        self.assertEqual(calls, [("GET", "/v1/jobs/" + record.video_task_id)] * 11)

    def test_higgsfield_unknown_submission_needs_remote_id_for_completion(self):
        self.gateway_stage = "submission_unknown"
        record = self.poll(self.create())
        adapter = self.executor.higgsfield
        def respond(req):
            if req.url.host == "project.internal":
                return self.respond(req)
            self.assertEqual(req.method, "GET")
            return httpx.Response(200, json=dict(request_id=record.video_task_id, binding_id="team",
                status="completed", stage="completed", remote_id=None, media={"size": 1}))
        with httpx.Client(transport=httpx.MockTransport(respond)) as client, patch.object(adapter, "client", client), \
                patch.object(adapter, "collect_media") as collect:
            record = self.poll(record)
            collect.assert_not_called()
        self.assertEqual(record.runtime_stage, "submission_unknown")
        self.assertEqual(record.provider_state["quoted_credits"], 2)
        self.assertFalse(record.runtime_task_id)

    def test_status_error_cannot_revoke_known_provider_acceptance(self):
        record = self.poll(self.create())
        self.assertEqual(record.runtime_task_id, REMOTE)
        original = self.executor.higgsfield.client
        def failure(req):
            if req.url.host == 'project.internal':
                return self.respond(req)
            self.assertEqual(req.method, 'GET')
            return httpx.Response(503, json={'accepted': False, 'error': {
                'source': 'higgsfield', 'code': 'provider_unavailable',
                'message': 'Status lookup is temporarily unavailable.'}})
        with httpx.Client(transport=httpx.MockTransport(failure)) as client:
            self.executor.higgsfield.client = client
            observed = self.poll(record)
        self.executor.higgsfield.client = original
        self.assertTrue(observed.error['accepted'])
        self.assertEqual(observed.error['code'], 'provider_unavailable')
        self.assertEqual(observed.runtime_task_id, REMOTE)

    def test_native_output_requires_persisted_media_and_original_identity(self):
        record = self.poll(self.create())
        self.assertIsNone(read_output_evidence(self.executor.tasks, record))
        data = b"verified-media-fixture"
        media = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        path = self.executor.tasks.root / (record.video_task_id + ".higgsfield.mp4")
        path.write_bytes(data)
        record = self.executor.tasks.update(record, runtime_stage="collecting", media=media, provider_state={"produced_media": media})
        self.assertEqual(read_output_evidence(self.executor.tasks, record), (path, media))
        with patch.dict(os.environ, {"HIGGSFIELD_ORGANIZATION_ID": uuid7()}):
            self.assertIsNone(read_output_evidence(self.executor.tasks, record))
        with patch.dict(os.environ, {"HIGGSFIELD_ALLOWED_USERS": uuid7()}):
            self.assertIsNone(read_output_evidence(self.executor.tasks, record))

    def test_collection_failure_preserves_saved_artifact_upload_receipt(self):
        record = self.create()
        self.gateway_status = "completed"
        self.gateway_stage = "completed"
        def collect(adapter, current, media):
            state = dict(current.provider_state)
            state["artifact_upload_id"] = "saved-upload"
            self.executor.tasks.update(current, provider_state=state, runtime_stage="collecting")
            raise httpx.ReadTimeout("synthetic")
        with patch("app.providers.higgsfield_artifact.collect", side_effect=collect):
            observed = self.poll(record)
        self.assertEqual(observed.provider_state["artifact_upload_id"], "saved-upload")
        self.assertEqual(observed.runtime_stage, "collection_failed")
        self.assertEqual(observed.status, "failed")
        before = len(self.calls)
        self.executor.higgsfield.status(observed)
        self.assertEqual(len(self.calls), before)

    def test_order_recovery_scoped_replay_and_validation_history(self):
        self.check_order_recovery(legacy=False)

    def test_legacy_rejected_task_maps_only_after_explicit_recovery(self):
        self.check_order_recovery(legacy=True)

    def check_order_recovery(self, *, legacy):
        from types import SimpleNamespace
        from app.generation_orders import action
        record, media, observed, upload = self.artifact_case(legacy=legacy)
        media.update(integrity="passed", validation="mismatch", width=1916, height=1080,
                     duration_ms=2000, frame_rate=24)
        adapter = self.executor.higgsfield
        tasks = self.executor.tasks
        record = tasks.update(record, status="failed", runtime_stage="media_rejected",
                              provider_state={**(record.provider_state or {}), "quoted_credits": 0})
        if legacy:
            # Prior releases persisted neither an order identifier nor its events.
            path = tasks.root / (record.video_task_id + ".json")
            raw = record.model_dump_json(exclude={"order_id", "order_events"}).encode()
            path.write_bytes(raw)
            reopened = TaskStore(tasks.root.parent)
            record = reopened.find_idempotency(record.project_id, record.idempotency_key)
            self.assertIsNone(record.order_id)
            with self.assertRaises(TaskConflict):
                reopened.delete_task(record.video_task_id)
            dashboard = Dashboard(self.executor)
            def visible(status):
                request = SimpleNamespace(query_params={"status": status}, headers={},
                                          app=SimpleNamespace(state=SimpleNamespace()))
                return dashboard.snapshot(request)["tasks"]
        calls = []
        def reply(req):
            if req.url.host == "project.internal":
                return self.respond(req)
            if req.url.host == "gateway.internal":
                calls.append(req.url.path)
                self.assertEqual(req.headers["X-Remote-Id"], REMOTE)
                if req.method == "POST":
                    self.assertTrue(req.url.path.endswith("/recover"))
                    return httpx.Response(200, json={"request_id": record.video_task_id,
                        "binding_id": "team", "remote_id": REMOTE, "media": media,
                        "lifecycle": {"generation": "completed", "collection": "staged"}})
                self.assertTrue(req.url.path.endswith("/original"))
            return upload(req)
        with self.artifact_clients(reply):
            self.deny_project = True
            with self.assertRaises(PermissionError):
                action(adapter, record.video_task_id, "recover", "a" * 32)
            self.assertFalse(calls)
            self.deny_project = False
            if legacy:
                self.assertEqual(len(visible("failed")), 1)
                self.assertFalse(visible("orders"))
                for _ in range(2):
                    self.assertTrue(dashboard.detail(record.video_task_id)["order"]["can_recover"])
                self.assertEqual(path.read_bytes(), raw)
                self.assertFalse(calls)
            expected_order = record.order_id
            for _ in range(2):
                result = action(adapter, record.video_task_id, "recover", "a" * 32)
                self.assertEqual(result["quoted_credits"], 0)
                self.assertEqual(result["delivery"], "original_only")
                self.assertEqual(result["collection"], "stored")
                if legacy and expected_order is None:
                    expected_order = result["order_id"]
                self.assertTrue(expected_order)
                self.assertEqual(result["order_id"], expected_order)
            if legacy:
                saved = reopened.find_idempotency(record.project_id, record.idempotency_key)
                self.assertEqual(saved.order_id, expected_order)
                self.assertEqual(saved.runtime_task_id, REMOTE)
                self.assertEqual(len(visible("order_mismatch")), 1)
            self.assertEqual(len(calls), 2)
            self.assertEqual(observed["puts"], 1)
            saved = tasks.get(record.video_task_id)
            self.assertEqual(saved.status, "failed")
            with self.assertRaises(ValueError):
                adapter.content_path(saved)
            with patch.object(adapter, "content_path", return_value=Path("verified")):
                for _ in range(2):
                    checked = action(adapter, record.video_task_id, "revalidate", "b" * 32)
            self.assertEqual(len(checked["events"]), len(result["events"]) + 1)
            self.assertEqual(checked["events"][-1]["ratio_error_px"], 4)
            self.assertEqual(checked["delivery"], "original_only")
            self.assertEqual(checked["content_ref"], result["content_ref"])
            with self.assertRaises(TaskConflict):
                tasks.delete_task(record.video_task_id)

    def test_first_mismatch_gets_protected_version_without_manual_recovery(self):
        from app.generation_orders import snapshot
        record, media, observed, upload = self.artifact_case()
        media.update(integrity="passed", validation="mismatch", width=1916, height=1080,
                     duration_ms=2000, frame_rate=24)
        def reply(req):
            if req.url.host == "project.internal":
                return self.respond(req)
            if req.url.host == "gateway.internal" and not req.url.path.endswith("/original"):
                self.assertEqual(req.method, "GET")
                return httpx.Response(200, json={"request_id": record.video_task_id, "remote_id": REMOTE,
                    "binding_id": "team", "status": "failed", "stage": "original_only",
                    "lifecycle": {"generation": "completed"}, "media": media})
            return upload(req)
        with self.artifact_clients(reply):
            saved = self.poll(record)
            self.assertEqual(snapshot(saved)["delivery"], "original_only")
            self.assertEqual(saved.runtime_stage, "original_only")
            self.assertEqual(self.executor.status(record.video_task_id), saved)
            self.assertEqual(observed["downloads"], 1)
            self.assertEqual(observed["puts"], 1)

    def test_unknown_legacy_order_cannot_generate_or_infer_receipt(self):
        from app.generation_orders import action, snapshot
        record = self.executor.tasks.update(self.create(), order_id=None, status="failed",
                                            runtime_stage="media_rejected", runtime_task_id="")
        self.assertEqual(snapshot(record)["generation"], "unknown")
        with self.assertRaises(TaskConflict):
            action(self.executor.higgsfield, record.video_task_id, "recover", "a" * 32)
        self.assertFalse(any(req.url.host == "gateway.internal" for req in self.calls))

    def artifact_case(self, loss=None, corrupt=False, foreign=False, *, legacy=False):
        record = self.poll(self.create())
        data = b"verified-media-fixture"
        media = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
        upload_id = uuid7()
        version = dict(store_id=uuid7(), artifact_id=uuid7(), version_id=uuid7(),
                       sha256=media["sha256"], size=media["size"], source=source(record),
                       organization_id=ORG, created_by=USER, mime="video/mp4")
        if foreign:
            version["organization_id"] = uuid7()
        observed = {"prepares": [], "puts": 0, "commits": 0, "downloads": 0, "state": "prepared", "lost": False}

        def reply(req):
            if req.url.host == "gateway.internal":
                observed["downloads"] += 1
                return httpx.Response(200, content=data)
            self.assertEqual(req.headers["X-User-Id"], USER)
            self.assertEqual(req.headers["X-Organization-Id"], ORG)
            self.assertEqual(uuid.UUID(req.headers["X-Request-Id"]).version, 7)
            if req.method == "POST" and req.url.path.endswith("/generation-originals"):
                body = json.loads(req.content)
                self.assertEqual(body["output_id"], "0")
                body = body["upload"]
                if legacy:
                    saved = self.executor.tasks.get(record.video_task_id)
                    self.assertTrue(saved.order_id)
                    version["source"] = source(saved)
                self.assertEqual(body["source"], version["source"])
                observed["prepares"].append(body)
                if loss == "prepare" and not observed["lost"]:
                    observed["lost"] = True
                    raise httpx.ReadTimeout("synthetic", request=req)
                return httpx.Response(200, json={"upload_id": upload_id})
            if req.method == "GET" and req.url.path.endswith(upload_id):
                return httpx.Response(200, json={"state": observed["state"]})
            if req.method == "PUT":
                self.assertEqual(req.read(), data)
                observed["puts"] += 1
                if loss == "put" and not observed["lost"]:
                    observed["lost"] = True
                    raise httpx.ReadTimeout("synthetic", request=req)
                return httpx.Response(200, json={"state": "prepared"})
            if req.method == "POST" and req.url.path.endswith("/commit"):
                observed["commits"] += 1
                observed["state"] = "committed"
                if loss == "commit" and not observed["lost"]:
                    observed["lost"] = True
                    raise httpx.ReadTimeout("synthetic", request=req)
                return httpx.Response(200, json=version)
            self.assertEqual(req.url.params["artifact_id"], version["artifact_id"])
            return httpx.Response(200, content=b"bad" if corrupt else data)

        return record, media, observed, reply

    @contextmanager
    def artifact_clients(self, reply):
        client_type = httpx.Client
        original = self.executor.higgsfield.client
        gateway = client_type(transport=httpx.MockTransport(reply))
        self.executor.higgsfield.client = gateway
        try:
            with patch.dict(os.environ, {"VIDEO_ARTIFACT_SERVICE_URL": "http://artifact.internal",
                     "VIDEO_ARTIFACT_SERVICE_TOKEN": "synthetic-artifact-" + "x" * 32}), \
                 patch("app.artifact_output.httpx.Client",
                     side_effect=lambda **kwargs: client_type(transport=httpx.MockTransport(reply), **kwargs)):
                yield
        finally:
            gateway.close()
            self.executor.higgsfield.client = original

    def clear_artifact_fixture(self):
        # Only synthetic fixtures in this test's TemporaryDirectory.
        for path in self.executor.tasks.root.glob("*"):
            if path.is_file():
                path.unlink()

    def test_native_artifact_response_loss_reuses_write_and_upload_identity(self):
        for loss in ("prepare", "put", "commit"):
            with self.subTest(loss=loss):
                record, media, observed, reply = self.artifact_case(loss=loss)
                with self.artifact_clients(reply):
                    with self.assertRaises(httpx.ReadTimeout):
                        collect(self.executor.higgsfield, record, media)
                    durable = self.executor.tasks.get(record.video_task_id)
                    self.assertNotEqual(durable.status, "succeeded")
                    ready = collect(self.executor.higgsfield, durable, media)
                self.assertEqual(ready.status, "succeeded")
                self.assertEqual(len({p["write_id"] for p in observed["prepares"]}), 1)
                self.assertEqual(observed["downloads"], 1)
                self.assertEqual(observed["puts"], 1)
                self.assertEqual(ready.provider_state["artifact_upload_id"], durable.provider_state.get(
                    "artifact_upload_id", ready.provider_state["artifact_upload_id"]))
                self.clear_artifact_fixture()

    def test_recovery_probes_original_upload_without_gateway_or_cache(self):
        from app.artifact_compat import higgsfield_output_path
        from app.artifact_output import recover_upload
        from app.generation_orders import action, failed

        record, media, observed, reply = self.artifact_case(loss="commit")
        tasks = self.executor.tasks
        with self.artifact_clients(reply):
            with self.assertRaises(httpx.ReadTimeout):
                collect(self.executor.higgsfield, record, media)
        cache = higgsfield_output_path(tasks, record)
        cache.rename(cache.with_suffix(".offline"))
        durable = failed(tasks, record)

        def unavailable(req):
            if req.method == "GET":
                return httpx.Response(200, json={"state": "prepared"})
            self.assertTrue(req.url.path.endswith("/commit"))
            return httpx.Response(409, json={"code": "CONTENT_NOT_READY"})

        with self.artifact_clients(unavailable):
            self.assertIsNone(recover_upload(tasks, durable))
        for payload in ([], {"state": "committed", "upload_id": uuid7()}):
            with self.artifact_clients(lambda req: httpx.Response(200, json=payload)):
                with self.assertRaisesRegex(ValueError, "artifact_receipt_mismatch"):
                    recover_upload(tasks, durable)
        with self.artifact_clients(reply), patch.object(self.executor.higgsfield, "authorize_record",
                                                      return_value=record.authority):
            for _ in range(2):
                result = action(self.executor.higgsfield, record.video_task_id, "recover", "c" * 32)
                self.assertEqual(result["delivery"], "validated")
        self.assertEqual(observed["downloads"], 1)
        self.assertEqual(observed["puts"], 1)
        self.assertEqual(observed["commits"], 2)
        self.assertFalse(cache.exists())

    def test_native_artifact_requires_matching_receipt_and_readback(self):
        for corrupt, foreign, expected in ((True, False, "artifact_readback_mismatch"),
                                            (False, True, "artifact_receipt_mismatch")):
            with self.subTest(expected=expected):
                record, media, observed, reply = self.artifact_case(corrupt=corrupt, foreign=foreign)
                env_patch = {"VIDEO_ARTIFACT_VERIFY_READBACK": "1"} if corrupt else {}
                with unittest.mock.patch.dict(os.environ, env_patch, clear=False), self.artifact_clients(reply):
                    with self.assertRaisesRegex(ValueError, expected):
                        collect(self.executor.higgsfield, record, media)
                self.assertNotEqual(self.executor.tasks.get(record.video_task_id).status, "succeeded")
                self.clear_artifact_fixture()

    def test_mcp_mismatch_list_result_cancel_and_proof(self):
        from app import server
        self.enterContext(patch.object(server.app.state, "tasks", self.executor.tasks))
        self.enterContext(patch.object(server.app.state, "ratings",
                                       server.ContentRatingStore(self.executor.tasks.db_path, domain="video")))
        from app.generation_orders import list_orders
        record, media, observed, upload = self.artifact_case()
        media.update(integrity="passed", validation="mismatch", width=1916, height=1080,
                     duration_ms=2000, frame_rate=24, ratio_tolerance_px=2)
        with self.artifact_clients(upload):
            saved = collect(self.executor.higgsfield, record, media)
        tid = saved.video_task_id
        version = dict(saved.provider_state["content_ref"], source=source(saved),
                       sha256=media["sha256"], size=media["size"], organization_id=ORG, mime="video/mp4")
        def metadata(req):
            if req.url.host == "project.internal":
                return self.respond(req)
            self.assertEqual(req.url.path, "/v2/artifacts/" + version["version_id"])
            return httpx.Response(200, json=version)
        with patch.object(server, "executor", self.executor), self.artifact_clients(metadata):
            def result(**kw):
                return server.video_result(task_id=tid, **kw)
            status = server.video_status(task_id=tid).structured_content["order"]
            self.assertEqual(status["expected"]["width_at_measured_height"], 1920)
            self.assertEqual(status["measured"]["width"], 1916)
            self.assertEqual(status["measured"]["ratio_tolerance_px"], 2)
            self.assertEqual(status["generation"], "completed")
            self.assertEqual(status["validation"], "mismatch")
            self.assertTrue(result().is_error)
            with patch.object(self.executor, "result", side_effect=AssertionError):
                self.assertIn("execution_proof", result(execution_proof_only=True).structured_content)
            import asyncio
            def request_original():
                return asyncio.run(server.mcp.call_tool("video.result", dict(task_id=tid, original=True)))
            self.assertTrue(request_original().is_error)
            self.assertEqual(self.executor.higgsfield.content_path(saved, original=True).stat().st_size, media["size"])
            cancelled = server.video_cancel(task_id=tid).structured_content
            self.assertEqual(cancelled["cancellation"], "unsupported")
            self.assertIsNone(cancelled["order"]["refunded_credits"])
            self.assertEqual(cancelled["order"]["content_ref"], status["content_ref"])
            page = server.video_list(view="orders", order_filter="mismatch", limit=1).structured_content
            self.assertEqual(page["total"], 1)
            self.assertEqual(page["orders"][0]["outputs"], [status])
            self.assertEqual(server.video_list(view="orders", offset=1).structured_content["orders"], [])
            second = saved.model_copy(update={"provider_state": {"output_id": "1"},
                                             "runtime_stage": "collection_failed", "media": None})
            partial = list_orders([saved, second, saved], "partial")
            self.assertEqual((partial[0]["output_count"], partial[0]["recovery_count"]), (2, 1))
            self.deny_project = True
            self.assertEqual(server.video_list(view="orders").structured_content["total"], 0)
            with self.assertRaises((PermissionError, ValueError)):
                self.executor.higgsfield.content_path(saved, original=True)
            self.deny_project = False
            (self.executor.tasks.root / (tid + ".higgsfield.mp4")).write_bytes(b"bad")
            with self.assertRaises((PermissionError, ValueError)):
                self.executor.higgsfield.content_path(saved, original=True)
        self.assertEqual(observed["downloads"], 1)

    def test_cancel_unsupported_keeps_inflight_job_then_finish_wins(self):
        from app import server
        self.enterContext(patch.object(server.app.state, "tasks", self.executor.tasks))
        self.enterContext(patch.object(server.app.state, "ratings",
                                       server.ContentRatingStore(self.executor.tasks.db_path, domain="video")))
        record = self.poll(self.create())
        with patch.object(server, "executor", self.executor):
            for _ in range(2):
                response = server.video_cancel(task_id=record.video_task_id).structured_content
                self.assertEqual(response["status"], "running")
                self.assertEqual(response["cancellation"], "unsupported")
            self.assertEqual(len(response["order"]["events"]), 1)
            self.assertFalse(any(r.method == "DELETE" for r in self.calls))
            self.gateway_status = self.gateway_stage = "completed"
            with patch("app.providers.higgsfield_artifact.collect",
                       side_effect=lambda a, r, m: self.executor.tasks.update(r, status="succeeded")):
                finished = self.poll(self.executor.tasks.get(record.video_task_id))
            self.assertEqual(finished.status, "succeeded")
            self.assertEqual(self.executor.cancel_generation(record).status, "succeeded")

    def test_content_reauthorizes_fixed_version_and_detects_tampered_cache(self):
        record, media, observed, reply = self.artifact_case()
        with self.artifact_clients(reply):
            ready = collect(self.executor.higgsfield, record, media)
        version = dict(ready.provider_state["content_ref"], source=source(ready),
                       sha256=ready.media["sha256"], size=ready.media["size"], organization_id=ORG, mime="video/mp4")
        metadata_calls = []
        denied = False
        def metadata(req):
            if req.url.host == "project.internal":
                return self.respond(req)
            metadata_calls.append(req)
            self.assertEqual(req.url.path, "/v2/artifacts/" + version["version_id"])
            self.assertEqual(req.headers["X-User-Id"], USER)
            self.assertEqual(req.headers["X-Organization-Id"], ORG)
            self.assertEqual(req.url.params["artifact_id"], version["artifact_id"])
            return httpx.Response(403 if denied else 200, json=version)
        with self.artifact_clients(metadata):
            path = self.executor.higgsfield.content_path(ready)
            self.assertTrue(path.is_file())
            denied = True
            with self.assertRaises(PermissionError):
                self.executor.higgsfield.content_path(ready)
            denied = False
            version["source"] = dict(source(ready), project_id=uuid7())
            with self.assertRaisesRegex(ValueError, "artifact_receipt_mismatch"):
                self.executor.higgsfield.content_path(ready)
            version["source"] = source(ready)
            path.write_bytes(b"x" * path.stat().st_size)
            with self.assertRaisesRegex(ValueError, "media_integrity_failed"):
                self.executor.higgsfield.content_path(ready)
            self.deny_project = True
            count = len(metadata_calls)
            with self.assertRaises(PermissionError):
                self.executor.higgsfield.content_path(ready)
            self.assertEqual(len(metadata_calls), count)

    def test_dashboard_never_discloses_higgsfield_task_to_foreign_identity(self):
        from types import SimpleNamespace
        record = self.create()
        dashboard = Dashboard(self.executor)
        token = CALLER.set({"user_id": USER, "organization_id": uuid7()})
        try:
            with self.assertRaises(PermissionError):
                dashboard.detail(record.video_task_id)
            with self.assertRaises(PermissionError):
                dashboard.thumbnail(record.video_task_id)
            snapshot = dashboard.snapshot(SimpleNamespace(query_params={}, headers={}, app=SimpleNamespace(state=SimpleNamespace())))
            self.assertEqual(snapshot["tasks"], [])
            self.assertEqual(snapshot["projects"], [])
        finally:
            CALLER.reset(token)


    def test_wan_references_stream_in_order_and_quote_does_not_generate(self):
        self.check_mixed_quote("wan3_0", 15, "480p")

    def test_magi_mixed_quote(self):
        self.check_mixed_quote("magi_2", 30, "1080p")

    def test_magi_default_and_invalid_resolution(self):
        with self.assertRaisesRegex(ValueError, "unsupported_resolution"):
            self.create(model="magi_2", duration_seconds=7, resolution="720p")
        record = self.create(model="magi_2", duration_seconds=7)
        self.assertEqual(record.request["resolution"], "1080p")

    @patch("app.providers.higgsfield.validate_reference_media")
    def test_happy_wan_six_images_and_music(self, probe):
        refs = {"images": [], "audios": []}
        for i in range(7):
            name, mime, group = ("clip.wav", "audio/wav", "audios") if i == 6 else (f"{i}.png", "image/png", "images")
            asset = self.executor.artifacts.create_from_chunks(project_id=PROJECT, operation="import",
                filename=name, media_type=mime, chunks=[bytes([i]) * 64])
            refs[group].append({"artifact_id": asset.artifact_id, "purpose": "reference"})
        def receive(req):
            if req.method != 'PUT':
                return self.respond(req)
            project, sha, fmt = req.url.path.split("/")[-3:]
            return httpx.Response(200, json={"status": "committed", "project_id": project, "sha256": sha,
                "format": fmt, "size": len(req.content), "kind": req.headers["X-Media-Kind"]})
        provider = self.executor.higgsfield
        provider.client = httpx.Client(transport=httpx.MockTransport(receive))
        record = self.create(model="happy_wan", duration_seconds=5, aspect_ratio="16:9",
                             resolution="720p", references=refs)
        payload = provider.generation_payload(record.request)
        self.assertEqual([item["kind"] for item in payload["references"]], ["image"] * 6 + ["audio"])
        self.assertEqual(probe.call_args.args[1], "audio/wav")
        with self.assertRaises(ValueError):
            self.create(model="wan3_0", references=refs)
        with self.assertRaises(ValueError):
            self.create(model="happy_wan", references={"images": refs["images"] * 9})

    def test_happy_wan_dance_quote(self):
        self.check_mixed_quote("happy_wan", 45, "720p")

    @patch("app.providers.higgsfield.validate_reference_media")
    def check_mixed_quote(self, model, duration, resolution, probe):
        refs = {"images": [], "videos": []}
        for group, mime, filename, payload in (("images", "image/png", "a.png", b"a" * 50),
                ("images", "image/png", "b.png", b"b" * 60), ("videos", "video/mp4", "dance.mp4", b"v" * 100)):
            asset = self.executor.artifacts.create_from_chunks(project_id=PROJECT, operation="import",
                filename=filename, media_type=mime, chunks=[payload])
            refs[group].append({"artifact_id": asset.artifact_id, "purpose": "reference"})
        received = []
        def respond(req):
            if req.method == "PUT":
                parts = req.url.path.split("/")
                info = {"project_id": parts[-3], "sha256": parts[-2], "format": parts[-1],
                        "kind": req.headers["X-Media-Kind"], "size": len(req.content)}
                self.assertEqual(hashlib.sha256(req.content).hexdigest(), info["sha256"])
                received.append(info)
                return httpx.Response(200, json={"status": "committed", **info})
            if req.url.path == "/v1/budget":
                body = json.loads(req.content)
                row = dict(model_id=model, operation="video.generate", unit="credits")
                spec = dict(mode="reference_to_video", duration_seconds=duration, resolution=resolution,
                    aspect_ratio="9:16", first_frame=False, last_frame=False, image_count=2, video_count=1, audio_count=0)
                if body["action"] == "list":
                    return httpx.Response(200, json=dict(source="higgsfield", models=[row | {k:[v] for k,v in spec.items()}]))
                self.assertEqual(body["spec"], spec)
                return httpx.Response(200, json=dict(row, source="higgsfield", count=1, status="unknown",
                                                    amount=None, reason="rate_unknown"))
            return self.respond(req)
        self.executor.higgsfield.client = httpx.Client(transport=httpx.MockTransport(respond))
        record = self.create(model=model, duration_seconds=duration, aspect_ratio="9:16", resolution=resolution, references=refs)
        self.assertEqual(record.request["mode"], "reference_to_video")
        self.assertEqual(self.executor.higgsfield.quote(record.request)["reason"], "rate_unknown")
        self.assertEqual(received, [])
        self.executor.higgsfield.generation_payload(record.request)
        self.assertEqual(probe.call_args.kwargs["video_limit"], {"happy_wan": 45, "magi_2": 30}.get(model, 15))
        self.assertEqual([r["kind"] for r in received], ["image", "image", "video"])
        self.assertEqual(record.runtime_stage, "prepared")
        self.assertFalse(any(r.url.path == "/v1/jobs" for r in self.calls))
        self.executor.higgsfield.client.close()

    def test_wan_capability_modes_are_registered_in_mcp_schema(self):
        from app.server import VIDEO_TOOLS_SCHEMA
        from jsonschema import Draft202012Validator
        schema = next(t["inputSchema"] for t in VIDEO_TOOLS_SCHEMA if t["name"] == "video.create")
        caps = next(c for c in self.executor.higgsfield.capabilities() if c["model"] == "wan3_0")
        validator = Draft202012Validator(schema["properties"]["mode"])
        for mode in caps["modes"]:
            self.assertEqual(list(validator.iter_errors(mode)), [])
        self.assertEqual(caps["duration_seconds"]["maximum"], 15)

    def test_wan_rejects_foreign_and_tampered_references_before_upload(self):
        asset = self.executor.artifacts.create_from_chunks(project_id=PROJECT, operation="import",
            filename="a.png", media_type="image/png", chunks=[b"original"])
        refs = {"images": [{"artifact_id": asset.artifact_id, "purpose": "identity"}]}
        with self.assertRaises(Exception):
            self.create(project_id=uuid7(), model="wan3_0", references=refs)
        self.executor.artifacts.content_path(asset).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "source_integrity_failed"):
            self.create(model="wan3_0", references=refs)
        self.assertTrue(all(r.url.host == "project.internal" for r in self.calls))


    def test_channel_health_projects_real_adapter_configuration_without_identity_or_token(self):
        adapter = self.executor.higgsfield
        observed = adapter.channel_health()
        self.assertEqual(observed, {"enabled": True, "configured": True,
            "binding_digest": hashlib.sha256(json.dumps(["team", ORG], separators=(",", ":")).encode()).hexdigest()})
        self.assertNotIn(ORG, json.dumps(observed))
        self.assertNotIn(adapter.token, json.dumps(observed))
        adapter.enabled = False
        self.assertFalse(adapter.channel_health()["enabled"])
        adapter.token = ""
        self.assertFalse(adapter.channel_health()["configured"])
        self.assertEqual(self.calls, [])


    def test_kling_preview_frames_and_duration(self):
        import io
        from PIL import Image
        from app.dashboard import Submission
        adapter = self.executor.higgsfield
        args = dict(project_id=PROJECT, model="kling_4_5_preview", prompt="turn", duration_seconds=45,
                    aspect_ratio=None, references={})
        form = dict(args, route="higgsfield", idempotency_key="one")
        Submission(**form)
        req, _ = adapter.normalize(**args)
        self.assertEqual((req["mode"], req["resolution"]), ("text_to_video", "1080p"))
        frames = []
        for purpose, color in (("first_frame", "blue"), ("last_frame", "green")):
            buf = io.BytesIO()
            Image.new("RGB", (560, 240), color).save(buf, format="PNG")
            asset = self.executor.artifacts.create_from_chunks(project_id=PROJECT, operation="import",
                filename=purpose + ".png", media_type="image/png", chunks=[buf.getvalue()])
            frames.append({"artifact_id": asset.artifact_id, "purpose": purpose})
        start, _ = adapter.normalize(**dict(args, references={"images": frames[:1]}, duration_seconds=3))
        self.assertEqual((start["mode"], start["aspect_ratio"]), ("image_to_video", "21:9"))
        both, _ = adapter.normalize(**dict(args, references={"images": frames[::-1]}, resolution="480p"))
        payload = adapter.generation_payload(both)
        self.assertEqual(payload["mode"], "first_last_frame_to_video")
        self.assertEqual(payload["source"], adapter.generation_payload(start)["source"])
        self.assertNotEqual(payload["end_source"], payload["source"])
        for overrides in (dict(duration_seconds=2), dict(duration_seconds=46), dict(resolution="720p"),
                          dict(mode="reference_to_video"), dict(references={"videos": [frames[0]]}),
                          dict(references={"images": frames[1:]}), dict(references={"images": [frames[0]]*2}),
                          dict(references={"images": frames}, aspect_ratio="9:16")):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                adapter.normalize(**dict(args, **overrides))

    def test_minimax_h3_modes_frames_and_mcp_schema(self):
        from PIL import Image
        import io
        from app.server import VIDEO_TOOLS_SCHEMA
        from jsonschema import Draft202012Validator

        schema = next(t["inputSchema"] for t in VIDEO_TOOLS_SCHEMA if t["name"] == "video.create")
        caps = next(c for c in self.executor.higgsfield.capabilities() if c["model"] == "minimax_h3")
        mode_validator = Draft202012Validator(schema["properties"]["mode"])
        res_validator = Draft202012Validator(schema["properties"]["resolution"])
        for mode in caps["modes"]:
            self.assertEqual(list(mode_validator.iter_errors(mode)), [])
        for res in caps["resolutions"]:
            self.assertEqual(list(res_validator.iter_errors(res)), [])

        def make_png(color):
            buf = io.BytesIO()
            Image.new("RGB", (320, 180), color).save(buf, format="PNG")
            return buf.getvalue()

        start_asset = self.executor.artifacts.create_from_chunks(project_id=PROJECT, operation="import",
            filename="start.png", media_type="image/png", chunks=[make_png("blue")])
        end_asset = self.executor.artifacts.create_from_chunks(project_id=PROJECT, operation="import",
            filename="end.png", media_type="image/png", chunks=[make_png("green")])

        i2v_req, _ = self.executor.higgsfield.normalize(
            project_id=PROJECT, model="minimax_h3", prompt="smile", duration_seconds=5, aspect_ratio="16:9",
            references={"images": [{"artifact_id": start_asset.artifact_id, "purpose": "first_frame"}]})
        self.assertEqual(i2v_req["mode"], "image_to_video")
        self.assertEqual(i2v_req["resolution"], "2K")
        self.assertIsNotNone(i2v_req["source"])
        self.assertNotIn("end_source", i2v_req)

        fl2v_req, _ = self.executor.higgsfield.normalize(
            project_id=PROJECT, model="minimax_h3", prompt="open door", duration_seconds=10, aspect_ratio="16:9",
            references={"images": [
                {"artifact_id": start_asset.artifact_id, "purpose": "first_frame"},
                {"artifact_id": end_asset.artifact_id, "purpose": "last_frame"},
            ]})
        self.assertEqual(fl2v_req["mode"], "first_last_frame_to_video")
        self.assertEqual(fl2v_req["resolution"], "2K")
        payload = self.executor.higgsfield.generation_payload(fl2v_req)
        self.assertIn("source", payload)
        self.assertIn("end_source", payload)

        with self.assertRaisesRegex(ValueError, "first_frame_reference_required"):
            self.executor.higgsfield.normalize(
                project_id=PROJECT, model="minimax_h3", prompt="end only", duration_seconds=5, aspect_ratio="16:9",
                references={"images": [{"artifact_id": end_asset.artifact_id, "purpose": "last_frame"}]})

        with self.assertRaisesRegex(ValueError, "unsupported_resolution"):
            self.executor.higgsfield.normalize(
                project_id=PROJECT, model="minimax_h3", prompt="sky", duration_seconds=5, aspect_ratio="16:9",
                resolution="720p", references={})

    def test_seedance_2_5_supports_1080p_without_widening_other_models(self):
        from app.server import VIDEO_TOOLS_SCHEMA
        from jsonschema import Draft202012Validator

        schema = next(t["inputSchema"] for t in VIDEO_TOOLS_SCHEMA if t["name"] == "video.create")
        caps = next(c for c in self.executor.higgsfield.capabilities() if c["model"] == "seedance_2_5")
        self.assertEqual(caps["resolutions"], ["480p", "720p", "1080p"])
        res_validator = Draft202012Validator(schema["properties"]["resolution"])
        for res in caps["resolutions"]:
            self.assertEqual(list(res_validator.iter_errors(res)), [])

        req_t2v, _ = self.executor.higgsfield.normalize(
            project_id=PROJECT, model="seedance_2_5", prompt="rainy neon street", duration_seconds=5,
            aspect_ratio="16:9", resolution="1080p", references={})
        self.assertEqual(req_t2v["resolution"], "1080p")
        self.assertEqual(req_t2v["mode"], "text_to_video")

        for restricted in ("wan3_0", "grok_video_v15_lite", "minimax_h3"):
            with self.subTest(model=restricted), self.assertRaisesRegex(ValueError, "unsupported_resolution"):
                self.executor.higgsfield.normalize(
                    project_id=PROJECT, model=restricted, prompt="sky", duration_seconds=5,
                    aspect_ratio="16:9", resolution="1080p", references={})


if __name__ == "__main__":
    unittest.main()
