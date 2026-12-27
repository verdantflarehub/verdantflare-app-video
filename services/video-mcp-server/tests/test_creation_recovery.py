"""Submission lookup must not traverse a paged list or start a generation."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from app import operator_forward, server
from app.artifacts import ArtifactStore
from app.delivery import CALLER
from app.tasks import TaskStore


class CreationRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.actor = {"user_id": "alice", "organization_id": "team"}
        self.addCleanup(CALLER.reset, CALLER.set(self.actor))
        self.enterContext(patch.dict(os.environ, {"VIDEO_ENGINE_CLUSTER_MCP_URL": "",
            "VIDEO_PROJECT_SERVICE_URL": "https://project.invalid", "VIDEO_PROJECT_SERVICE_TOKEN": "unit"}))
        self.store = TaskStore(Path(self.enterContext(tempfile.TemporaryDirectory())))
        self.enterContext(patch.object(server, "_active_tasks", return_value=self.store))
        self.enterContext(patch.object(server, "_is_task_nsfw", return_value=False))
        def check(req):
            self.assertEqual(json.loads(req.content), {"project_id": "mine"})
            allowed = req.headers["X-User-Id"] != "blocked" and req.headers["X-Organization-Id"] == "team"
            return httpx.Response(200 if allowed else 403)
        client = self.enterContext(httpx.Client(transport=httpx.MockTransport(check)))
        self.enterContext(patch.object(server.executor, "client", client))
        self.query = {"project_id": "mine", "idempotency_key": "original"}

    def seed(self):
        return self.store.create(**self.query, authority=dict(self.actor), input_digest="d",
                                 request={"route": "h3-fasth3", "prompt": "private"},
                                 runtime_task_id=None, status="queued")

    def test_local_is_exact_and_owner_bound(self):
        row = self.seed()
        for _ in range(2):
            reply = server.video_status(**self.query)
            self.assertEqual(reply.structured_content, {**self.query, "status": "queued",
                "video_task_id": row.video_task_id, "task_id": row.video_task_id})
        self.actor["user_id"] = "bob"
        self.assertTrue(server.video_status(**self.query).is_error)
        self.actor["user_id"] = "blocked"
        self.assertTrue(server.video_status(**self.query).is_error)
        self.assertTrue(server.video_status(**self.query, task_id=row.video_task_id).is_error)

    def test_duplicate_or_hidden_is_not_claimed(self):
        row = self.seed()
        with patch.object(server, "_is_task_nsfw", return_value=True):
            self.assertTrue(server.video_status(**self.query).is_error)
        self.store._write(row.model_copy(update={"video_task_id": "video_task_" + "a" * 32}))
        self.assert_unverified_submission()

    def assert_unverified_submission(self):
        reply = server.video_status(**self.query)
        self.assertTrue(reply.is_error)
        self.assertEqual(set(reply.structured_content), {"error"})
        error = reply.structured_content["error"]
        self.assertEqual(error["code"], "submission_lookup_unavailable")
        self.assertFalse(error["retryable"])

    def test_file_cache_and_list_do_not_survive_loss_of_access(self):
        self.seed()
        self.enterContext(patch.dict(os.environ, {"VIDEO_MCP_BEARER_TOKEN": "unit"}))
        files = ArtifactStore(self.store.root)
        item = files.create_from_chunks(project_id="mine", operation="generate",
                                        filename="clip.mp4", media_type="video/mp4", chunks=[b"fixture"])
        self.enterContext(patch.object(server, "_active_artifacts", return_value=files))
        app = Starlette(routes=[Route("/artifacts/{artifact_id}/content", server.artifact_content)])
        app.add_middleware(server.BearerAuthMiddleware)
        with TestClient(app) as client:
            path = "/artifacts/" + item.artifact_id + "/content"
            headers = {"Authorization": "Bearer unit", "X-Organization-Id": "team", "X-User-Id": "alice"}
            own = client.get(path, headers=headers)
            self.assertEqual(own.content, b"fixture")
            self.assertIn("no-store", own.headers["Cache-Control"])
            self.assertEqual(server.video_list().structured_content["total"], 1)
            headers["If-None-Match"] = own.headers["ETag"]
            for who, org in (("blocked", "team"), ("alice", "other")):
                self.actor.update(user_id=who, organization_id=org)
                headers.update({"X-User-Id": who, "X-Organization-Id": org})
                self.assertEqual(client.get(path, headers=headers).status_code, 403)
                self.assertEqual(server.video_list().structured_content["total"], 0)

    def test_owned_cluster_tasks_are_listed_once_and_read_only(self):
        from app import h3_history
        tid = 'vec-20261222101203-0003'
        t = dict(taskId=tid, userId="alice", organizationId="team", projectId="mine",
                 appId="video-engine-cluster", tool="videoh3.generate", status="succeeded",
                 route="h3-fasth3", outputArtifactId="art_" + "3"*32,
                 createdAt="2026-12-22T10:12:03Z", updatedAt="2026-12-22T10:14:08Z",
                 params={"prompt": "boat", "secret": "never"}, stageOutputs={"media": {"duration_seconds": 4}})
        def respond(req):
            self.assertEqual(req.method, "GET")
            self.assertEqual(req.headers["X-User-Id"], "alice")
            self.assertEqual(req.headers["X-Organization-Id"], "team")
            if req.url.path.endswith("/" + tid):
                return httpx.Response(200, json=t)
            self.assertEqual(req.url.path, "/api/v1/tasks")
            self.assertEqual(req.headers["X-Project-Id"], "mine")
            items = [t, t]
            for i, invalid in enumerate((dict(userId="else"), dict(organizationId="other"),
                                        dict(projectId="unknown"), dict(hidden=True), dict(tool="other"))):
                items.append(dict(t, taskId=tid + str(i), **invalid))
            return httpx.Response(200, json={"items": items})
        self.enterContext(patch.dict(os.environ, {"VIDEO_ENGINE_CLUSTER_MCP_URL": "https://engine.invalid/mcp"}))
        self.enterContext(patch.object(operator_forward, "_client",
            self.enterContext(httpx.Client(transport=httpx.MockTransport(respond)))))
        page = server.video_list(project_id="mine").structured_content
        self.assertEqual(page["total"], 1)
        self.assertEqual(page["tasks"][0]["video_task_id"], tid)
        self.assertEqual(server.video_list(project_id="mine", status="failed").structured_content["total"], 0)
        self.assertEqual(server.video_list(project_id="mine", offset=1).structured_content["tasks"], [])
        record = h3_history.get(self.store, tid)
        self.assertNotIn("secret", record.request)
        self.assertEqual(record.artifact_id, t["outputArtifactId"])
        self.assertEqual(self.store.list_tasks()[1], 0)
        t.update(userId="someone-else")
        self.assertEqual(h3_history.records(task_id=tid), [])
        t.update(userId="alice")
        with patch.object(server, "authorize", side_effect=PermissionError("revoked")):
            with self.assertRaises(PermissionError):
                server.video_list(project_id="mine")

    def test_cluster_outage_no_fake_empty_history(self):
        from app import h3_history
        self.enterContext(patch.dict(os.environ, {"VIDEO_ENGINE_CLUSTER_MCP_URL": "https://engine.invalid/mcp"}))
        client = self.enterContext(httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503))))
        with patch.object(operator_forward, "_client", client):
            local = [self.seed()]
            self.assertEqual(h3_history.merge(local, best_effort=True), local)
            with self.assertRaisesRegex(RuntimeError, "h3_history_unavailable"):
                h3_history.merge(local, "mine")

    def test_operator_lookup_uses_only_status_and_validates_reply(self):
        data = {**self.query, "task_id": "vec-20261222000000-0001", "status": "warming", "prompt": "private"}
        def respond(req):
            params = json.loads(req.content)["params"]
            self.assertEqual(params, {"name": "videoh3.status", "arguments": self.query})
            self.assertEqual(req.headers["X-User-Id"], "alice")
            self.assertEqual(req.headers["X-Project-Id"], "mine")
            return httpx.Response(200, json={"result": {"structuredContent": data}})
        self.enterContext(patch.dict(os.environ, {"VIDEO_ENGINE_CLUSTER_MCP_URL": "https://operator.invalid/mcp"}))
        operator_forward.set_client(self.enterContext(httpx.Client(transport=httpx.MockTransport(respond))))
        self.addCleanup(operator_forward.set_client, None)
        reply = server.video_status(**self.query)
        self.assertEqual(reply.structured_content, {**self.query, "task_id": data["task_id"],
                          "video_task_id": data["task_id"], "status": "warming"})
        self.seed()
        self.assert_unverified_submission()
        data["project_id"] = "another"
        self.assertTrue(server.video_status(**self.query).is_error)
        with patch.object(operator_forward, "call_tool", return_value=(503, {})):
            failure = server.video_status(**self.query)
            self.assertTrue(failure.is_error)
            self.assertEqual(failure.structured_content["error"]["code"], "submission_lookup_unavailable")
        # A generic 404 from an older operator is not proof of a missing submission.
        with patch.object(operator_forward, "call_tool", return_value=(404, {})):
            self.assertTrue(server.video_status(**self.query).is_error)
        miss = {"result": {"isError": True, "structuredContent": {"error": {"code": "SUBMISSION_NOT_FOUND"}}}}
        with patch.object(operator_forward, "call_tool", return_value=(404, miss)):
            recovered = server.video_status(**self.query)
            self.assertFalse(recovered.is_error)
            self.assertEqual(recovered.structured_content["idempotency_key"], self.query["idempotency_key"])

    def test_old_operator_does_not_promise_submission_recovery(self):
        profile = {"appId": operator_forward.ENGINE_CLUSTER, "stopped": False}
        with patch.object(operator_forward, "_fetch_engine_cluster_profile", return_value=(200, profile)):
            for expected in (False, True):
                result = operator_forward.h3_preflight_admission(project_id="mine")
                self.assertIs(result["submission_lookup"], expected)
                profile["submissionLookup"] = True
