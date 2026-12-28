from __future__ import annotations

import asyncio
import copy
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import httpx
from starlette.testclient import TestClient

from app.artifacts import ArtifactStore
from app.dashboard import Dashboard
from app.executor import ExecutionError, VideoExecutor
from app.tasks import TaskStore


class DashboardTest(unittest.TestCase):
    def test_tela_failure_cleanup_scoped_and_confirmed(self):
        from app import tela_history, operator_forward
        ids = [f"tela-20261225040121-{i:04}" for i in range(6)]
        rows = [dict(taskId=tid, projectId="demo" if i < 5 else "other",
                     userId="u", organizationId="org", appId="tela", tool="tela.render",
                     status=["failed", "running", "succeeded", "failed", "failed", "failed"][i],
                     params={"prompt": "test"}, outputArtifactId="art_" + "a" * 32 if i == 2 else "",
                     createdAt="2026-12-25T04:01:21Z", updatedAt="2026-12-25T04:01:28Z")
                for i, tid in enumerate(ids)]
        calls = []

        def bridge(req):
            if req.method == "GET":
                if req.url.path.endswith(tuple(ids)):
                    return httpx.Response(200, json=next(r for r in rows if req.url.path.endswith(r["taskId"])))
                return httpx.Response(200, json={"items": rows})
            self.assertEqual(req.url.path, "/api/v1/tasks/remove")
            self.assertEqual(req.headers["X-Project-Id"], "demo")
            self.assertEqual(req.headers["X-Organization-Id"], "org")
            self.assertEqual(req.headers["X-User-Id"], "u")
            items = json.loads(req.content)["items"]
            if items == [{"id": ids[2], "status": "succeeded"}]:
                calls.append([ids[2]])
                return httpx.Response(200, json={"removed_ids": [ids[2]]})
            self.assertTrue(all(item["status"] == "failed" for item in items))
            calls.append([item["id"] for item in items])
            return httpx.Response(200, json={"removed_ids": [ids[0], "unexpected"]})

        with mock.patch.dict(os.environ, {"TELA_CALLBACK_TOKEN": "test", "TELA_OPERATOR_MCP_URL": "http://tela-control:8080/mcp"}), \
                mock.patch.object(tela_history, "CALLER") as caller, \
                mock.patch("app.delivery.authorize") as auth, \
                httpx.Client(transport=httpx.MockTransport(bridge)) as remote, \
                mock.patch.object(operator_forward, "_client", remote):
            caller.get.return_value = {"user_id": "u", "organization_id": "org"}
            data = self.client.get("/api/dashboard", params={"project_id": "demo"}, headers=self.headers).json()
            self.assertCountEqual(data["cleanable_failed_ids"], [ids[0], ids[3], ids[4]])
            self.assertEqual(data["counts"]["cleanable_failed"], 3)
            payload = {"clean_unknown": False, "clean_failed": True, "failed_ids": ids[:4]}
            result = self.client.post("/api/tasks/cleanup", json=payload, headers=self.headers).json()
            self.assertEqual(result["cleaned_failed_task_ids"], [ids[0]])
            self.assertCountEqual(result["skipped_task_ids"], ids[1:4])
            self.assertEqual(calls, [[ids[0], ids[3]]])
            auth.assert_called_with(self.executor.client, "demo", require_write=True)

            def remove(index):
                return self.client.post("/api/tasks/" + ids[index] + "/delete", json={}, headers=self.headers)

            # A stale client has not confirmed any Tela IDs.
            self.client.post("/api/tasks/cleanup", json={"clean_failed": True}, headers=self.headers)
            self.assertEqual(len(calls), 1)
            self.assertEqual(remove(0).status_code, 200)
            self.assertEqual(remove(1).status_code, 409)
            self.assertEqual(remove(2).status_code, 200)
            self.assertEqual(remove(3).status_code, 409)
            auth.side_effect = PermissionError()
            self.assertNotEqual(remove(4).status_code, 200)
            self.assertEqual(calls, [[ids[0], ids[3]], [ids[0]], [ids[2]], [ids[3]]])
            denied = self.client.post("/api/tasks/cleanup", json=payload, headers=self.headers).json()
            self.assertEqual(denied["cleaned_failed_count"], 0)
            self.assertEqual(len(calls), 4)
            rows[0]["hidden"] = True
            self.assertEqual(remove(0).status_code, 404)
            self.assertEqual(self.client.post("/api/tasks/cleanup", json={**payload, "failed_ids": None},
                                              headers=self.headers).status_code, 400)

    def test_operator_work_menu_writes_and_reloads(self):
        from app import tela_history
        actor = {"user_id": "u", "organization_id": "org"}
        for prefix in ("tela", "vec"):
            tid = prefix + "-20261225040121-0001"
            rec = tela_history._project(dict(
                taskId="tela-20261225040121-0001", projectId="demo", userId="u",
                organizationId="org", appId="tela", tool="tela.render", status="failed",
                params={"prompt": "original"}, createdAt="2026-12-25T04:01:21Z",
                updatedAt="2026-12-25T04:01:28Z"), "org", "demo", "")
            rec.video_task_id = tid
            rec.service = "tela" if prefix == "tela" else "h3"
            path = "/api/tasks/" + tid
            with self.subTest(prefix=prefix), mock.patch("app.dashboard.CALLER") as caller, \
                    mock.patch("app.dashboard.delivery_authorize") as auth, \
                    mock.patch.object(tela_history, "get", return_value=rec), \
                    mock.patch.object(tela_history, "merge", return_value=[rec]):
                caller.get.return_value = actor
                def post(endpoint, **body):
                    return self.client.post(path + "/" + endpoint, json=body, headers=self.headers)
                def listing(include="0"):
                    return self.client.get("/api/dashboard", headers={
                        **self.headers, "X-VF-Include-NSFW": include}).json()["tasks"]
                changed = post("title", title="New title", expected_title_revision=0)
                self.assertEqual(changed.status_code, 200, changed.text)
                self.assertEqual(listing()[0]["title"], "New title")
                self.assertEqual(post("content-rating", action="mark").status_code, 200)
                self.assertEqual(listing(), [])
                self.assertEqual(listing("1")[0]["content_rating"], "nsfw")
                self.assertEqual(post("content-rating", action="clear").status_code, 200)
                self.assertEqual(listing()[0]["content_rating"], "general")
                auth.assert_called_with(self.executor.client, "demo", require_write=True)
                auth.side_effect = PermissionError()
                self.assertEqual(post("title", title="Denied").status_code, 403)
                self.assertEqual(post("content-rating", action="mark").status_code, 403)
                self.assertEqual(listing()[0]["title"], "New title")

    def test_project_title_and_category_search_preserve_id_filter(self):
        self.tasks.create(project_id='demo', idempotency_key='project-label',
                          request={'route': 'h3', 'prompt': 'plain'}, input_digest='label',
                          runtime_task_id='label', status='failed')
        options = [{'id': 'demo', 'title': '最后一块冰', 'category': 'creative_video',
                    'category_label': '创意视频制作', 'label': '创意视频制作 · 最后一块冰'}]
        with mock.patch('app.dashboard.project_options', return_value=options):
            for term in ('最后一块冰', '创意视频制作'):
                result = self.client.get('/api/dashboard', params={'q': term, 'project_id': 'demo'}, headers=self.headers).json()
                self.assertEqual(result['total'], 1)
                self.assertEqual(result['projects'], ['demo'])
                self.assertEqual(result['project_options'], options)
            result = self.client.get('/api/dashboard', params={'q': '最后一块冰', 'project_id': 'other'}, headers=self.headers).json()
            self.assertEqual(result['total'], 0)

    def test_catalog_endpoint_matches_capabilities_and_remains_read_only(self):
        response = self.client.get('/api/model-catalog',headers=self.headers)
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json(),self.executor.capabilities()['catalog'])
        self.assertEqual(response.json()['catalog_notices'], [
            {'channel_id': 'muse', 'media': 'video', 'state': 'website_only'}
        ])
        self.assertNotIn('muse', response.json()['execution'])
        self.assertFalse(any(c['id'] == 'muse' for c in response.json()['channels']))
        self.assertEqual(self.client.get('/api/model-catalog').status_code,401)
        self.assertEqual(self.client.post('/api/model-catalog',headers=self.headers).status_code,405)
        self.assertEqual(self.client.get('/api/dashboard',headers=self.headers).status_code,200)

    def test_fal_catalog_execution_projection_keeps_snapshot_and_fail_closed_states(self):
        models = [{'id': 'h3-ref', 'model_id': 'h3', 'display_name': 'MiniMax H3',
                   'entry_kind': 'model', 'business_type': 'video_generation', 'identity_review': 'pending',
                   'upstream_model_id': 'minimax/h3/reference-to-video'}]
        catalog = {'state': 'ready', 'snapshot_id': 'approved-digest', 'channels': [
            {'id': 'fal', 'display_name': 'fal.ai', 'models': models}], 'groups': [], 'conflicts': []}
        directory = {'schema_version': 1, 'channel_id': 'fal', 'state': 'available', 'version': 'mounted-version',
            'capabilities': [{'capability_id': 'video.generate.reference', 'type': 'video',
                'model_id': 'minimax/h3', 'endpoint_id': 'minimax/h3/reference-to-video',
                'display_name': 'MiniMax H3', 'operation': 'video.generate.reference', 'parameter_schema': {},
                'execution_state': 'adapter_connected_unverified'}]}
        read = lambda channel, *_: copy.deepcopy(directory) if channel == 'fal' else {
            'schema_version': 1, 'channel_id': channel, 'state': 'unavailable', 'capabilities': []}
        registration = {'fal': {'state': 'enabled', 'lease_valid': True, 'capabilities': directory['capabilities']}}
        with (mock.patch.object(self.executor.catalog, 'snapshot', return_value=catalog),
              mock.patch('app.channel_catalog.read_directory', side_effect=read),
              mock.patch('app.channel_registry.ChannelRegistry.snapshot', return_value=registration)):
            with mock.patch.object(self.executor.fal, 'connected', return_value=True):
                response = self.client.get('/api/model-catalog', headers=self.headers)
                self.assertEqual(response.status_code, 200)
                value = response.json()
                self.assertNotEqual(value['snapshot_id'], 'approved-digest')
                self.assertEqual(value['execution']['fal']['video.generate.reference']['state'], 'adapter_connected_unverified')
                self.assertFalse(value['execution']['fal']['video.generate.reference']['can_submit'])
                self.assertNotIn('execution', catalog)
                self.assertEqual(catalog['snapshot_id'], 'approved-digest')
            with mock.patch.object(self.executor.fal, 'connected', return_value=False):
                self.assertEqual(self.executor.catalog_view()['execution']['fal']['video.generate.reference']['state'], 'adapter_disconnected')
            with mock.patch('app.channel_registry.ChannelRegistry.snapshot', return_value={}):
                self.assertEqual(self.executor.catalog_view()['execution']['fal']['video.generate.reference']['state'], 'unavailable')

    def test_mcp_capabilities_exposes_channel_directory_without_enabling_generation(self):
        directory = {'schema_version': 1, 'channel_id': 'fal', 'state': 'available', 'version': 'declared-digest',
            'capabilities': [{'capability_id': 'video.h3max.camera_controls', 'type': 'video',
                'model_id': 'minimax/h3-max', 'endpoint_id': 'minimax/h3-max/camera-controls',
                'display_name': 'MiniMax H3 Max · Camera Controls', 'execution_state': 'catalog_only',
                'operation': 'video.generate.camera_controls', 'parameter_schema': {}}]}
        read = lambda channel, *_: copy.deepcopy(directory) if channel == 'fal' else {
            'schema_version': 1, 'channel_id': channel, 'state': 'unavailable', 'capabilities': []}
        with (mock.patch('app.channel_catalog.read_directory', side_effect=read),
              mock.patch('app.channel_registry.ChannelRegistry.snapshot', return_value={})):
            response = self.client.get('/api/model-catalog', headers=self.headers)
            self.assertEqual(response.status_code, 200)
            value = response.json()
            self.assertEqual(value['channel_capabilities']['fal']['capabilities'], directory['capabilities'])
            self.assertEqual(value['execution']['fal']['video.h3max.camera_controls']['state'], 'catalog_only')
            self.assertFalse(value['execution']['fal']['video.h3max.camera_controls']['can_submit'])
            mcp_capabilities = self.executor.capabilities()
            self.assertEqual(mcp_capabilities['channel_capabilities']['fal']['capabilities'], directory['capabilities'])
            self.assertFalse(any(route['route'] == 'fal' for route in mcp_capabilities['routes']))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.artifacts = ArtifactStore(root)
        self.tasks = TaskStore(root)
        self.calls = []

        def handler(request):
            self.calls.append(request)
            if request.url.path == '/health':
                return httpx.Response(200, json={'status': 'ok'})
            if request.method == 'POST':
                return httpx.Response(200, json={'id': 'private-runtime-id'})
            return httpx.Response(200, json={'status': 'completed'})

        self.executor = VideoExecutor(self.artifacts, self.tasks, httpx.Client(transport=httpx.MockTransport(handler)))
        self.dashboard = Dashboard(self.executor)
        self.env = mock.patch.dict(os.environ, {'VIDEO_MCP_BEARER_TOKEN':'test-only-token'})
        self.env.start()
        from app.server import BearerAuthMiddleware
        from starlette.applications import Starlette
        app = Starlette(routes=self.dashboard.routes())
        app.add_middleware(BearerAuthMiddleware)
        self.client = TestClient(app)
        self.headers = {'Authorization':'Bearer test-only-token'}
        self.image = self.artifacts.create_from_chunks(project_id='demo', operation='test', filename='ref.png',
                                                       media_type='image/png', chunks=[b'reference'])
        self.payload = {'project_id':'demo', 'idempotency_key':'shot/attempt-1', 'route':'h3',
                        'prompt':'Continuous camera motion', 'duration_seconds':5, 'aspect_ratio':'9:16',
                        'references':{'images':[{'artifact_id':self.image.artifact_id, 'purpose':'identity'}]}}

        self.web_payload = copy.deepcopy(self.payload)
        self.web_payload["references"]["images"][0]["artifact_id"] = "vfa1_01980000-0000-7000-8000-000000000011"
        def import_fixture(*args, **kwargs):
            return {"status":"committed", "artifact_id":kwargs["artifact_id"],
                    "artifact":self.image.model_dump(), "sha256":self.image.sha256, "size":self.image.size}
        patcher = mock.patch("app.reference_inputs.import_station", side_effect=import_fixture)
        self.web_import = patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.client.close()
        self.executor.client.close()
        self.env.stop()
        self.temp.cleanup()

    def test_channel_failure_keeps_safe_reason_and_acceptance_in_rest(self):
        from app.channel_errors import ChannelError
        for code in ('authorization_required', 'limits_unavailable', 'account_unavailable'):
            with self.subTest(code=code):
                error = ChannelError(code, source='higgsfield', http_status=503, accepted=False)
                with mock.patch('app.dashboard.titles.create', side_effect=error):
                    response = self.client.post('/api/tasks', json=self.web_payload, headers=self.headers)
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json(), {'error': error.public()})
                self.assertFalse(response.json()['error']['accepted'])
                self.assertEqual(response.headers['cache-control'], 'no-store')

    def test_shell_is_public_but_api_requires_token(self):
        page = self.client.get('/dashboard')
        self.assertEqual(page.status_code, 200)
        self.assertIn('Video MCP', page.text)
        self.assertIn("script-src 'self'", page.headers['content-security-policy'])
        for path in ('/api/dashboard', '/api/tasks/video_task_'+'a'*32):
            self.assertEqual(self.client.get(path).status_code, 401)
        self.assertEqual(self.client.post('/api/tasks', json=self.web_payload).status_code, 401)
        self.assertEqual(self.client.get('/dashboard/frontend/index.html').status_code, 200)
        self.assertEqual(self.client.get('/dashboard/tasks/video_task_example').status_code, 200)
        self.assertEqual(self.client.get('/dashboard/frontend/dashboard.js').status_code, 200)
        self.assertEqual(self.client.get('/dashboard/frontend/studio-embed.js').status_code, 200)
        self.assertEqual(self.client.get('/dashboard/static/studio-embed.js').status_code, 200)
        embed_page = self.client.get('/dashboard?embed=1')
        self.assertEqual(embed_page.status_code, 200)
        self.assertIn('studio-embed.js', embed_page.text)
        self.assertEqual(self.client.get('/dashboard/frontend/server.py').status_code, 404)
        self.assertEqual(self.client.get('/dashboard/').status_code, 200)
        with mock.patch.dict(os.environ, {'VIDEO_MCP_BEARER_TOKEN':''}):
            self.assertEqual(self.client.get('/api/dashboard').status_code, 503)

    def test_reject_workflow_controls_before_binding_references(self):
        from app.execution_fields import LIMITS
        with mock.patch("app.dashboard.bind_dashboard_references") as bind:
            for field in LIMITS:
                params = {"source_video_task_id": "original", field: "hidden"}
                data = dict(self.web_payload, route="jimeng", model="kling_4_5_preview_promote", workflow_params=params)
                response = self.client.post("/api/tasks", json=data, headers=self.headers)
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()["error"], "unsupported_parameter")
                self.assertNotIn("hidden", response.text)
                with self.assertRaisesRegex(ValueError, "unsupported_parameter"):
                    self.executor.jimeng.normalize(model=data["model"], workflow_params=params)
            bind.assert_not_called()

    def test_submit_detail_and_background_status(self):
        response = self.client.post('/api/tasks', json=self.web_payload, headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text)
        task_id = response.json()['video_task_id']
        self.assertNotIn('private-runtime-id', response.text)
        self.dashboard.sync()
        response = self.client.get('/api/tasks/'+task_id, headers=self.headers)
        self.assertEqual(response.json()['status'], 'succeeded')
        self.assertEqual(response.json()['references'][0]['artifact_id'], self.image.artifact_id)
        self.assertNotIn('runtime_task_id', response.text)
        self.assertNotIn(self.executor.runtime_url, response.text)
        snapshot = self.client.get('/api/dashboard', headers=self.headers).json()
        self.assertEqual(snapshot['counts']['succeeded'], 1)
        self.assertEqual(snapshot['services']['h3-sol'], 'not_connected')

    def test_result_updates_do_not_change_completion_time(self):
        record = self.tasks.create(project_id='demo', idempotency_key='timing', request={}, input_digest='x', runtime_task_id='r', status='queued')
        complete = self.tasks.update(record, status='succeeded')
        updated = self.tasks.update(complete, artifact_id=self.image.artifact_id)
        self.assertEqual(complete.completed_at, updated.completed_at)
        self.assertIsNotNone(updated.completed_at)

    def test_order_view_filters_before_pagination(self):
        for i in range(2):
            task = self.tasks.create(project_id='demo', idempotency_key='order-'+str(i),
                              request={'route':'fal', 'prompt':'boat'}, input_digest=str(i),
                              runtime_task_id=str(i), status='failed')
            self.tasks.update(task, runtime_stage='collection_failed')
        seen = set()
        for page in (1, 2):
            data = self.client.post('/api/dashboard/query', json=dict(status='order_failed',
                                    page_size=1, page=page), headers=self.headers).json()
            self.assertEqual(data['total'], 2)
            row, = data['tasks']
            self.assertEqual(row['order']['collection'], 'failed')
            self.assertEqual(row['order_summary']['recovery_count'], 1)
            seen.add(row['task_id'])
        self.assertEqual(len(seen), 2)
        self.assertEqual(self.client.get('/api/dashboard?status=order_mismatch',
                                         headers=self.headers).json()['total'], 0)

    def test_filter_pagination_and_safe_untrusted_prompt(self):
        for i in range(27):
            self.tasks.create(project_id='demo' if i < 26 else 'other', idempotency_key=str(i),
                              request={'prompt':'<script>alert(1)</script>', 'service':'h3'}, input_digest=str(i),
                              runtime_task_id=str(i), status='queued')
        data = self.client.get('/api/dashboard?project_id=demo&page=2&page_size=24&q=script', headers=self.headers).json()
        self.assertEqual(data['total'], 26)
        self.assertEqual(len(data['tasks']), 2)
        self.assertEqual(data['counts']['queued'], 26)
        self.assertEqual(self.client.get('/api/dashboard?service=h3-sol', headers=self.headers).json()['total'], 0)
        self.assertEqual(self.client.get('/api/dashboard?page=bad', headers=self.headers).status_code, 400)

    def test_channel_project_search_counts_and_pagination(self):
        for i, route in enumerate(('h3', 'h3-sol', 'h3-vdn', 'h3-singularity', 'fal', 'higgsfield', 'grok')):
            self.tasks.create(project_id='demo', idempotency_key=f'channel-{i}',
                              request={'route': route, 'prompt': 'needle'}, input_digest=str(i),
                              runtime_task_id=str(i), status='queued' if i == 0 else 'failed')
        self.tasks.create(project_id='other', idempotency_key='other', request={'route': 'h3', 'prompt': 'needle'},
                          input_digest='other', runtime_task_id='other', status='queued')
        with mock.patch.object(self.executor.fal, 'authorize_record'), \
             mock.patch.object(self.executor.higgsfield, 'authorize_record'):
            data = self.client.get('/api/dashboard?channel=local&project_id=demo&q=needle&status=failed&page=2&page_size=2', headers=self.headers).json()
            self.assertEqual(data['total'], 3)
            self.assertEqual(len(data['tasks']), 1)
            self.assertEqual(data['counts']['queued'], 1)
            self.assertEqual(data['counts']['failed'], 3)
            self.assertEqual({c['id'] for c in data['channels']}, {'local', 'fal', 'higgsfield', 'grok'})
            self.assertEqual(data['projects'], ['demo', 'other'])
            for channel in ('fal', 'higgsfield', 'grok'):
                result = self.client.get(f'/api/dashboard?channel={channel}&project_id=demo', headers=self.headers).json()
                self.assertEqual(result['total'], 1)
                self.assertEqual(result['tasks'][0]['presentation']['channel_id'], channel)
            result = self.client.get('/api/dashboard?channel=local&service=fal', headers=self.headers).json()
            self.assertEqual(result['total'], 0)
            result = self.client.get('/api/dashboard?channel=unknown', headers=self.headers).json()
            self.assertEqual(result['total'], 0)
        with mock.patch.object(self.executor.fal, 'authorize_record', side_effect=PermissionError), \
             mock.patch.object(self.executor.higgsfield, 'authorize_record', side_effect=PermissionError):
            result = self.client.get('/api/dashboard?channel=fal', headers=self.headers).json()
            self.assertEqual(result['total'], 0)
            self.assertNotIn('fal', {c['id'] for c in result['channels']})
            self.assertNotIn('higgsfield', {c['id'] for c in result['channels']})

    def test_sol_rejected_without_fallback_and_inputs_are_strict(self):
        self.assertEqual(self.client.post('/api/tasks', json={**self.web_payload,'route':'h3-sol'}, headers=self.headers).status_code, 409)
        self.assertEqual(len(self.calls), 0)
        for change in ({'duration_seconds':True}, {'duration_seconds':16}, {'seed':42}, {'aspect_ratio':'16:9'}, {'references':{'images':[]}}):
            self.assertEqual(self.client.post('/api/tasks', json={**self.web_payload,**change}, headers=self.headers).status_code, 400)
        self.assertEqual(self.client.post('/api/tasks', content=b'x'*65537, headers=self.headers).status_code, 413)

    def test_retired_url_import_and_invalid_references_never_dispatch(self):
        with mock.patch.object(self.executor, "import_asset") as old:
            for prefix in ("", "/video"):
                response = self.client.post(prefix+"/api/artifacts/import", content=b"x"*70000, headers=self.headers)
                self.assertEqual(response.status_code, 410)
                self.assertEqual(response.json()["code"], "ARTIFACT_ID_REQUIRED")
                for invalid in (self.image.artifact_id, "https://example.invalid", "vfa1_bad"):
                    bad = copy.deepcopy(self.web_payload)
                    bad["references"]["images"].append({"artifact_id":invalid,"purpose":"identity"})
                    response = self.client.post(prefix+"/api/tasks", json=bad, headers=self.headers)
                    self.assertEqual(response.status_code, 400)
            old.assert_not_called()
            self.web_import.assert_not_called()
            self.assertFalse(self.calls)

    def test_duplicate_concurrent_submissions_only_call_runtime_once(self):
        kwargs = dict(self.payload)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: self.executor.generate(model='minimax-h3-ref2va', **kwargs), range(2)))
        self.assertEqual(results[0].video_task_id, results[1].video_task_id)
        self.assertEqual(len(self.calls), 1)

    def test_uncertain_submission_persists_and_is_not_retried(self):
        def fail(request):
            raise httpx.ReadTimeout('private request payload')
        self.executor.client = httpx.Client(transport=httpx.MockTransport(fail))
        first = self.client.post('/api/tasks', json=self.web_payload, headers=self.headers)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json()["status"], "failed")
        self.assertEqual(first.json()["error"]["code"], "submission_unconfirmed")
        self.assertNotIn('private', first.text)
        second = self.client.post('/api/tasks', json=self.web_payload, headers=self.headers)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(second.json()['error']['code'], 'submission_unconfirmed')
        self.assertEqual(first.json()['video_task_id'], second.json()['video_task_id'])

    def test_recover_interrupted_submission_and_reject_result_before_success(self):
        record = self.tasks.create(project_id='demo', idempotency_key='interrupted', request={}, input_digest='x', runtime_task_id='', status='queued')
        self.dashboard.recover_incomplete_submissions()
        self.assertEqual(self.tasks.get(record.video_task_id).status, 'failed')
        self.assertEqual(self.client.post('/api/tasks/'+record.video_task_id+'/result', headers=self.headers).status_code, 502)

    def test_lifespan_runs_without_affecting_mcp_route(self):
        from app import server
        async def poll_once():
            await asyncio.sleep(3600)
        with mock.patch.object(server, 'dashboard', self.dashboard), mock.patch.object(self.dashboard, 'poll', poll_once), \
             mock.patch.object(server, 'artifacts', self.artifacts), mock.patch.object(server, 'tasks', self.tasks), \
             mock.patch.object(server, 'executor', self.executor), \
             mock.patch.object(self.executor.delivery, 'sync', return_value=None), \
             mock.patch.object(server.registry, 'start', new_callable=mock.AsyncMock), \
             mock.patch.object(server.registry, 'stop', new_callable=mock.AsyncMock):
            with TestClient(server.app) as client:
                self.assertEqual(client.get('/health').status_code, 200)
                response = client.post('/mcp', headers={**self.headers, 'Host':'localhost:8000', 'Accept':'application/json, text/event-stream'},
                                       json={'jsonrpc':'2.0','id':1,'method':'initialize','params':{'protocolVersion':'2025-03-26','capabilities':{},'clientInfo':{'name':'test','version':'1'}}})
                self.assertEqual(response.status_code, 200, response.text)

    def test_mcp_submission_failure_returns_task_id_and_safe_error(self):
        from app import server
        def fail(request):
            raise httpx.ConnectError("private-secret")
        self.executor.client = httpx.Client(transport=httpx.MockTransport(fail))
        with mock.patch.object(server, "executor", self.executor):
            result = server.video_generate(model="minimax-h3-ref2va", **self.payload)
        data = result.model_dump(by_alias=True)["structuredContent"]
        self.assertEqual(data["status"], "failed")
        self.assertEqual(data["error"]["code"], "runtime_unavailable")
        self.assertEqual(self.tasks.get(data["video_task_id"]).error, data["error"])
        self.assertNotIn("private-secret", str(data))

    def test_thumbnail_extracts_only_from_succeeded_result_videos_with_cache_and_safe_errors(self):
        import subprocess
        video_art = self.artifacts.create_from_chunks(
            project_id="demo", operation="test", filename="result.mp4",
            media_type="video/mp4", chunks=[b"fake-mp4-content"],
        )
        local_task = self.tasks.create(
            project_id="demo", idempotency_key="thumb-local",
            request={"route": "h3-singularity", "prompt": "local video",
                     "references": {"images": [{"artifact_id": self.image.artifact_id, "purpose": "identity"}]}},
            input_digest="thumb-local", runtime_task_id="rt-local", status="succeeded",
        )
        self.tasks.update(local_task, artifact_id=video_art.artifact_id)

        fal_task = self.tasks.create(
            project_id="demo", idempotency_key="thumb-fal",
            request={"route": "fal", "prompt": "fal video"},
            input_digest="thumb-fal", runtime_task_id="rt-fal", status="succeeded",
        )
        self.tasks.update(fal_task, delivery={"final_artifact_id": video_art.artifact_id})

        hf_file = Path(self.temp.name) / "hf_result.mp4"
        hf_file.write_bytes(b"fake-hf-mp4")
        hf_task = self.tasks.create(
            project_id="demo", idempotency_key="thumb-hf",
            request={"route": "higgsfield", "prompt": "hf video"},
            input_digest="thumb-hf", runtime_task_id="rt-hf", status="succeeded",
        )
        self.tasks.update(hf_task, media={"sha256": "b" * 64, "size": hf_file.stat().st_size, "width": 720, "height": 1280, "frame_rate": 24})

        # Queued/failed tasks with input reference images must NEVER impersonate result thumbnails.
        queued_with_ref = self.tasks.create(
            project_id="demo", idempotency_key="thumb-queued-ref",
            request={"route": "h3", "prompt": "queued",
                     "references": {"images": [{"artifact_id": self.image.artifact_id, "purpose": "identity"}]}},
            input_digest="thumb-q", runtime_task_id="rt-q", status="queued",
        )
        failed_with_ref = self.tasks.create(
            project_id="demo", idempotency_key="thumb-failed-ref",
            request={"route": "h3", "prompt": "failed",
                     "references": {"images": [{"artifact_id": self.image.artifact_id, "purpose": "identity"}]}},
            input_digest="thumb-f", runtime_task_id="rt-f", status="failed",
        )
        non_video_result = self.tasks.create(
            project_id="demo", idempotency_key="thumb-image-art",
            request={"route": "h3", "prompt": "wrong media"},
            input_digest="thumb-img", runtime_task_id="rt-img", status="succeeded",
        )
        self.tasks.update(non_video_result, artifact_id=self.image.artifact_id)

        ffmpeg_calls = []
        def fake_ffmpeg(cmd, **kwargs):
            ffmpeg_calls.append(cmd)
            Path(cmd[-1]).write_bytes(b"\xff\xd8\xff\xe0JFIF-test-frame")
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        with mock.patch("app.dashboard.subprocess.run", side_effect=fake_ffmpeg), \
             mock.patch.object(self.executor.fal, "authorize_record"), \
             mock.patch.object(self.executor.higgsfield, "authorize_record"), \
             mock.patch.object(self.executor.higgsfield, "verified_version") as version, \
             mock.patch.object(self.executor.higgsfield, "content_path", return_value=hf_file):
            for tid in (queued_with_ref.video_task_id, failed_with_ref.video_task_id, non_video_result.video_task_id):
                res = self.client.get(f"/api/tasks/{tid}/thumbnail", headers=self.headers)
                self.assertEqual(res.status_code, 404)
                self.assertEqual(res.json(), {"error": "preview_unavailable"})
            self.assertEqual(len(ffmpeg_calls), 0)

            res_local = self.client.get(f"/api/tasks/{local_task.video_task_id}/thumbnail", headers=self.headers)
            self.assertEqual(res_local.status_code, 200)
            self.assertEqual(res_local.headers["content-type"], "image/jpeg")
            self.assertEqual(res_local.headers["cache-control"], "private, max-age=2592000, immutable")
            self.assertEqual(res_local.headers["etag"], f'"{video_art.sha256}-v1"')
            self.assertTrue(res_local.content.startswith(b"\xff\xd8"))
            self.assertEqual(len(ffmpeg_calls), 1)

            # Second request and fal task sharing same video digest hit disk cache without re-running ffmpeg.
            res_local_cached = self.client.get(f"/api/tasks/{local_task.video_task_id}/thumbnail", headers=self.headers)
            res_fal = self.client.get(f"/api/tasks/{fal_task.video_task_id}/thumbnail", headers=self.headers)
            self.assertEqual(res_local_cached.status_code, 200)
            self.assertEqual(res_fal.status_code, 200)
            self.assertEqual(len(ffmpeg_calls), 1)

            # Conditional request with matching ETag returns 304 Not Modified without running ffmpeg.
            res_304 = self.client.get(
                f"/api/tasks/{local_task.video_task_id}/thumbnail",
                headers={**self.headers, "If-None-Match": res_local.headers["etag"]},
            )
            self.assertEqual(res_304.status_code, 304)
            self.assertEqual(res_304.headers["etag"], res_local.headers["etag"])
            self.assertEqual(len(ffmpeg_calls), 1)

            # Lock-free fast path: holding result_lock or another digest's lock does not block cached thumbnail hit.
            with self.dashboard.result_lock, self.dashboard._get_thumb_lock("other-digest"):
                res_lockfree = self.client.get(f"/api/tasks/{local_task.video_task_id}/thumbnail", headers=self.headers)
                self.assertEqual(res_lockfree.status_code, 200)
                self.assertTrue(res_lockfree.content.startswith(b"\xff\xd8"))

            with mock.patch.object(self.executor.higgsfield, "content_path", side_effect=PermissionError("revoked")):
                self.assertEqual(self.client.get(f"/api/tasks/{hf_task.video_task_id}/thumbnail",
                                                 headers=self.headers).status_code, 403)
            res_hf = self.client.get(f"/api/tasks/{hf_task.video_task_id}/thumbnail", headers=self.headers)
            self.assertEqual(res_hf.status_code, 200)
            self.assertTrue(res_hf.content.startswith(b"\xff\xd8"))
            self.assertIn("no-store", res_hf.headers["cache-control"])
            version.side_effect = PermissionError("revoked")
            self.assertEqual(self.client.get(f"/api/tasks/{hf_task.video_task_id}/thumbnail",
                                             headers=self.headers).status_code, 403)
            self.assertEqual(len(ffmpeg_calls), 2)

        # Permission denied must return 403 and never leak file paths or existence.
        with mock.patch.object(self.executor.fal, "authorize_record", side_effect=PermissionError("org mismatch")):
            denied = self.client.get(f"/api/tasks/{fal_task.video_task_id}/thumbnail", headers=self.headers)
            self.assertEqual(denied.status_code, 403)
            self.assertEqual(denied.json(), {"error": "permission_denied"})

        # Extraction failure on corrupt file returns 422 without leaking paths or stderr.
        corrupt_art = self.artifacts.create_from_chunks(
            project_id="demo", operation="test", filename="corrupt.mp4",
            media_type="video/mp4", chunks=[b"corrupt-mp4-bytes"],
        )
        corrupt_task = self.tasks.create(
            project_id="demo", idempotency_key="thumb-corrupt",
            request={"route": "h3-singularity", "prompt": "corrupt"},
            input_digest="thumb-c", runtime_task_id="rt-c", status="succeeded",
        )
        self.tasks.update(corrupt_task, artifact_id=corrupt_art.artifact_id)
        with mock.patch("app.dashboard.subprocess.run", side_effect=subprocess.CalledProcessError(1, ["ffmpeg"], stderr=b"/secret/path/corrupt.mp4")):
            failed_extract = self.client.get(f"/api/tasks/{corrupt_task.video_task_id}/thumbnail", headers=self.headers)
            self.assertEqual(failed_extract.status_code, 422)
            self.assertEqual(failed_extract.json(), {"error": "preview_extraction_failed"})
            self.assertNotIn("secret", failed_extract.text)

    def test_default_h3_alias_resolves_to_active_fasth3_runtime_route(self):
        captured: dict[str, object] = {}

        def fake_create(executor_obj, **kwargs):
            captured.update(kwargs)
            record = self.tasks.create(
                project_id=kwargs["project_id"],
                idempotency_key=kwargs["idempotency_key"],
                request={"route": kwargs["route"], "prompt": kwargs["prompt"]},
                input_digest="alias-digest",
                runtime_task_id="rt-fasth3-alias",
                status="queued",
            )
            return record, {"title": "Alias Task", "title_source": "fallback", "title_revision": 0, "title_updated_at": None}

        with mock.patch.object(self.executor, "runtime_route", "h3-fasth3"), \
             mock.patch.object(self.executor, "runtime_routes", {"h3-fasth3": {"url": "http://fasth3", "requires_token": True}}), \
             mock.patch.object(self.executor, "fasth3_token", "tok-fasth3"), \
             mock.patch("app.dashboard.titles.create", side_effect=fake_create):
            res = self.client.post(
                "/api/tasks",
                headers=self.headers,
                json={
                    "project_id": "demo",
                    "idempotency_key": "alias-h3-postprocess",
                    "route": "h3",
                    "model": "minimax-h3-ref2va",
                    "prompt": "test alias",
                    "duration_seconds": 5,
                    "aspect_ratio": "16:9",
                    "postprocess": {
                        "regenerate_2k": {"profile": "open_h3_2k_ic", "grid_mode": "budget_1440p"},
                        "interpolate": {"profile": "rife_2x"},
                    },
                    "references": self.web_payload["references"],
                },
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(captured["route"], "h3-fasth3")
        self.assertEqual(
            captured["postprocess"],
            {
                "regenerate_2k": {"profile": "open_h3_2k_ic", "grid_mode": "budget_1440p"},
                "interpolate": {"profile": "rife_2x"},
            },
        )

    def test_cleanup_unknown_timeout_and_failed_tasks(self):
        from datetime import UTC, datetime, timedelta
        from app.tasks import TaskNotFound

        stuck = self.tasks.update(
            self.tasks.create(
                project_id="demo", idempotency_key="cleanup-stuck", request={"prompt": "stuck"},
                input_digest="d1", runtime_task_id="rt1", status="running",
            ),
            runtime_stage="submission_unknown",
        )
        recoverable = self.tasks.update(
            self.tasks.create(
                project_id="demo", idempotency_key="cleanup-recover", request={"prompt": "recover"},
                input_digest="d2", runtime_task_id="rt2", status="running",
            ),
            runtime_stage="submission_unknown",
        )
        timed_out = self.tasks.update(
            self.tasks.create(
                project_id="demo", idempotency_key="cleanup-timeout", request={"prompt": "timeout"},
                input_digest="d3", runtime_task_id="rt3", status="running",
            ),
            runtime_stage="running",
        )
        old_ts = (datetime.now(UTC) - timedelta(hours=3)).isoformat()
        # Re-stamp updated_at directly on disk since update() refreshes updated_at to now.
        path = self.tasks.root / f"{timed_out.video_task_id}.json"
        import json as _json
        raw = _json.loads(path.read_text(encoding="utf-8"))
        raw["created_at"] = old_ts
        raw["updated_at"] = old_ts
        path.write_text(_json.dumps(raw), encoding="utf-8")

        healthy = self.tasks.update(
            self.tasks.create(
                project_id="demo", idempotency_key="cleanup-healthy", request={"prompt": "healthy"},
                input_digest="d4", runtime_task_id="rt4", status="running",
            ),
            runtime_stage="running",
        )
        failed = self.tasks.create(
            project_id="demo", idempotency_key="cleanup-failed", request={"prompt": "failed"},
            input_digest="d5", runtime_task_id="rt5", status="failed",
        )
        succeeded = self.tasks.create(
            project_id="demo", idempotency_key="cleanup-ok", request={"prompt": "ok"},
            input_digest="d6", runtime_task_id="rt6", status="succeeded",
        )

        snap = self.client.get("/api/dashboard?status=unknown", headers=self.headers).json()
        self.assertEqual(snap["counts"]["unknown"], 3)
        self.assertEqual(snap["counts"]["failed"], 1)
        self.assertEqual({t["video_task_id"] for t in snap["tasks"]}, {stuck.video_task_id, recoverable.video_task_id, timed_out.video_task_id})

        def fake_status(task_id):
            rec = self.tasks.get(task_id)
            if task_id == recoverable.video_task_id:
                return self.tasks.update(rec, status="succeeded", runtime_stage="completed")
            return rec

        with mock.patch.object(self.executor, "status", side_effect=fake_status):
            res = self.client.post(
                "/api/tasks/_cleanup/delete",
                headers=self.headers,
                json={"clean_unknown": True, "clean_failed": True},
            )
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["recovered_task_ids"], [recoverable.video_task_id])
        self.assertEqual(set(body["cleaned_unknown_task_ids"]), {stuck.video_task_id, timed_out.video_task_id})
        self.assertEqual(body["cleaned_failed_task_ids"], [failed.video_task_id])

        # Recovered, healthy running, and succeeded tasks remain; stuck, timed_out, failed are removed.
        self.assertEqual(self.tasks.get(recoverable.video_task_id).status, "succeeded")
        self.assertEqual(self.tasks.get(healthy.video_task_id).status, "running")
        self.assertEqual(self.tasks.get(succeeded.video_task_id).status, "succeeded")
        for deleted_id in (stuck.video_task_id, timed_out.video_task_id, failed.video_task_id):
            with self.assertRaises(TaskNotFound):
                self.tasks.get(deleted_id)

    def test_cleanup_rejects_empty_selection(self):
        res = self.client.post(
            "/api/tasks/cleanup",
            headers=self.headers,
            json={"clean_unknown": False, "clean_failed": False},
        )
        self.assertEqual(res.status_code, 400)
        self.assertEqual(res.json()["error"], "empty_cleanup_selection")

    def test_cleanup_failed_deletes_pure_order_failures_and_retains_recoverable_orders(self):
        from app.tasks import TaskNotFound
        pure_failed_order = self.tasks.update(
            self.tasks.create(
                project_id="demo",
                idempotency_key="hf-pure-fail",
                request={"prompt": "pure fail", "route": "higgsfield"},
                input_digest="hf1",
                runtime_task_id="11111111-1111-1111-1111-111111111111",
                status="failed",
                error={"code": "upstream_failed", "message": "generation failed"},
            ),
            runtime_stage="failed",
        )
        legacy_pure_failed = self.tasks.create(
            project_id="demo",
            idempotency_key="hf-legacy-fail",
            request={"prompt": "legacy fail", "route": "higgsfield"},
            input_digest="hf2",
            runtime_task_id="22222222-2222-2222-2222-222222222222",
            status="failed",
        )
        legacy_pure_failed = self.tasks.update(legacy_pure_failed, order_id=None)

        collection_failed = self.tasks.update(
            self.tasks.create(
                project_id="demo",
                idempotency_key="hf-collect-fail",
                request={"prompt": "collect fail", "route": "higgsfield"},
                input_digest="hf3",
                runtime_task_id="33333333-3333-3333-3333-333333333333",
                status="failed",
            ),
            runtime_stage="collection_failed",
        )
        mismatch_retained = self.tasks.update(
            self.tasks.create(
                project_id="demo",
                idempotency_key="hf-mismatch",
                request={"prompt": "mismatch", "route": "higgsfield"},
                input_digest="hf4",
                runtime_task_id="44444444-4444-4444-4444-444444444444",
                status="failed",
                provider_state={"content_ref": {"version_id": "ver_1"}},
            ),
            runtime_stage="original_only",
            media={"validation": "mismatch", "integrity": "passed"},
        )
        completed_generation = self.tasks.create(
            project_id="demo",
            idempotency_key="hf-gen-completed",
            request={"prompt": "gen completed", "route": "higgsfield"},
            input_digest="hf5",
            runtime_task_id="55555555-5555-5555-5555-555555555555",
            status="failed",
            provider_state={"channel_lifecycle": {"generation": "completed"}},
        )

        with mock.patch.object(self.executor.higgsfield, "authorize_record"):
            snap = self.client.get("/api/dashboard", headers=self.headers).json()
            self.assertEqual(snap["counts"]["failed"], 5)
            self.assertEqual(snap["counts"]["cleanable_failed"], 2)
            by_id = {item["video_task_id"]: item for item in snap["tasks"]}
            self.assertEqual(by_id[mismatch_retained.video_task_id]["order"]["delivery"], "original_only")
            self.assertEqual(by_id[mismatch_retained.video_task_id]["order"]["collection"], "stored")

            res = self.client.post(
                "/api/tasks/cleanup",
                headers=self.headers,
                json={"clean_unknown": False, "clean_failed": True},
            )
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertTrue(body["ok"])
        self.assertEqual(
            set(body["cleaned_failed_task_ids"]),
            {pure_failed_order.video_task_id, legacy_pure_failed.video_task_id},
        )
        self.assertEqual(body["cleaned_failed_count"], 2)
        self.assertEqual(
            set(body["retained_order_task_ids"]),
            {
                collection_failed.video_task_id,
                mismatch_retained.video_task_id,
                completed_generation.video_task_id,
            },
        )
        self.assertEqual(body["retained_order_count"], 3)
        self.assertEqual(body["skipped_count"], 3)

        for deleted_id in (pure_failed_order.video_task_id, legacy_pure_failed.video_task_id):
            with self.assertRaises(TaskNotFound):
                self.tasks.get(deleted_id)
        for retained_id in (
            collection_failed.video_task_id,
            mismatch_retained.video_task_id,
            completed_generation.video_task_id,
        ):
            self.assertEqual(self.tasks.get(retained_id).status, "failed")

    def test_cleanup_unknown_deletes_stuck_order_without_media_and_retains_completed_order(self):
        from datetime import UTC, datetime, timedelta
        from app.tasks import TaskConflict, TaskNotFound
        import json as _json

        stuck_order = self.tasks.update(
            self.tasks.create(
                project_id="demo",
                idempotency_key="hf-stuck-submission-unknown",
                request={"prompt": "stuck order", "route": "higgsfield"},
                input_digest="hfu1",
                runtime_task_id="66666666-6666-6666-6666-666666666666",
                status="running",
            ),
            runtime_stage="submission_unknown",
        )
        timed_out_order = self.tasks.update(
            self.tasks.create(
                project_id="demo",
                idempotency_key="hf-timed-out-order",
                request={"prompt": "timed out order", "route": "higgsfield"},
                input_digest="hfu2",
                runtime_task_id="77777777-7777-7777-7777-777777777777",
                status="running",
            ),
            runtime_stage="running",
        )
        old_ts = (datetime.now(UTC) - timedelta(hours=3)).isoformat()
        path = self.tasks.root / f"{timed_out_order.video_task_id}.json"
        raw = _json.loads(path.read_text(encoding="utf-8"))
        raw["created_at"] = old_ts
        raw["updated_at"] = old_ts
        path.write_text(_json.dumps(raw), encoding="utf-8")

        recoverable_unknown_order = self.tasks.update(
            self.tasks.create(
                project_id="demo",
                idempotency_key="hf-recoverable-unknown",
                request={"prompt": "recoverable unknown", "route": "higgsfield"},
                input_digest="hfu3",
                runtime_task_id="88888888-8888-8888-8888-888888888888",
                status="running",
                provider_state={"channel_lifecycle": {"generation": "completed"}},
            ),
            runtime_stage="collect_retry",
        )
        active_healthy_order = self.tasks.update(
            self.tasks.create(
                project_id="demo",
                idempotency_key="hf-active-healthy",
                request={"prompt": "healthy active order", "route": "higgsfield"},
                input_digest="hfu4",
                runtime_task_id="99999999-9999-9999-9999-999999999999",
                status="running",
            ),
            runtime_stage="running",
        )
        cancelled_order = self.tasks.create(
            project_id="demo",
            idempotency_key="hf-cancelled-order",
            request={"prompt": "cancelled order", "route": "higgsfield"},
            input_digest="hfu5",
            runtime_task_id="aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
            status="cancelled",
        )

        # Direct delete still protects active running orders.
        with self.assertRaises(TaskConflict):
            self.tasks.delete_task(active_healthy_order.video_task_id)

        with mock.patch.object(self.executor.higgsfield, "authorize_record"), \
             mock.patch.object(self.executor, "status", side_effect=lambda tid: self.tasks.get(tid)):
            res = self.client.post(
                "/api/tasks/cleanup",
                headers=self.headers,
                json={"clean_unknown": True, "clean_failed": False, "clean_cancelled": True},
            )
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertEqual(
            set(body["cleaned_unknown_task_ids"]),
            {stuck_order.video_task_id, timed_out_order.video_task_id},
        )
        self.assertEqual(body["cleaned_cancelled_task_ids"], [cancelled_order.video_task_id])
        self.assertEqual(body["retained_order_task_ids"], [recoverable_unknown_order.video_task_id])
        for deleted_id in (stuck_order.video_task_id, timed_out_order.video_task_id, cancelled_order.video_task_id):
            with self.assertRaises(TaskNotFound):
                self.tasks.get(deleted_id)
        self.assertEqual(self.tasks.get(recoverable_unknown_order.video_task_id).status, "running")
        self.assertEqual(self.tasks.get(active_healthy_order.video_task_id).status, "running")

    def test_cleanup_and_delete_include_h3_history_records(self):
        from datetime import UTC, datetime, timedelta
        from app import h3_history, operator_forward
        from app.tasks import TaskRecord

        old_ts = (datetime.now(UTC) - timedelta(hours=3)).isoformat()
        vec_failed = TaskRecord(
            video_task_id="vec-20261221210310-0001",
            runtime_task_id="vec-20261221210310-0001",
            project_id="demo",
            service="h3-fasth3",
            runtime_route="h3-fasth3",
            request={"prompt": "h3 fail", "route": "h3-fasth3"},
            authority={"organization_id": "org", "user_id": "user"},
            idempotency_key="",
            input_digest="h3d1",
            status="failed",
            runtime_stage="failed",
            created_at=old_ts,
            updated_at=old_ts,
        )
        vec_stuck = TaskRecord(
            video_task_id="vec-20261221210310-0002",
            runtime_task_id="vec-20261221210310-0002",
            project_id="demo",
            service="h3-fasth3",
            runtime_route="h3-fasth3",
            request={"prompt": "h3 stuck", "route": "h3-fasth3"},
            authority={"organization_id": "org", "user_id": "user"},
            idempotency_key="",
            input_digest="h3d2",
            status="running",
            runtime_stage="running",
            created_at=old_ts,
            updated_at=old_ts,
        )
        vec_recover = TaskRecord(
            video_task_id="vec-20261221210310-0003",
            runtime_task_id="vec-20261221210310-0003",
            project_id="demo",
            service="h3-fasth3",
            runtime_route="h3-fasth3",
            request={"prompt": "h3 recover", "route": "h3-fasth3"},
            authority={"organization_id": "org", "user_id": "user"},
            idempotency_key="",
            input_digest="h3d3",
            status="running",
            runtime_stage="running",
            created_at=old_ts,
            updated_at=old_ts,
        )

        removed_calls: list[list[tuple[str, str]]] = []

        def fake_remove(items, project=""):
            removed_calls.append(list(items))
            return {tid for tid, _ in items}

        def fake_op_status(task_id, *, project_id="", action="status"):
            if task_id == vec_recover.video_task_id:
                return {"status": "succeeded"}
            if action == "cancel":
                return {"status": "cancelled"}
            return {"status": "running"}

        with mock.patch.object(h3_history, "records", return_value=[vec_failed, vec_stuck, vec_recover]), \
             mock.patch.object(h3_history, "remove", side_effect=fake_remove), \
             mock.patch.object(operator_forward, "status", side_effect=fake_op_status):
            res = self.client.post(
                "/api/tasks/cleanup",
                headers=self.headers,
                json={"clean_unknown": True, "clean_failed": True},
            )
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertEqual(body["recovered_task_ids"], [vec_recover.video_task_id])
        self.assertEqual(body["cleaned_unknown_task_ids"], [vec_stuck.video_task_id])
        self.assertEqual(body["cleaned_failed_task_ids"], [vec_failed.video_task_id])
        self.assertIn([(vec_stuck.video_task_id, "cancelled")], removed_calls)
        self.assertIn([(vec_failed.video_task_id, "failed")], removed_calls)

        with mock.patch.object(h3_history, "records", return_value=[vec_failed]), \
             mock.patch.object(h3_history, "remove", side_effect=fake_remove):
            del_res = self.client.post(
                f"/api/tasks/{vec_failed.video_task_id}/delete",
                headers=self.headers,
                json={},
            )
        self.assertEqual(del_res.status_code, 200, del_res.text)
        self.assertEqual(del_res.json()["video_task_id"], vec_failed.video_task_id)




