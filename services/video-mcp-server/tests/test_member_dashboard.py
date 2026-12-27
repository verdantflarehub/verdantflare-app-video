from datetime import UTC, datetime, timedelta
import json
import unittest
from unittest.mock import patch

import httpx
from starlette.applications import Starlette
from starlette.testclient import TestClient

import test_higgsfield as fixture
from app.dashboard import Dashboard
from app.channel_errors import ChannelError
from app.member_dashboard import MemberDashboard
from app.delivery import CALLER


class MemberDashboardTest(unittest.TestCase):
    def setUp(self):
        fixture.HiggsfieldTest.setUp(self)
        self.member = MemberDashboard(Dashboard(self.executor))
        self.http = TestClient(Starlette(routes=self.member.routes()))
        self.price = 2
        self.body = {'project_id':fixture.PROJECT,'idempotency_key':'member/one',
                     'title':'测试视频','model':'grok_video_v15_lite','route':'higgsfield',
                     'prompt':'paper boat','duration_seconds':2,'aspect_ratio':'16:9',
                     'resolution':'480p','references':{'images':[],'videos':[],'audios':[]}}

    def tearDown(self):
        self.http.close()
        fixture.HiggsfieldTest.tearDown(self)

    def respond(self, request):
        if request.url.path == '/v1/budget':
            import json
            body = json.loads(request.content)
            row = dict(model_id="grok_video_v15_lite", operation="video.generate", unit="credits")
            if body["action"] == "list":
                return httpx.Response(200, json=dict(source="higgsfield", models=[dict(row, mode=["text_to_video"],
                    resolution=["480p"], aspect_ratio=["16:9"], duration_seconds=[2], first_frame=[False], last_frame=[False])]))
            return httpx.Response(200, json=dict(row, source="higgsfield", count=1, status="estimated",
                                                amount=str(self.price), reason=None))
        return fixture.HiggsfieldTest.respond(self, request)

    def post(self, path, body=None):
        return self.http.post('/api/higgsfield/'+path, json=self.body if body is None else body)

    def test_member_receipt_only_reads_verified_final_slot(self):
        from app.artifact_output import source, uuid7
        self.post('preflight')
        task = self.post('tasks').json()['video_task_id']
        url = '/api/higgsfield/tasks/' + task
        record = self.executor.tasks.get(task)
        fixed = 'vfa1_' + uuid7()
        with patch.object(self.executor.higgsfield, 'status', side_effect=AssertionError), \
             patch.object(self.executor.higgsfield, 'content_path', side_effect=AssertionError), \
             patch.object(self.executor.higgsfield, 'verified_version', return_value=fixed) as verify:
            self.assertEqual(self.http.get(url+'/receipt').status_code, 409)
            verify.assert_not_called()
            media = dict(size=7, sha256='a'*64)
            record = self.executor.tasks.update(record, status='succeeded', media=media, artifact_id='art_' + 'b'*32,
                provider_state={'content_ref': {'version_id': fixed[5:]}})
            response = self.http.get(url+'/receipt')
            self.assertEqual(response.json(), dict(task_id=task, project_id=fixture.PROJECT,
                artifact_id=fixed, **media, source=source(record)))
            verify.assert_called_once()
            self.assertEqual(self.http.get(url+'/content').status_code, 410)
            with TestClient(Starlette(routes=self.member.dashboard.routes())) as admin:
                for prefix in ('/api/tasks/', '/video/api/tasks/'):
                    self.assertEqual(admin.get(prefix+task+'/receipt').json(), response.json())
                    self.assertEqual(admin.get(prefix+task+'/content').status_code, 410)
                    self.assertEqual(admin.get(prefix+task+'/video-chunk/0').status_code, 410)
                    detail = admin.get(prefix+task)
                    self.assertEqual(detail.json()["artifact_id"], fixed)
                    for field in ("download_path", "content_ref", "version_id"):
                        self.assertNotIn(field, detail.text)
                    route = prefix + task + '/order/'
                    self.assertEqual(admin.get(route+'original').json(), response.json())
                    args = dict(version="original", sha256=media["sha256"])
                    self.assertEqual(admin.post(route+'read', json=args).json(), response.json())
                    self.assertEqual(verify.call_args.kwargs, {"original":True})
                    self.assertEqual(admin.post(route+'read', json=dict(args,index=0)).status_code, 410)
                    self.assertEqual(admin.post(route+'read', json=dict(args,sha256='c'*64)).status_code, 409)
            self.assertEqual(verify.call_count, 11)
            verify.reset_mock()
            self.deny_project = True
            self.assertEqual(self.http.get(url+'/receipt').status_code, 403)
            verify.assert_not_called()

    def test_retired_uploads_and_private_ids_do_not_create_tasks(self):
        for op in ("prepare","chunk","status","commit"):
            response = self.http.post("/api/higgsfield/imports/"+op, content=b"x"*(1024*1024+1))
            self.assertEqual(response.status_code,410)
        invalid = {"project_id":fixture.PROJECT,"kind":"image","artifact_id":"art_private"}
        self.assertEqual(self.post("assets/bind",invalid).status_code,400)
        self.assertEqual(self.post("assets/bind",dict(invalid,content_base64="bad")).status_code,400)
        self.body.update(model="minimax_h3", mode="image_to_video", duration_seconds=5,
                         references={"images":[{"artifact_id":"art_private","purpose":"first_frame"}]})
        for op in ("preflight","tasks"):
            self.assertEqual(self.post(op).status_code,400)
        self.assertEqual(self.member.dashboard.records(),[])

    def test_quote_creates_no_task_and_does_not_lock_later_input(self):
        result = self.post('preflight')
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()['quoted_credits'], '2')
        self.assertNotIn('can_submit', result.json())
        self.assertEqual(self.member.dashboard.records(),[])
        self.body['prompt']='different boat'
        response=self.post('tasks')
        self.assertEqual(response.status_code,200)
        self.assertEqual(len(self.member.dashboard.records()),1)

    def test_disabled_model_rejects_quote_and_new_submit_before_supplier_call(self):
        asset = self.executor.artifacts.create_from_chunks(project_id=fixture.PROJECT, operation='import',
            filename='identity.png', media_type='image/png', chunks=[b'synthetic-media'])
        self.body.update(model='seedance_2_5_draft', duration_seconds=4, mode='reference_to_video',
                         references={'images':[{'artifact_id':asset.artifact_id, 'purpose':'reference'}]})
        error = ChannelError('provider_not_found', source='higgsfield', accepted=False)
        self.registry_gate.side_effect = error
        with patch.object(self.executor.higgsfield, 'quote') as quote:
            for endpoint in ('preflight', 'tasks'):
                response = self.post(endpoint)
                self.assertEqual(response.status_code, 400, response.text)
                self.assertEqual(response.json(), {'error':error.public()})
            quote.assert_not_called()
        self.registry_gate.assert_called_with('higgsfield', 'seedance_2_5_draft')
        self.assertEqual(self.member.dashboard.records(), [])

    def test_existing_task_can_be_recovered_after_model_is_disabled(self):
        self.post('preflight')
        first = self.post('tasks').json()
        self.registry_gate.side_effect = ChannelError('provider_not_found', source='higgsfield', accepted=False)
        with patch.object(self.executor.higgsfield, 'quote') as quote:
            recovered = self.post('tasks')
            self.assertEqual(recovered.status_code, 200, recovered.text)
            self.assertEqual(recovered.json()['video_task_id'], first['video_task_id'])
            quote.assert_not_called()

    def test_channel_errors_retain_safe_envelope_in_member_requests(self):
        from app.channel_errors import ChannelError
        error = ChannelError('limits_unavailable', source='higgsfield', http_status=503, accepted=False)
        with patch.object(self.member, 'dispatch', side_effect=error):
            response = self.post('preflight')
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {'error': error.public()})
        self.assertEqual(response.headers['cache-control'], 'no-store')

    def test_member_models_use_live_effective_routes_and_do_not_fallback_on_missing_directory(self):
        registered = {'route':'higgsfield', 'model':'seedance_2_5', 'display_name':'Registered name',
                      'can_submit':False, 'modes':['text_to_video'], 'capability_id':'registered-capability'}
        with patch.object(self.executor, 'capabilities', return_value={'routes':[registered,
                {'route':'google','model':'unrelated'}]}):
            value = self.http.get('/api/higgsfield/capabilities').json()
        self.assertEqual(value, {'routes':[registered]})
        with patch.object(self.executor, 'capabilities', return_value={'routes':[]}):
            self.assertEqual(self.http.get('/api/higgsfield/capabilities').json(), {'routes':[]})

    def test_submit_is_durable_and_recovers_once_after_quote_expiry(self):
        self.assertEqual(self.post('preflight').status_code,200)
        first=self.post('tasks')
        self.assertEqual(first.status_code,200,first.text)
        self.price=9
        second=self.post('tasks')
        self.assertEqual(second.json()['video_task_id'],first.json()['video_task_id'])
        record=self.executor.tasks.get(first.json()['video_task_id'])
        self.assertNotIn('price_ceiling', record.request)
        self.assertNotIn('price_ceiling', self.executor.higgsfield.payload(record))
        self.assertEqual(len(self.member.dashboard.records()),1)
        self.assertEqual(self.post('attempt', {k:self.body[k] for k in ('project_id','idempotency_key')}).json()['state'],'found')

    def test_quote_price_increase_does_not_set_execution_ceiling(self):
        self.post('preflight')
        self.price=3
        self.assertEqual(self.post('tasks').status_code,200)
        self.assertEqual(len(self.member.dashboard.records()),1)

    def test_pending_result_returns_original_task_without_creating_again(self):
        self.post('preflight')
        first = self.post('tasks').json()
        with patch.object(self.executor.higgsfield, 'status', side_effect=lambda record: record):
            reply = self.post('tasks/' + first['video_task_id'] + '/result', {})
        self.assertEqual(reply.status_code, 200)
        self.assertEqual(reply.json()['video_task_id'], first['video_task_id'])
        self.assertEqual(len(self.member.dashboard.records()), 1)

    def test_project_listing_omits_empty_cursor_and_always_requires_write(self):
        with patch.object(self.executor.higgsfield,'project_request',return_value={'items':[], 'next_cursor':''}) as listing:
            response = self.http.get('/api/higgsfield/projects')
            self.assertEqual(response.status_code,200)
            listing.assert_called_with('list',{'require_write':True,'limit':50})
            self.http.get('/api/higgsfield/projects?cursor=next')
            listing.assert_called_with('list',{'require_write':True,'limit':50,'cursor':'next'})

    def test_cross_project_and_missing_identity_cannot_resolve_assets_or_quote(self):
        self.deny_project=True
        self.assertEqual(self.post('preflight').status_code,403)
        self.assertEqual(self.http.get('/api/higgsfield/assets?project_id='+fixture.PROJECT).status_code,403)
        marker=CALLER.set(None)
        try:
            self.assertEqual(self.http.get('/api/higgsfield/capabilities').status_code,403)
        finally:
            CALLER.reset(marker)

    def test_attempt_query_never_creates_and_rejects_other_channel(self):
        self.assertEqual(self.post('attempt', {k:self.body[k] for k in ('project_id','idempotency_key')}).json(),{'state':'not_found'})
        self.assertEqual(self.member.dashboard.records(),[])
        record=self.executor.tasks.create(project_id=fixture.PROJECT,idempotency_key='other',request={},input_digest='x',runtime_task_id='r',status='succeeded')
        self.assertEqual(self.http.get('/api/higgsfield/tasks/'+record.video_task_id).status_code,404)
        self.assertEqual(self.http.get('/api/higgsfield/tasks').json(),{'tasks':[]})

    def test_submit_without_quote_and_reject_wrong_method(self):
        self.assertEqual(self.post('tasks').status_code,200)
        self.assertEqual(self.http.get('/api/higgsfield/preflight').status_code,405)
        self.assertEqual(self.http.get('/api/higgsfield/account').status_code,404)
