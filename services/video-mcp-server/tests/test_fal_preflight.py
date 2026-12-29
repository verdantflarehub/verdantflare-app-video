"""fal admission and execution use identical payloads and keep safe diagnostics."""
import hashlib
import json
import unittest
from unittest import mock

import httpx

from app.executor import VideoExecutor
from app.channel_errors import ChannelError
import test_fal_route


class FalPreflightTest(unittest.TestCase):
    call_id = '11111111-1111-4111-8111-111111111111'

    def setUp(self):
        self.fixture = test_fal_route.FalRouteTest()
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)

    def executor(self, handler):
        client = httpx.Client(transport=httpx.MockTransport(handler))
        self.addCleanup(client.close)
        return VideoExecutor(self.fixture.artifacts, self.fixture.tasks, client)

    def preflight_inputs(self, **updates):
        value = self.fixture.inputs(**updates)
        value.pop('idempotency_key')
        value.pop('route')
        return value

    @staticmethod
    def quote(request, *, allowed=True, reason=None):
        body = json.loads(request.content)
        digest = hashlib.sha256(json.dumps([body['model_id'], body['payload']], sort_keys=True,
            separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
        return httpx.Response(200, json={'schema_version': 1, 'channel_id': 'fal', 'model_id': body['model_id'],
            'can_submit': allowed, 'blocked_reason': reason, 'input_digest': digest})

    def test_preflight_payload_equals_create_without_task_or_reservation(self):
        seen = []
        def handler(request):
            seen.append(request)
            if request.url.path == '/v1/video-preflight':
                return self.quote(request)
            return httpx.Response(200, json=test_fal_route.receipt(request, self.call_id))
        executor = self.executor(handler)
        before = list(self.fixture.tasks.root.glob('*.json'))
        quoted = executor.fal.preflight(**self.preflight_inputs())
        self.assertTrue(quoted['can_submit'])
        self.assertNotIn('pricing', quoted)
        self.assertEqual(list(self.fixture.tasks.root.glob('*.json')), before)
        executor.generate(**self.fixture.inputs())
        self.assertEqual([r.url.path for r in seen], ['/v1/video-preflight', '/v1/calls'])
        first, second = [json.loads(r.content) for r in seen]
        self.assertEqual(first['payload'], second['payload'])
        self.assertEqual(first['model_id'], second['model_id'])
        self.assertNotIn('budget_limit', first)
        self.assertNotIn('budget_limit', second)

    def test_digest_only_and_conflicting_legacy_response(self):
        def handler(request):
            data = self.quote(request).json()
            if mode == 'wrong_schema':
                data['schema_version'] = True
            if mode == 'duplicate':
                raw = '{"input_digest":"bad",' + json.dumps(data)[1:]
                return httpx.Response(200, content=raw)
            if mode in ('both', 'legacy', 'conflict'):
                data['pricing'] = dict(model_id=data['model_id'], input_digest=data['input_digest'])
            if mode in ('missing', 'legacy'):
                del data['input_digest']
            if mode == 'conflict':
                data['pricing']['input_digest'] = 'bad'
            if mode == 'wrong':
                data['input_digest'] = 'bad'
            return httpx.Response(200, json=data)

        executor = self.executor(handler)
        for mode in ('digest', 'both'):
            result = executor.fal.preflight(**self.preflight_inputs())
            self.assertTrue(result['can_submit'])
            self.assertNotIn('pricing', result)
        for mode in ('missing', 'legacy', 'wrong', 'conflict', 'duplicate', 'wrong_schema'):
            with self.subTest(mode=mode), self.assertRaises(ChannelError):
                executor.fal.preflight(**self.preflight_inputs())

    def test_historical_lock_returns_specific_error_without_create(self):
        executor = self.executor(lambda request: self.quote(request, allowed=False, reason='historical_cost_unknown'))
        result = executor.fal.preflight(**self.preflight_inputs())
        self.assertFalse(result['can_submit'])
        self.assertEqual(result['error']['code'], 'historical_cost_unknown')
        self.assertEqual(result['error']['source'], 'fal')
        self.assertFalse(result['error']['accepted'])
        self.assertFalse(list(self.fixture.tasks.root.glob('*.json')))

    def test_registry_gate_blocks_new_calls_but_not_existing_idempotency(self):
        calls = []
        executor = self.executor(lambda request: calls.append(request) or httpx.Response(200,
            json=test_fal_route.receipt(request, self.call_id)))
        first = executor.generate(**self.fixture.inputs())
        self.assertEqual(first.runtime_task_id, self.call_id)
        with mock.patch.object(executor, 'require_channel', side_effect=ChannelError('channel_unavailable', source='fal', accepted=False)):
            self.assertEqual(executor.generate(**self.fixture.inputs()).video_task_id, first.video_task_id)
            with self.assertRaises(ChannelError):
                executor.generate(**self.fixture.inputs(idempotency_key='new'))
        self.assertEqual(len(calls), 1)

    def test_accepted_false_retains_provider_quota_error(self):
        executor = self.executor(lambda request: httpx.Response(200, json=test_fal_route.receipt(request, self.call_id) | {
            'accepted': False, 'state': 'rejected', 'reason_code': 'provider_quota_exhausted', 'error': {
                'code': 'provider_quota_exhausted', 'message': 'fal account has insufficient credits or quota',
                'source': 'fal', 'retryable': False, 'accepted': False}}))
        result = executor.generate(**self.fixture.inputs())
        self.assertEqual(result.status, 'failed')
        self.assertEqual(result.error['code'], 'provider_quota_exhausted')
        self.assertIn('credits', result.error['message'])

    def test_http_diagnostic_survives_compatibility_error_string(self):
        executor = self.executor(lambda request: httpx.Response(429, json={'error': 'provider_rate_limited', 'diagnostic': {
            'code': 'provider_rate_limited', 'message': 'fal rate limit was reached; retain the original attempt',
            'source': 'fal', 'retryable': True, 'accepted': False}}))
        result = executor.generate(**self.fixture.inputs())
        self.assertEqual(result.error['code'], 'provider_rate_limited')
        self.assertTrue(result.error['retryable'])
        self.assertIn('original attempt', result.error['message'])

    def test_terminal_failure_keeps_content_error(self):
        original = {}
        def handler(request):
            if request.method == 'POST':
                original.update(test_fal_route.receipt(request, self.call_id))
                return httpx.Response(200, json=original)
            return httpx.Response(200, json=original | {'state': 'completed',
                'error': {'code': 'provider_content_rejected', 'message': 'fal rejected the request under its content rules',
                          'source': 'fal', 'retryable': False, 'accepted': True}})
        executor = self.executor(handler)
        created = executor.generate(**self.fixture.inputs())
        result = executor.status(created.video_task_id)
        self.assertEqual(result.status, 'failed')
        self.assertEqual(result.error['code'], 'provider_content_rejected')
        self.assertTrue(result.error['accepted'])
