import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from app.artifacts import ArtifactStore
from app.channel_errors import ChannelError
from app.executor import VideoExecutor
from app.providers.fal import FAL_PUBLIC_MODEL, FAL_SD2_PUBLIC_MODEL, FAL_LIP_PUBLIC_MODEL
from app.tasks import TaskStore


class ChannelSpecificationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        env = patch.dict(os.environ, {'H3_RUNTIME_ROUTE': 'h3', 'H3_RUNTIME_ROUTES': '', 'H3_SOL_RUNTIME_URL': ''})
        env.start()
        self.addCleanup(env.stop)
        self.executor = VideoExecutor(ArtifactStore(Path(temp.name)), TaskStore(Path(temp.name)))
        self.addCleanup(self.executor.client.close)
        self.addCleanup(self.executor.higgsfield.client.close)
        self.addCleanup(self.executor.grok.download_client.close)
        self.catalog = {'execution': {}, 'channel_capabilities': {}}
        for channel, models in {'higgsfield': ['kling_4_5_preview', 'seedance_2_5', 'seedance_2_5_draft', 'wan3_0', 'happy_wan', 'magi_2', 'grok_video_v15_lite'],
                'fal': [FAL_PUBLIC_MODEL, FAL_SD2_PUBLIC_MODEL, FAL_LIP_PUBLIC_MODEL],
                'grok': ['grok-imagine-video', 'grok-imagine-video-1.5']}.items():
            self.catalog['execution'][channel] = {}
            self.catalog['channel_capabilities'][channel] = {'capabilities': []}
            for model in models:
                self.catalog['execution'][channel][model] = {'model': model, 'capability_id': model,
                    'state': 'adapter_connected_unverified', 'can_submit': False}
                self.catalog['channel_capabilities'][channel]['capabilities'].append({
                    'capability_id': model, 'display_name': 'Registered human name', 'parameter_schema': {}})

    def routes(self):
        with patch.object(self.executor, 'catalog_view', return_value=self.catalog):
            return {(item['route'], item['model']): item for item in self.executor.capabilities()['routes']}

    def test_order_capabilities_match_route_without_creating_a_job(self):
        with patch.object(self.executor.higgsfield.client, "post") as post, patch.object(
                self.executor, "generate") as generate:
            routes = self.routes()
        hf = routes["higgsfield", "kling_4_5_preview"]["order_capabilities"]
        self.assertEqual(hf, {"track_original_request": True, "cancel": False,
                             "read_original": True, "recover_in_dashboard": True})
        self.assertEqual(routes["fal", FAL_PUBLIC_MODEL]["order_capabilities"], hf)
        self.assertFalse(routes["h3", "minimax-h3-ref2va"]["order_capabilities"]["recover_in_dashboard"])
        self.assertTrue(routes["h3", "minimax-h3-ref2va"]["order_capabilities"]["cancel"])
        post.assert_not_called()
        generate.assert_not_called()

    def test_higgsfield_keeps_each_models_own_modes_resolutions_and_defaults(self):
        routes = self.routes()
        kling = routes['higgsfield', 'kling_4_5_preview']
        self.assertEqual(kling['defaults']['resolution'], '1080p')
        self.assertEqual(kling['duration_seconds'], {'minimum': 3, 'maximum': 45})
        self.assertEqual(kling['reference_limits']['videos'], 0)
        self.assertEqual(kling['reference_limits']['by_mode']['first_last_frame_to_video']['minimum_total'], 2)
        for model, resolutions, modes in [
            ('kling_4_5_preview', ['480p', '1080p'], ['text_to_video', 'image_to_video', 'first_last_frame_to_video']),
            ('seedance_2_5', ['480p', '720p', '1080p'], ['text_to_video', 'reference_to_video']),
            ('seedance_2_5_draft', ['480p'], ['reference_to_video']),
            ('magi_2', ['1080p'], ['text_to_video', 'reference_to_video']),
            ('happy_wan', ['480p', '720p', '1080p'], ['text_to_video', 'reference_to_video']),
            ('wan3_0', ['480p', '720p'], ['text_to_video', 'reference_to_video']),
            ('grok_video_v15_lite', ['480p', '720p'], ['text_to_video'])]:
            with self.subTest(model=model):
                route = routes['higgsfield', model]
                self.assertEqual(route['resolutions'], resolutions)
                self.assertEqual(route['modes'], modes)
                self.assertNotIn('models', route)
        self.assertEqual(routes['higgsfield', 'seedance_2_5']['defaults']['resolution'], '720p')
        self.assertEqual(routes['higgsfield', 'seedance_2_5_draft']['defaults']['resolution'], '480p')
        self.assertEqual(routes['higgsfield', 'wan3_0']['defaults']['resolution'], '720p')
        self.assertEqual(routes['higgsfield', 'seedance_2_5']['reference_limits']['total'], 5)
        magi = routes['higgsfield', 'magi_2']
        self.assertEqual(magi['defaults']['resolution'], '1080p')
        self.assertEqual(magi['reference_limits']['by_mode']['reference_to_video']['videos'], 1)
        happy = routes['higgsfield', 'happy_wan']
        self.assertEqual(happy['duration_seconds'], {'minimum': 2, 'maximum': 45})
        self.assertEqual(magi['duration_seconds']['maximum'], 30)
        for route in (happy, magi):
            self.assertEqual(route['reference_limits']['duration_seconds']['videos'], route['duration_seconds'])
        self.assertEqual(happy['reference_limits']['by_mode']['reference_to_video'],
                         {'images': 50, 'videos': 10, 'audios': 10, 'total': 70, 'minimum_total': 1})
        self.assertEqual(routes['higgsfield', 'wan3_0']['reference_limits']['total'], 5)
        self.assertEqual(routes['higgsfield', 'grok_video_v15_lite']['reference_limits']['total'], 0)

    def test_fal_h3_and_seedance_have_distinct_constraints_without_borrowing(self):
        routes = self.routes()
        h3, sd2 = routes['fal', FAL_PUBLIC_MODEL], routes['fal', FAL_SD2_PUBLIC_MODEL]
        self.assertEqual(h3['duration_seconds']['minimum'], 5)
        self.assertEqual(sd2['duration_seconds']['minimum'], 4)
        self.assertNotIn('resolution', h3['defaults'])
        self.assertEqual(sd2['defaults']['resolution'], '720p')
        self.assertEqual(h3['reference_limits']['max_bytes']['images'], 20 * 1024 * 1024)
        self.assertEqual(sd2['reference_limits']['max_bytes']['images'], 30 * 1024 * 1024)
        self.assertEqual(h3['reference_limits']['request_body_max_bytes'], 96 * 1024 * 1024)
        self.assertIsNone(h3['reference_limits']['max_total_bytes'])
        self.assertEqual(sd2['reference_limits']['total'], 12)

    def test_disabled_draft_preserves_reason_without_disabling_other_models(self):
        entries = self.catalog['execution']['higgsfield']
        for entry in entries.values():
            entry['can_submit'] = True
        entries['seedance_2_5_draft'].update(state='disabled', can_submit=False,
                                          reason_code='provider_not_found')
        routes = self.routes()
        draft = routes['higgsfield', 'seedance_2_5_draft']
        self.assertFalse(draft['can_submit'])
        self.assertEqual(draft['reason_code'], 'provider_not_found')
        self.assertEqual(draft['modes'], ['reference_to_video'])
        with patch.object(self.executor, 'catalog_view', return_value=self.catalog):
            with self.assertRaises(ChannelError) as denied:
                self.executor.require_channel('higgsfield', 'seedance_2_5_draft')
            self.assertEqual(denied.exception.public()['code'], 'provider_not_found')
            self.assertFalse(denied.exception.public()['accepted'])
            for model in ('seedance_2_5', 'wan3_0', 'grok_video_v15_lite'):
                self.assertTrue(routes['higgsfield', model]['can_submit'])
                self.assertNotIn('reason_code', routes['higgsfield', model])
                self.executor.require_channel('higgsfield', model)

    def test_disabled_model_does_not_expose_unknown_reason(self):
        entry = self.catalog['execution']['higgsfield']['seedance_2_5_draft']
        entry.update(state='disabled', reason_code='private-upstream-body')
        self.assertNotIn('reason_code', self.routes()['higgsfield', 'seedance_2_5_draft'])
        with patch.object(self.executor, 'catalog_view', return_value=self.catalog):
            with self.assertRaises(ChannelError) as denied:
                self.executor.require_channel('higgsfield', 'seedance_2_5_draft')
        self.assertEqual(denied.exception.public()['code'], 'channel_unavailable')

    def test_declared_bounds_intersect_adapter_and_no_template_is_not_invented(self):
        cap = next(item for item in self.catalog['channel_capabilities']['higgsfield']['capabilities']
                   if item['capability_id'] == 'wan3_0')
        cap['parameter_schema'] = {'properties': {'duration_seconds': {'minimum': 6, 'maximum': 9},
                                                'resolution': {'enum': ['720p']}}}
        self.catalog['execution']['higgsfield']['future'] = {'model': 'future-model', 'capability_id': 'future',
                                                           'state': 'enabled', 'can_submit': False}
        routes = self.routes()
        self.assertEqual(routes['higgsfield', 'wan3_0']['duration_seconds'], {'minimum': 6, 'maximum': 9})
        self.assertEqual(routes['higgsfield', 'wan3_0']['resolutions'], ['720p'])
        self.assertNotIn(('higgsfield', 'future-model'), routes)

    def test_lip_sync_keeps_upstream_resolution_mapping_and_exact_media_contract(self):
        cap = next(item for item in self.catalog['channel_capabilities']['fal']['capabilities']
                   if item['capability_id'] == FAL_LIP_PUBLIC_MODEL)
        cap['parameter_schema'] = {'properties': {'resolution': {'enum': ['480P', '768P']}}}
        route = self.routes()['fal', FAL_LIP_PUBLIC_MODEL]
        self.assertEqual(route['resolutions'], ['480p', '768p'])
        self.assertEqual(route['defaults'], {'mode': 'lip_sync', 'resolution': '768p', 'aspect_ratio': 'adaptive'})
        self.assertEqual(route['reference_limits']['minimum_total'], 2)
        self.assertEqual(route['reference_limits']['audios'], 1)
        self.assertEqual(route['reference_limits']['videos'], 0)
        self.assertEqual(route['reference_limits']['formats']['audios'], ['WAV/PCM'])

    def test_each_grok_row_has_one_execution_identity_and_one_image_limit(self):
        self.executor.grok.channel_mode = True
        routes = self.routes()
        for model in ('grok-imagine-video', 'grok-imagine-video-1.5'):
            route = routes['grok', model]
            self.assertNotIn('models', route)
            self.assertEqual(route['model'], model)
            self.assertEqual(route['reference_limits']['total'], 1)
            self.assertEqual(route['reference_limits']['max_bytes']['images'], 10 * 1024 * 1024)
