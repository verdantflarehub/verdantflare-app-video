from pathlib import Path
import unittest

import yaml

from app.h3_shot import compile_shot


class ShotTests(unittest.TestCase):
    def setUp(self):
        self.text = """shot_id: rain_01
generation: {model: FastH3 Omni, mode: ref2va, duration: 15, fps: 24, size: [1344, 768], seed: 7, steps: 8}
references:
  images:
    - {id: lead, role: identity, asset: person}
    - {id: room, role: environment, asset: scene}
director:
  subject: lead
  environment: room
  continuous_shot: true
  scene: rain
  beats:
    - time: [0, 15]
      action: turn
      camera: {framing: close, angle: low, movement: push}
"""

    def test_fixed_asset_cannot_be_rebound(self):
        fixed = "vfa1_01990000-0000-7000-8000-000000000001"
        source = self.text.replace("asset: person", "asset: " + fixed)
        plan = compile_shot(source)
        self.assertEqual(plan["unbound_assets"], ["scene"])
        self.assertEqual(plan["request"]["references"]["images"], [
            {"artifact_id": fixed, "purpose": "identity"}, {"asset": "scene", "purpose": "environment"}])
        with self.assertRaisesRegex(ValueError, "invalid_reference"):
            compile_shot(source, {fixed: fixed[:-1] + "2"})

    def test_regenerate_2k(self):
        shot = yaml.safe_load(self.text)
        generation = shot["generation"]
        generation["size"] = [768, 1344]
        block = {"model": "Regenerate-2K", "enabled": True, "size": [1408, 2464]}
        generation["second_pass"] = block
        plan = compile_shot(yaml.safe_dump(shot))
        self.assertEqual(plan["second_pass_size"], [1408, 2464])
        self.assertEqual(plan["request"]["postprocess"], {"regenerate_2k": {
            "profile": "open_h3_2k_ic", "grid_mode": "budget_1440p"}})
        self.assertIsNone(plan["deferred_second_pass"])
        for bad in (dict(size=[1440, 2560]), dict(enabled=1), dict(mode="face_repair_if_needed")):
            generation["second_pass"] = dict(block, **bad)
            with self.assertRaises(ValueError):
                compile_shot(yaml.safe_dump(shot))
        generation["second_pass"] = dict(block, enabled=False)
        disabled = compile_shot(yaml.safe_dump(shot))
        self.assertNotIn("postprocess", disabled["request"])
        self.assertNotEqual(disabled["digest"], plan["digest"])
        generation["size"] = [1344, 768]
        generation["second_pass"] = {"model": "Regenerate-2K", "enabled": True}
        self.assertEqual(compile_shot(yaml.safe_dump(shot))["second_pass_size"], [2464, 1408])

    def test_guide_index_and_binding(self):
        shot = yaml.safe_load(self.text)
        shot["references"]["images"].append(dict(id="door", role="guide", asset="frame"))
        shot["director"]["guides"] = [dict(time_s=t, image_id="door") for t in (4, 12)]
        source = yaml.safe_dump(shot)
        preview = compile_shot(source)
        self.assertEqual(preview, compile_shot(source))
        self.assertEqual(preview["request"]["image_guides"],
                         [dict(frame_index=t, image_index=2) for t in (96, 288)])
        self.assertIn("<Picture 3>", preview["request"]["prompt"])
        bound = compile_shot(source, {k: f"vfa1_01990000-0000-7000-8000-{i:012d}"
                                      for i, k in enumerate(preview["unbound_assets"])})
        self.assertEqual(bound["unbound_assets"], [])
        self.assertNotEqual(preview["digest"], bound["digest"])
        for t in (4, 3, 15, 4.01, True):
            shot["director"]["guides"][1]["time_s"] = t
            with self.subTest(t=t), self.assertRaisesRegex(ValueError, "time_s"):
                compile_shot(yaml.safe_dump(shot))

    def test_reject_invalid(self):
        for key, bad in [("rain_01", "one\nshot_id: two"), ("rain_01", "&a one\nextra: *a"),
                         ("[0, 15]", "[1, 15]"), ("[0, 15]", "[0, 14]"),
                         ("lead, role", "room, role"), ("steps: 8", "long_video: true, steps: 8"),
                         ("camera:", "other:"), ("seed: 7", "seed: true"), ("subject: lead", "subject: room")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compile_shot(self.text.replace(key, bad))

    def test_workspace_rain_example(self):
        path = Path(__file__).resolve().parents[4] / "docs/guides/rain_01/Shot.yaml"
        if not path.exists():
            self.skipTest("requires design workspace")
        source = path.read_text(encoding="utf8")
        preview = compile_shot(source)
        self.assertEqual(compile_shot(source), preview)
        self.assertNotIn("image_guides", preview["request"])
        shot = yaml.safe_load(source)
        shot["director"]["guides"] = []
        for name, t in (("a", 4), ("b", 8)):
            shot["references"]["images"].append(dict(id=name, role="guide", asset=name))
            shot["director"]["guides"].append(dict(time_s=t, image_id=name))
        pair = compile_shot(yaml.safe_dump(shot))
        self.assertEqual(pair["guide_uploads"], [dict(frame_index=96, upload_index=0),
                                                dict(frame_index=192, upload_index=1)])
        shot["generation"]["continue_from"] = "previous"
        with self.assertRaisesRegex(ValueError, "director.guides conflicts"):
            compile_shot(yaml.safe_dump(shot))
        self.assertEqual(preview["beat_frames"], [0, 96, 192, 288])
        self.assertEqual(preview["unbound_assets"], ["demo_lead_portrait", "demo_rain_room"])
        self.assertEqual(preview["deferred_second_pass"]["target"], "lead")
        for beat in yaml.safe_load(source)["director"]["beats"]:
            for value in beat["camera"].values():
                self.assertIn(value, preview["request"]["prompt"])

    def test_beat_keyframes(self):
        shot = yaml.safe_load(self.text)
        for key in ('side', 'front'):
            shot['references']['images'].append(dict(id=key, role='guide', asset=key))
        d = shot['director']
        beat = d['beats'][0]
        d['beats'] = [dict(beat, camera=beat['camera'].copy(), time=[l, r], keyframe=k)
                      for l, r, k in [(0, 4, 'front'), (4, 8, 'side'), (8, 15, 'front')]]
        direct = compile_shot(yaml.safe_dump(shot))
        self.assertEqual(direct['guide_uploads'], [dict(frame_index=f, upload_index=i)
                                                 for f, i in [(0, 0), (96, 1), (192, 0)]])
        self.assertEqual(direct['request']['image_guides'], [dict(frame_index=f, image_index=i)
                                                           for f, i in [(0, 3), (96, 2), (192, 3)]])
        for value in ('unknown', 'lead', 'room', None, ''):
            d['beats'][1]['keyframe'] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, r'beats\[1\].keyframe'):
                compile_shot(yaml.safe_dump(shot))
        d['beats'][1]['keyframe'] = 'side'
        d['guides'] = [dict(time_s=b['time'][0], image_id=b['keyframe']) for b in d['beats']]
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            compile_shot(yaml.safe_dump(shot))
        for b in d['beats']:
            del b['keyframe']
        self.assertEqual(compile_shot(yaml.safe_dump(shot))['request'], direct['request'])

    def test_beat_guide_limit(self):
        shot = yaml.safe_load(self.text)
        shot['references']['images'].append(dict(id='turn', role='guide', asset='turn'))
        beat = shot['director']['beats'][0]
        shot['director']['beats'] = [dict(beat, camera=beat['camera'].copy(), time=[i, i + 1], keyframe='turn') for i in range(9)]
        with self.assertRaisesRegex(ValueError, 'maximum 8'):
            compile_shot(yaml.safe_dump(shot))
