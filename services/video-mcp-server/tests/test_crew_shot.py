"""Offline regression coverage for the handoff, MCP preview and pre-submit gate."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import yaml

from app import server
from app.h3_shot import compile_shot, frame
from app.shot_preflight import delivery_digest

SETTINGS = """generation: {model: FastH3 Omni, mode: ref2va, fps: 24, duration: 6, steps: 8, seed: 4, size: [1344, 768]}"""
DRAFT = """schema_version: vf.shot.draft/1
shot_id: handoff
revision: r01
clock: {fps_num: 24, fps_den: 1, frames: 144}
intent: 不信任对方
preserve: [手和钥匙始终同框]
first_frame: {role: start, approval: approved, image_id: pose}
references:
  images:
    - {id: lead, role: identity, asset: actor}
    - {id: room, role: environment, asset: desk}
    - {id: pose, role: guide, asset: start}
cast: {lead: {ref: actor, views: [侧面], anchors: [耳垂]}}
props: {keys: {ref: ring}}
costume: {lead: {ref: coat}}
space: {layout: 窗在桌后, path: 从门边走到桌前, reveal: 窗外有树}
look: {palette: 暖色, contrast: 暗处不死黑, surface: 黄铜有划痕}
director:
  subject: lead
  environment: room
  continuous_shot: true
  scene: 室内
  sound: 雨声
  beats:
    - id: B1
      frames: [0, 48]
      keyframe: pose
      action: 她提着钥匙圈
      camera: {framing: 中景, angle: 平视, movement: 固定}
    - id: B2
      frames: [48, 144]
      keyframe: pose
      entry: 两人面对面
      cue: 对方伸手
      action: 两人共握
      camera: {framing: 近景, angle: 侧面, movement: 缓退}
      performance:
        lead: {emotion: 失望, felt: 很强, shown: 克制, frames: [72, 120], start: 低头, cue: 听到回答, action: 抬眼, expression: 嘴角收紧, end: 停住}
      props: {keys: {entry: 右手握住, contact: 对方握牢后才松开, exit: 钥匙留在对方手中}}
      costume: {lead: {entry: 袖口干燥, change: 沾湿, exit: 水痕可见}}
      exit: 她收手
      lighting: {source: 台灯, direction: 左侧, change: 指尖被照亮}
      sound: [{source: 钥匙圈, sync: 松手时, event: 一声轻响}]
      lines: [{id: L1, speaker: 她, text: 我没说他偷了钱。}]
      delivery: {L1: {position: 画内, listener: 对方听完再应, stress: 强调“说”字, pause: 句末停顿}}
"""
BINDINGS = {key: f"vfa1_01990000-0000-7000-8000-{i:012d}" for i, key in enumerate(("actor", "desk", "start"), 1)}


def dump(record):
    return yaml.safe_dump(record, allow_unicode=True, sort_keys=False)


class CrewShotTests(unittest.TestCase):
    def preview(self, draft=DRAFT, settings=SETTINGS):
        answer = server.video_shot_preview(settings, BINDINGS, draft)
        self.assertFalse(answer.is_error, answer.structured_content.get("error"))
        return answer.structured_content

    def test_visible_contract_and_delivery(self):
        for name in ("video.shot_preview", "video.shot_generate"):
            schema = next(t["inputSchema"] for t in server.VIDEO_TOOLS_SCHEMA if t["name"] == name)
            self.assertIn("crew_yaml", schema["properties"])
            self.assertNotIn("crew_yaml", schema["required"])
        plan = self.preview()
        self.assertEqual(plan["handoff"]["beat_ids"], ["B1", "B2"])
        self.assertEqual(plan["guide_uploads"], [dict(frame_index=f, upload_index=0) for f in (0, 48)])
        full = plan["assembled_shot_yaml"]
        self.assertIn("- time: [2, 6]", full)
        self.assertEqual(plan, self.preview(settings=full))
        req = plan["request"]
        visual, sound = req["prompt"].split("overall_soundscape:\n")
        for word in ("耳垂", "不信任对方", "失望", "克制", "很强", "coat", "ring", "r01"):
            self.assertNotIn(word, req["prompt"])
        self.assertIn("手和钥匙始终同框", visual)
        self.assertIn("黄铜有划痕", visual)
        b1, b2 = visual.split("2–6s ")
        for word in ("对方握牢后才松开", "第3至5秒", "嘴角收紧", "水痕可见", "指尖被照亮",
                     "近景，侧面，缓退", "<d>我没说他偷了钱。</d>"):
            self.assertIn(word, b2)
            self.assertNotIn(word, b1)
        self.assertIn("2–6s 松手时，钥匙圈，一声轻响", sound)
        self.assertIn("强调“说”字", sound)
        self.assertNotIn("强调", visual)
        def resolve(*args, artifact_id, **kwargs):
            return {"status": "committed", "artifact_id": artifact_id,
                    "artifact": {"artifact_id": "art_" + artifact_id[-1] * 32}}

        with patch("app.reference_inputs.import_station", side_effect=resolve), patch.object(
                server, "_forward_h3_generation", return_value=server._result({"task_id": "mock"})) as send:
            result = server.video_shot_generate("project", "k", full, plan["digest"], BINDINGS, DRAFT)
            self.assertFalse(result.is_error)
            delivered = send.call_args.kwargs
            self.assertEqual([r["artifact_id"] for r in delivered["references"]["images"]],
                             ["art_" + str(i) * 32 for i in (1, 2, 3)])
            self.assertEqual(delivered["shot_delivery_sha256"], delivery_digest(delivered))
            self.assertNotEqual(delivered["shot_delivery_sha256"], delivery_digest(req))
            self.assertEqual(send.call_args.kwargs["prompt"], req["prompt"])
            self.assertNotIn("crew_yaml", send.call_args.kwargs)

    def test_independent_input_rejects_drift_before_submission(self):
        plan = self.preview()
        full = plan["assembled_shot_yaml"]
        with patch.object(server, "_forward_h3_generation") as send:
            for old, new in (("对方握牢后才松开", "先松手"), ("强调“说”字", "强调“他”字"),
                             ("我没说他偷了钱。", "我说他偷了钱。"), ("手和钥匙始终同框", "只见脸"),
                             ("asset: actor", "asset: desk"), ("缓退", "向前"), ("keyframe: pose", "keyframe: lead")):
                with self.subTest(old=old):
                    altered = full.replace(old, new)
                    self.assertNotEqual(altered, full)
                    declined = server.video_shot_preview(altered, BINDINGS, DRAFT)
                    self.assertTrue(declined.is_error)
                    error = declined.structured_content["error"]
                    self.assertEqual(error["code"], "shot_crew_mismatch")
                    self.assertIn("shot.", error["message"])
                    self.assertNotIn(new, error["message"])
            for raw, src, ids in ((None, full, BINDINGS), (DRAFT + "\n", full, BINDINGS),
                                  (DRAFT.replace("r01", "r02"), full, BINDINGS),
                                  (DRAFT.replace("失望", "欣喜"), full, BINDINGS),
                                  (DRAFT, SETTINGS.replace("seed: 4", "seed: 7"), BINDINGS),
                                  (DRAFT, SETTINGS, dict(BINDINGS, start=BINDINGS["desk"]))):
                declined = server.video_shot_generate("project", "k", src, plan["digest"], ids, raw)
                self.assertTrue(declined.is_error)
            send.assert_not_called()

    def test_recheck_actual_request_not_just_the_preview_key(self):
        plan = self.preview()
        with patch.object(server, "_forward_h3_generation") as send:
            for key in ("image_guides", "prompt", "references", "duration_seconds", "aspect_ratio", "route"):
                faulty = deepcopy(plan)
                del faulty["request"][key]
                with self.subTest(key=key), patch("app.h3_shot.compile_shot", return_value=faulty):
                    answer = server.video_shot_generate("project", "k", SETTINGS, plan["digest"], BINDINGS, DRAFT)
                    self.assertTrue(answer.is_error)
                    self.assertIn("request." + key, answer.structured_content["error"]["message"])
            send.assert_not_called()

    def test_pending_or_wrong_start_never_submits(self):
        with patch.object(server, "_forward_h3_generation") as send:
            for raw in (DRAFT.replace("approved", "pending"), DRAFT.replace("image_id: pose", "image_id: lead"),
                        DRAFT.replace("      keyframe: pose\n", "", 1)):
                plan = self.preview(raw)
                self.assertTrue(plan["handoff"]["blockers"])
                answer = server.video_shot_generate("project", "k", SETTINGS, plan["digest"], BINDINGS, raw)
                self.assertEqual(answer.structured_content["error"]["code"], "shot_crew_blocked")
            send.assert_not_called()

    def test_decline_unsupported_or_lossy_drafts(self):
        for old, new in (("fps_num: 24", "fps_num: 30"), ("[48, 144]", "[49, 144]"),
                         ("id: B2", "id: B1"), ("[72, 120]", "[47, 120]"), ("L1: {", "L2: {"),
                         ("ref: actor", "ref: desk"), ("id: L1", "id: L1, other: x"),
                         ("shot.draft", "shot.nature"), ("intent: 不信任对方", "note: 私有笔记"),
                         ("她收手", "她收手<d>改词</d>"), ("她收手", "字" * 1500),
                         ("emotion: 失望", "emotion: 失望, emotion: 喜悦")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                compile_shot(SETTINGS, BINDINGS, DRAFT.replace(old, new))
        with self.assertRaisesRegex(ValueError, "shot_operator_limits"):
            compile_shot(SETTINGS.replace("seed: 4", "seed: 2147483648"), BINDINGS, DRAFT)

    def test_unsnapped_frame_intervals_and_dance_identity(self):
        raw = yaml.safe_load(DRAFT)
        raw["references"]["images"].append(dict(id="other", role="identity", asset="actor2"))
        first, second = raw["director"]["beats"]
        first["frames"][1] = second["frames"][0] = 49
        event = dict(performer="other", frames=[50, 60], action="抬起右肘")
        second["dance"] = dict(performers=["lead", "other"], events=[event], handoff="收住")
        plan = self.preview(dump(raw))
        self.assertEqual(plan["beat_frames"], [0, 49])
        self.assertIn("从第50帧起至第60帧前，<Picture 4> 抬起右肘", plan["request"]["prompt"])
        self.assertEqual(plan["unbound_assets"], ["actor2"])
        for tick in range(361):
            self.assertEqual(frame(tick / 24, "test"), tick)
        with self.assertRaises(ValueError):
            frame(2.04167, "test")
        event["performer"] = "unknown"
        with self.assertRaises(ValueError):
            compile_shot(SETTINGS, BINDINGS, dump(raw))

    def test_contract_vector_and_legacy_path(self):
        request = dict(prompt="turn", duration_seconds=5, seed=7, aspect_ratio="16:9",
                       references=dict(images=[dict(artifact_id=id_) for id_ in ("lead", "back", "front")]),
                       image_guides=[dict(image_index=1, frame_index=12)])
        self.assertEqual(delivery_digest(request), "9cdb5365687c51e79f0c011c34f80a40e347947a9c3794b7e8a9de66a7f1b890")
        full = self.preview()["assembled_shot_yaml"]
        plain = self.preview(None, full)
        self.assertNotIn("handoff", plain)
        self.assertEqual(plain["request"], self.preview()["request"])
        self.assertNotEqual(plain["digest"], self.preview()["digest"])


class CrewReturnTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.base = yaml.safe_load(DRAFT)
        self.target = {"shot_id": "handoff", "revision": "r01", "beat_id": "B2"}

    def item(self, role, **kwargs):
        return {"role": role, "content": {"target": dict(self.target), **kwargs}}

    async def preview(self, *returns):
        # Exercise actual tool binding, not just the compiler.
        return await server.mcp.call_tool("video.shot_preview", {
            "shot_yaml": SETTINGS, "bindings": BINDINGS,
            "crew_yaml": dump({"draft": self.base, "returns": list(returns)}),
        })

    async def test_partial_returns_fill_only_their_fields(self):
        beat = self.base["director"]["beats"][1]
        del beat["camera"]["framing"], beat["camera"]["movement"]
        beat.pop("lines")
        beat.pop("delivery")
        result = await self.preview(
            self.item("acting", performance={"lead": {"expression": "视线落到指尖"}}),
            self.item("camera", camera={"framing": "手和脸同框"}),
            self.item("movement", camera={"movement": "握稳后停住"}),
            self.item("dialogue", delivery={"L7": {"stress": "谁"}}),
            self.item("screenwriting", lines=[dict(id="L7", speaker="lead", text="谁在外面？")],
                      note={"script": {"revision": "场三稿二"}}),
            self.item("costume", costume={"lead": {"ref": "coat", "change": "湿痕随袖褶折入"}}),
            self.item("directing", note={"coverage": {"evidence": "仅复查"}}),
        )
        self.assertFalse(result.is_error, result.structured_content.get("error"))
        plan = result.structured_content
        channel = yaml.safe_load(plan["assembled_shot_yaml"])
        b1, b2 = channel["director"]["beats"]
        self.assertEqual(b1["camera"]["movement"], "固定")
        self.assertEqual(b2["camera"], dict(angle="侧面", framing="手和脸同框", movement="握稳后停住"))
        self.assertEqual(b2["dialogue"], "谁在外面？")
        self.assertIn("重读“谁”", b2["sound"])
        self.assertIn("第3至5秒，视线落到指尖", b2["expression"])
        self.assertIn("湿痕随袖褶折入", b2["action"])
        self.assertNotIn("仅复查", plan["request"]["prompt"])
        self.assertNotIn("场三稿二", plan["request"]["prompt"])
        self.assertEqual(len(plan["handoff"]["applied"]), 6)

    async def test_conflicting_changes_are_not_last_writer_wins(self):
        camera = self.item("camera", camera=dict(angle="俯拍"))
        for invalid in (self.item("movement", camera=dict(angle="平视")),
                        self.item("editor", timeline={}),
                        self.item("camera", camera=dict(angle="仰拍")),
                        self.item("props", props={"keys": {"ref": "other"}}),
                        self.item("storyboard", id="B1"),
                        self.item("storyboard", first_frame=dict(approval="approved", role="start", image_id="other")),
                        self.item("character", director=dict(subject="other"))):
            with self.subTest(role=invalid["role"]):
                answer = await self.preview(camera, invalid)
                self.assertTrue(answer.is_error)
        for key in self.target:
            wrong = deepcopy(camera)
            wrong["content"]["target"][key] = "other"
            answer = await self.preview(wrong)
            self.assertTrue(answer.is_error)
            self.assertIn(".target." + key, answer.structured_content["error"]["message"])
        self.assertTrue((await self.preview(self.item("directing", preserve=["无对白"]))).is_error)

    async def test_unresolved_notes_are_not_an_approval(self):
        row = self.item("shot", note=dict(missing=["首图未核"]))
        plan = (await self.preview(row)).structured_content
        self.assertEqual(plan["handoff"]["blockers"], ["unresolved_shot_inputs"])
        self.assertNotIn("首图未核", plan["request"]["prompt"])
        with patch.object(server, "_forward_h3_generation") as send:
            result = await server.mcp.call_tool("video.shot_generate", {
                "project_id": "p0", "idempotency_key": "k", "preview_digest": plan["digest"],
                "shot_yaml": SETTINGS, "bindings": BINDINGS,
                "crew_yaml": dump({"draft": self.base, "returns": [row]}),
            })
            self.assertTrue(result.is_error)
            send.assert_not_called()
