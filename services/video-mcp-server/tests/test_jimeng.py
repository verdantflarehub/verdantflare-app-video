"""Unit tests for Jimeng video channel provider and Video MCP catalog/spec wiring."""
from __future__ import annotations

import sys
import types
import unittest

if "mcp" not in sys.modules:
    try:
        import mcp  # noqa: F401
    except ModuleNotFoundError:
        _mcp = types.ModuleType("mcp")
        _mcp_types = types.ModuleType("mcp.types")
        _mcp_types.McpError = RuntimeError
        _mcp.types = _mcp_types
        sys.modules["mcp"] = _mcp
        sys.modules["mcp.types"] = _mcp_types

from app.channel_catalog import supported_operation
from app.channel_registry import ChannelRegistry
from app.channel_specs import reference_limits
from app.providers.jimeng import JimengAdapter, MODELS


class JimengAdapterTests(unittest.TestCase):
    def test_capabilities_and_registry_allowlist(self):
        adapter = JimengAdapter()
        caps = adapter.capabilities()
        self.assertEqual(len(caps), 6)
        self.assertEqual({c["model"] for c in caps}, set(MODELS))
        reg = ChannelRegistry({}, env={"VIDEO_CHANNEL_ALLOW_UNVERIFIED": "jimeng"})
        self.assertIn("jimeng", reg.allow_unverified)
        self.assertTrue(supported_operation("jimeng", "video.generate", "seedance_2_6"))
        self.assertTrue(supported_operation("jimeng", "video.promote_sample", "kling_4_5_preview_promote"))

    def test_normalize_five_models_and_promote(self):
        adapter = JimengAdapter()
        sd26 = adapter.normalize(model="seedance_2_6", prompt="bamboo rain", duration_seconds=10, resolution="4k")
        self.assertEqual(sd26["parameters"]["mode"], "text_to_video")
        self.assertEqual(sd26["parameters"]["resolution"], "4k")

        hw = adapter.normalize(
            model="happy_wan",
            prompt="chase",
            duration_seconds=45,
            references={"images": [{"id": "1"}], "videos": [{"id": "v1"}], "audios": [{"id": "a1"}]},
        )
        self.assertEqual(hw["parameters"]["mode"], "reference_to_video")
        self.assertEqual(reference_limits("jimeng", "happy_wan")["total"], 70)

        with self.assertRaises(ValueError):
            adapter.normalize(
                model="kling_4_5_preview",
                prompt="test",
                mode="reference_to_video",
                references={"images": [{"id": "1"}]},
            )

        draft = adapter.normalize(
            model="kling_4_5_preview_draft",
            prompt="sword",
            duration_seconds=8,
            references={"images": [{"id": "1"}, {"id": "2"}]},
        )
        self.assertEqual(draft["parameters"]["mode"], "first_last_frame_to_video")
        self.assertEqual(draft["parameters"]["resolution"], "480p")

        with self.assertRaises(ValueError):
            adapter.normalize(model="kling_4_5_preview_promote")
        promo = adapter.normalize(
            model="kling_4_5_preview_promote",
            workflow_params={"source_video_task_id": "vt-sample-01"},
        )
        self.assertEqual(promo["operation"], "video.promote_sample")
        self.assertEqual(promo["parameters"]["resolution"], "1080p")


if __name__ == "__main__":
    unittest.main()
