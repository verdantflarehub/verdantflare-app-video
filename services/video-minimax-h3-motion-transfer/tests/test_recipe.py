import json
import tempfile
import unittest
from pathlib import Path

from h3_motion_transfer import recipe


class MotionRecipeTests(unittest.TestCase):
    def test_hybrid_profile_passes_explicit_sampler_and_reference_order(self):
        manifest = json.loads(Path(recipe.__file__).with_name("weights.json").read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "models"
            for item in manifest["weights"]:
                target = models / item["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()
            checkpoint = "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors"
            lora = "pika_h3_flex_ref2va_v1_bf16.safetensors"
            character, scene, guide = [root / name for name in ("actor.png", "scene.png", "guide.mp4")]
            args, _ = recipe.render_command(root, models, checkpoint, lora, character, guide, scene, "", 7)
            for flag, expected in {"--checkpoint": checkpoint, "--sampler": "lcm", "--steps": "6",
                                   "--vram-budget": "auto", "--spark": "on", "--lora": lora + ":1.0:branch"}.items():
                self.assertEqual(args[args.index(flag) + 1], expected)
            self.assertIn("dit=int8", args)
            self.assertEqual(args[args.index("--window-frames") + 1], "345")
            refs = [args[i + 1] for i, flag in enumerate(args) if flag == "--ref"]
            self.assertEqual(refs, [str(character) + ":0.92mp", str(scene) + ":0.92mp", str(guide)])
