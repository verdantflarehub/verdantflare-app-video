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

            outfit = root / "outfit.png"
            for supplied_scene in (None, scene):
                job = root / ("source-room" if supplied_scene is None else "scene-reference")
                job.mkdir()
                argv, _ = recipe.render_command(job, models, checkpoint, lora, character, guide,
                                                supplied_scene, "", 7, outfit=outfit)
                prompt = (job / "prompt.txt").read_text(encoding="utf-8")
                self.assertIn("face and hair fully_preserved from <Picture 1>", prompt)
                self.assertIn("build, proportions, clothing silhouette, sleeve length, fabric pattern "
                              "and shoes fully_preserved from <Picture 2>", prompt)
                scene_instruction = ("lighting from <Video 1>" if supplied_scene is None else
                                     "Use <Picture 3> for the setting and lighting")
                self.assertIn(scene_instruction, prompt)
                ordered = [argv[i + 1] for i, flag in enumerate(argv) if flag == "--ref"]
                images = [character, outfit] if supplied_scene is None else [character, outfit, scene]
                self.assertEqual(ordered, [str(p) + ":0.92mp" for p in images] + [str(guide)])
