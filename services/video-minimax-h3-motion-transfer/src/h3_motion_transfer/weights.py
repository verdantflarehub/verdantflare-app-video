"""Verify the mounted recipe weights before the worker accepts a GPU task."""
import json
from pathlib import Path

from .inputs import sha256


class WeightError(ValueError):
    def __init__(self, code, detail):
        self.code = code
        super().__init__(f"{code}: {detail}")


def verify_weights(root: Path, checkpoint: str, lora: str):
    recipe = json.loads(Path(__file__).with_name("weights.json").read_bytes())
    files = {item["path"]: item for item in recipe["weights"]}
    if f"diffusion_models/{checkpoint}" not in files or f"loras/{lora}" not in files:
        raise WeightError("RECIPE_NOT_READY", "checkpoint or LoRA outside the locked recipe")
    for name, record in files.items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
            raise WeightError("MODEL_WEIGHTS_MISSING", name)
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise WeightError("MODEL_DIGEST_MISMATCH", name)
    return recipe["recipe"]
