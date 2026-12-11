from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from h3_motion_transfer import weights


class MountedWeightsTests(unittest.TestCase):
    def test_incomplete_or_modified_mount_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            import hashlib
            for name in ("diffusion_models/base", "loras/flex"):
                target = root / name
                target.parent.mkdir()
                target.write_bytes(b"locked")
                entries.append({"path": name, "bytes": 6, "sha256": hashlib.sha256(b"locked").hexdigest()})
            (root / "weights.json").write_text(json.dumps({"recipe": "test", "weights": entries}))
            with patch.object(weights, "__file__", str(root / "weights.py")):
                self.assertEqual(weights.verify_weights(root, "base", "flex"), "test")
                (root / "loras/flex").write_bytes(b"edited")
                with self.assertRaisesRegex(ValueError, "MODEL_DIGEST_MISMATCH"):
                    weights.verify_weights(root, "base", "flex")
                (root / "loras/flex").unlink()
                with self.assertRaisesRegex(ValueError, "MODEL_WEIGHTS_MISSING"):
                    weights.verify_weights(root, "base", "flex")
