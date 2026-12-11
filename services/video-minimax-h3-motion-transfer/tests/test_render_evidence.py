import tempfile
import unittest
from pathlib import Path

from h3_motion_transfer.worker import render_evidence


class RenderEvidenceTests(unittest.TestCase):
    def test_clip_total_and_sampling_steps_do_not_report_a_window_count(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "render" / "raw.mp4"
            log = Path(directory) / "tela.log"
            clip = f"clip i=1/1 guide=guide.mp4 out={raw} hit=0\n"
            for extra, expected in [("schedule source=default steps=6", []),
                                    ("request windows=1", []),
                                    ("context_window windows=1 blend=average", [1]),
                                    ("context_window windows=2 blend=pin", [2]),
                                    ("context_window windows=1\ncontext_window windows=2", [1, 2])]:
                with self.subTest(extra=extra):
                    log.write_text(clip + extra, encoding="utf-8")
                    self.assertEqual(render_evidence(log, raw), {
                        "window_counts": expected, "output_reported": True,
                    })

            log.write_text(clip.replace(str(raw), str(raw) + ".partial"), encoding="utf-8")
            self.assertFalse(render_evidence(log, raw)["output_reported"])
