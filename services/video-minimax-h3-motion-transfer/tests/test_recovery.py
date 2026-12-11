import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from h3_motion_transfer.inputs import sha256
from h3_motion_transfer.supervisor import Supervisor
from h3_motion_transfer.tasks import TaskStore


class RecoveryTests(unittest.TestCase):
    def test_reopen_original_tasks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store = TaskStore(root)
            cases = ("complete", "changed", "cancelled", "missing", "queued")
            keys = {}
            for i, case in enumerate(cases):
                key = keys[case] = f"video_task_{i:032x}"
                store.submit({"idempotency_key": key})
                if case == "queued":
                    continue
                store.claim(key)
                if case == "missing":
                    continue
                work = root / key
                work.mkdir()
                receipt = {}
                for role in ("output", "comparison"):
                    path = work / (role + ".mp4")
                    path.write_bytes(role.encode())
                    receipt[role + "_sha256"] = sha256(path)
                (work / "receipt.json").write_text(json.dumps(receipt), encoding="utf8")
                if case == "changed":
                    (work / "comparison.mp4").write_bytes(b"changed")
                if case == "cancelled":
                    store.cancel(key)
            fence = Mock()
            worker = Supervisor(root, fence, {})
            with patch("subprocess.Popen", side_effect=AssertionError("unexpected sampling")):
                worker.recover()
                worker.recover()
            self.assertEqual(fence.seal_task_epoch.call_count, len(cases))
            for case, status in zip(cases, ("succeeded", "failed", "cancelled", "failed", "failed")):
                row = worker.store.status(keys[case])
                self.assertEqual(row["status"], status)
                self.assertTrue(row["worker_settled"])
                self.assertEqual("output_sha256" in row, case == "complete")
