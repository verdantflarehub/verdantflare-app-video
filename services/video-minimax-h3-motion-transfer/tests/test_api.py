"""Exercise the operator's actual HTTP paths against durable worker receipts."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import httpx

from h3_motion_transfer.api import create_app
from h3_motion_transfer.tasks import TaskStore


class WorkerHTTPTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.supervisor = Mock()
        self.store = self.supervisor.store = TaskStore(self.root)
        self.supervisor.submit.side_effect = lambda body, headers: self.store.submit(body)
        self.client = httpx.AsyncClient(base_url="http://worker", transport=httpx.ASGITransport(
            app=create_app(self.supervisor, self.root)))
        self.addAsyncCleanup(self.client.aclose)
        self.key = "video_task_" + "1" * 32
        self.prefix = "/v1/motion-transfer"
        self.task = self.prefix + "/" + self.key

    async def test_two_files_require_matching_terminal_receipt(self):
        await self.client.post(self.prefix, json={"idempotency_key": self.key})
        self.assertEqual((await self.client.get(self.task + "/preview")).status_code, 409)
        self.store.claim(self.key)
        directory = self.root / self.key
        directory.mkdir()
        receipt = {}
        for role in ("output", "comparison"):
            data = role.encode()
            (directory / (role + ".mp4")).write_bytes(data)
            receipt[role + "_sha256"] = hashlib.sha256(data).hexdigest()
        self.store.finish(self.key, receipt)
        self.assertEqual((await self.client.get(self.task + "/content")).content, b"output")
        self.assertEqual((await self.client.get(self.task + "/preview")).content, b"comparison")
        (directory / "comparison.mp4").write_bytes(b"changed")
        self.assertEqual((await self.client.get(self.task + "/preview")).status_code, 409)

    async def test_submit_rejections_and_original_task_cancel(self):
        self.assertEqual((await self.client.post(self.prefix, content=b"x" * 65537)).status_code, 413)
        self.supervisor.submit.assert_not_called()
        self.supervisor.submit.side_effect = PermissionError("invalid grant")
        self.assertEqual((await self.client.post(self.prefix, json={"idempotency_key": self.key})).status_code, 403)
        self.assertEqual((await self.client.get(self.task)).status_code, 404)
        self.store.submit({"idempotency_key": self.key})
        self.assertEqual((await self.client.post(self.task + "/cancel")).json()["status"], "cancelled")
        self.assertEqual((await self.client.get(self.task)).json()["id"], self.key)
