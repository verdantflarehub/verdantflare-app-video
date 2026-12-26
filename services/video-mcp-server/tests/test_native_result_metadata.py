from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from app import server


class NativeResultMetadataTests(unittest.TestCase):
    def test_unarchived_native_result_cannot_escape(self):
        task_id, artifact_id = "video_task_" + "a" * 32, "art_" + "b" * 32
        record = SimpleNamespace(video_task_id=task_id, artifact_id=artifact_id,
            project_id="project-test", status="succeeded", service="google", runtime_route="google",
            request={"model": "gemini-omni-1.2-flash"}, runtime_version="0.1.27", input_digest="input",
            media={"sha256": "stale", "size": 1, "duration_seconds": 4}, delivery=None)
        tasks, artifacts = MagicMock(), MagicMock()
        tasks.get.return_value = record
        artifacts.get.return_value = SimpleNamespace(artifact_id=artifact_id, sha256="c" * 64, size=9000)
        artifacts.download_path.return_value = f"/artifacts/{artifact_id}/content"
        with patch.object(server, "_active_tasks", return_value=tasks), \
                patch.object(server, "_active_artifacts", return_value=artifacts), \
                patch.object(server, "_is_task_nsfw", return_value=False), \
                patch.object(server.titles, "project", return_value={}), \
                patch.object(server.executor, "result") as resume:
            result = server.video_result(video_task_id=task_id).structured_content
        self.assertEqual(result["error"]["code"], "result_not_ready")
        artifacts.get.assert_not_called()
        artifacts.download_path.assert_not_called()
        resume.assert_not_called()
