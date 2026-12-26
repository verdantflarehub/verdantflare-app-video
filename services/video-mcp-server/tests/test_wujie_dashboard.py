"""Wujie dashboard contract, JSON media proxy, and multi-tenant isolation tests for Video MCP."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
from starlette.applications import Starlette
from starlette.testclient import TestClient

from app import __version__
from app.artifacts import ArtifactStore
from app.dashboard import Dashboard, build_wujie_dashboard_bundle
from app.executor import VideoExecutor
from app.server import BearerAuthMiddleware
from app.tasks import TaskStore


REPO_ROOT = Path(__file__).resolve().parents[4]
CHART_STUDIO_DIR = REPO_ROOT / "verdantflare-market" / "charts" / "video-mcp" / "studio"


def _paths_overlap(a: str, b: str) -> bool:
    sa = [seg for seg in a.strip("/").split("/") if seg]
    sb = [seg for seg in b.strip("/").split("/") if seg]
    if len(sa) != len(sb):
        return False
    for pa, pb in zip(sa, sb):
        if pa.startswith(":") or pb.startswith(":"):
            continue
        if pa != pb:
            return False
    return True


class TestVideoWujieDashboard(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.artifacts = ArtifactStore(self.root)
        self.tasks = TaskStore(self.root)
        self.executor = VideoExecutor(
            self.artifacts,
            self.tasks,
            httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"status": "ready"}))),
        )
        self.dashboard = Dashboard(self.executor)
        self.app = Starlette(routes=[*self.dashboard.routes()])
        self.app.state.tasks = self.tasks
        self.app.state.artifacts = self.artifacts
        self.app.add_middleware(BearerAuthMiddleware)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_internal_dashboard_auth_and_chart_digest_self_consistency(self) -> None:
        env = {
            "STUDIO_APP_VIDEO_MCP_TOKEN": "studio-video-secret",
            "VIDEO_MCP_BEARER_TOKEN": "legacy-video-secret",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            for path in (
                "/internal/dashboard/declaration",
                "/internal/dashboard/index",
                "/internal/dashboard/assets/index.html",
            ):
                r_unauth = self.client.get(path)
                self.assertEqual(r_unauth.status_code, 401)
                self.assertEqual(r_unauth.json().get("code"), "UNAUTHORIZED")

                r_query_bypass = self.client.get(f"{path}?token=studio-video-secret")
                self.assertEqual(r_query_bypass.status_code, 401)
                self.assertEqual(r_query_bypass.json().get("code"), "UNAUTHORIZED")

            headers_studio = {"Authorization": "Bearer studio-video-secret"}
            headers_legacy = {"Authorization": "Bearer legacy-video-secret"}

            r_decl = self.client.get("/internal/dashboard/declaration", headers=headers_studio)
            self.assertEqual(r_decl.status_code, 200)
            r_decl_legacy = self.client.get("/internal/dashboard/declaration", headers=headers_legacy)
            self.assertEqual(r_decl_legacy.status_code, 200)
            self.assertEqual(r_decl.content, r_decl_legacy.content)

            r_idx = self.client.get("/internal/dashboard/index", headers=headers_studio)
            self.assertEqual(r_idx.status_code, 200)

            decl = r_decl.json()
            idx = r_idx.json()
            self.assertEqual(decl["schemaVersion"], 1)
            self.assertEqual(decl["appId"], "video-mcp")
            self.assertEqual(decl["appVersion"], __version__)
            self.assertEqual(decl["dashboard"]["adapter"], "wujie")
            self.assertEqual(decl["dashboard"]["sdkMajor"], 1)
            self.assertEqual(decl["dashboard"]["entryRef"], "dashboard/index.html")
            self.assertEqual(decl["dashboard"]["appApiPolicyRef"], "video-mcp-dashboard-v1")
            self.assertEqual(decl["dashboard"]["requiredCapabilities"], ["app.request", "navigation.request"])
            self.assertEqual(decl["dashboard"]["optionalCapabilities"], ["navigation.openApp", "video.creation", "artifact.read"])

            computed_artifact_digest = "sha256:" + hashlib.sha256(r_idx.content).hexdigest()
            self.assertEqual(decl["dashboard"]["artifactDigest"], computed_artifact_digest)

            for rel_path, expected_sha in idx["files"].items():
                r_asset = self.client.get(f"/internal/dashboard/assets/{rel_path}", headers=headers_studio)
                self.assertEqual(r_asset.status_code, 200, rel_path)
                self.assertEqual(hashlib.sha256(r_asset.content).hexdigest(), expected_sha, rel_path)
                if rel_path == "index.html":
                    self.assertNotIn(b"/dashboard/frontend/assets/", r_asset.content)
                    self.assertIn(b"./assets/", r_asset.content)

            r_traversal = self.client.get("/internal/dashboard/assets/../pyproject.toml", headers=headers_studio)
            self.assertEqual(r_traversal.status_code, 404)

            if CHART_STUDIO_DIR.is_dir():
                chart_decl_bytes = (CHART_STUDIO_DIR / "dashboard-declaration.json").read_bytes()
                chart_idx_bytes = (CHART_STUDIO_DIR / "asset-index.json").read_bytes()
                # Market pins the last released bundle; compare bytes only at that version.
                if json.loads(chart_decl_bytes)["appVersion"] == __version__:
                    self.assertEqual(r_decl.content, chart_decl_bytes)
                    self.assertEqual(r_idx.content, chart_idx_bytes)
                else:
                    self.assertEqual(hashlib.sha256(chart_idx_bytes).hexdigest(),
                                     json.loads(chart_decl_bytes)["dashboard"]["artifactDigest"].removeprefix("sha256:"))
                reg = json.loads((CHART_STUDIO_DIR / "registration.json").read_text(encoding="utf-8"))
                self.assertEqual(reg["appApiPolicyRef"], decl["dashboard"]["appApiPolicyRef"])
                self.assertEqual(reg["backend"]["tokenEnv"], "STUDIO_APP_VIDEO_MCP_TOKEN")
                self.assertIn("navigation.openApp", reg["grants"])
                rules = reg["rules"]
                for i in range(len(rules)):
                    self.assertLessEqual(rules[i]["maxBody"], 1048576)
                    if rules[i]["method"] in {"GET", "DELETE"}:
                        self.assertEqual(rules[i]["maxBody"], 0)
                    for j in range(i + 1, len(rules)):
                        if rules[i]["method"] == rules[j]["method"]:
                            self.assertFalse(
                                _paths_overlap(rules[i]["path"], rules[j]["path"]),
                                f"Overlapping rules: {rules[i]} vs {rules[j]}",
                            )

    @mock.patch.dict(os.environ, {
        "STUDIO_APP_VIDEO_MCP_TOKEN": "studio-video-secret",
        "VIDEO_PROJECT_SERVICE_URL": "https://project.invalid",
        "VIDEO_PROJECT_SERVICE_TOKEN": "test-only",
    })
    def test_personal_history_rechecks_access_before_paging(self) -> None:
        def create(project):
            return self.tasks.create(
                project_id=project, idempotency_key=project, input_digest="sha256:" + project,
                runtime_task_id=project, status="failed", request={"prompt": project},
                authority={"organization_id": "org-a", "user_id": "alice"},
            )

        offline = False

        def project_open(request):
            self.assertEqual(request.url.path, "/internal/v1/project/open")
            project = json.loads(request.content)["project_id"]
            if offline and project == "private":
                return httpx.Response(503)
            allowed = project == "shared" or request.headers["X-User-Id"] == "alice"
            return httpx.Response(200 if allowed else 403)

        private = create("private")
        headers = {"Authorization": "Bearer studio-video-secret", "X-Station-Id": "station-1"}
        alice = {**headers, "X-Organization-Id": "org-a", "X-User-Id": "alice"}
        bob = {**alice, "X-User-Id": "bob"}
        with httpx.Client(transport=httpx.MockTransport(project_open)) as client, \
                mock.patch.object(self.executor, "client", client):
            offline = True
            with self.subTest("single authorization outage"):
                self.assertEqual(self.client.get("/api/tasks", headers=alice).status_code, 502)
            shared = create("shared")
            with self.subTest("parallel authorization outage"):
                self.assertEqual(self.client.post("/video/api/tasks/query", json={}, headers=alice).status_code, 502)
                self.assertEqual(self.client.get("/api/tasks/stats", headers=alice).status_code, 502)
            offline = False
            self.assertEqual(self.client.get("/api/tasks/stats", headers=alice).json()["total"], 2)
            self.assertEqual(self.client.get("/api/tasks/stats", headers=bob).json()["total"], 1)
            page = self.client.get("/api/tasks?limit=1", headers=bob).json()
            self.assertEqual(page["total"], 1)
            self.assertEqual(page["tasks"][0]["task_id"], shared.video_task_id)
            detail = "/api/tasks/" + private.video_task_id
            self.assertEqual(self.client.get(detail, headers=bob).status_code, 403)
            other = {**alice, "X-Organization-Id": "org-b"}
            self.assertEqual(self.client.get("/api/tasks", headers=other).json()["total"], 0)
            for path in ("/api/tasks", "/api/tasks/stats", detail):
                with self.subTest(path=path):
                    self.assertEqual(self.client.get(path, headers=headers).status_code, 403)
            with mock.patch.dict(os.environ, {"VIDEO_PROJECT_SERVICE_TOKEN": ""}):
                self.assertEqual(self.client.get("/api/tasks", headers=alice).status_code, 502)

    def test_wujie_json_media_and_multi_tenant_isolation(self) -> None:
        mp4_bytes = b"MP4-FIXTURE-PAYLOAD-" * 512
        png_bytes = b"\x89PNG\r\n\x1a\nREFERENCE-IMAGE-PAYLOAD"

        ref_art = self.artifacts.create_from_chunks(
            project_id="proj-a",
            operation="import",
            filename="ref.png",
            media_type="image/png",
            chunks=[png_bytes],
        )
        vid_art = self.artifacts.create_from_chunks(
            project_id="proj-a",
            operation="generate",
            filename="out.mp4",
            media_type="video/mp4",
            chunks=[mp4_bytes],
        )

        rec_ok = self.tasks.create(
            project_id="proj-a",
            idempotency_key="org-a-ok",
            input_digest="sha256:a1",
            runtime_task_id="rt-a1",
            status="succeeded",
            request={
                "prompt": "Ocean waves",
                "model": "minimax-h3",
                "duration_seconds": 5,
                "aspect_ratio": "16:9",
                "references": {"images": [{"artifact_id": ref_art.artifact_id, "purpose": "首帧参考"}]},
            },
        )
        self.tasks.update(
            rec_ok,
            artifact_id=vid_art.artifact_id,
            media={"width": 160, "height": 120, "frame_rate": 12},
            authority={"organization_id": "org-a", "user_id": "user-a"},
        )

        rec_failed_a = self.tasks.create(
            project_id="proj-a",
            idempotency_key="org-a-failed",
            input_digest="sha256:a2",
            runtime_task_id="rt-a2",
            status="failed",
            request={"prompt": "Failed org-a task"},
        )
        self.tasks.update(
            rec_failed_a,
            authority={"organization_id": "org-a", "user_id": "user-a"},
        )

        def fake_ffmpeg(cmd, **kwargs):
            Path(cmd[-1]).write_bytes(b"\xff\xd8\xff\xe0JFIF-wujie-test-frame\xff\xd9")
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        env = {"STUDIO_APP_VIDEO_MCP_TOKEN": "studio-video-secret"}
        with mock.patch.dict(os.environ, env, clear=False), mock.patch("app.dashboard.subprocess.run", side_effect=fake_ffmpeg):
            org_a_headers = {
                "Authorization": "Bearer studio-video-secret",
                "X-Organization-Id": "org-a",
                "X-User-Id": "user-a",
                "X-Station-Id": "station-1",
            }
            org_b_headers = {
                "Authorization": "Bearer studio-video-secret",
                "X-Organization-Id": "org-b",
                "X-User-Id": "user-b",
                "X-Station-Id": "station-1",
            }

            # Org A can query tasks, fetch JSON thumbnail, video chunk, and reference artifact chunk
            r_query_a = self.client.post(
                "/api/dashboard/query",
                headers=org_a_headers,
                json={"page": 1, "page_size": 24, "channel": "all", "project_id": "all", "status": "all", "q": ""},
            )
            self.assertEqual(r_query_a.status_code, 200)
            self.assertEqual(r_query_a.json()["total"], 2)
            self.assertNotIn("studio-video-secret", r_query_a.text)

            r_thumb = self.client.get(f"/api/tasks/{rec_ok.video_task_id}/thumbnail-json", headers=org_a_headers)
            self.assertEqual(r_thumb.status_code, 200)
            thumb_raw = base64.b64decode(r_thumb.json()["data_b64"])
            self.assertTrue(thumb_raw.startswith(b"\xff\xd8"))

            r_vchunk = self.client.get(f"/api/tasks/{rec_ok.video_task_id}/video-chunk/0", headers=org_a_headers)
            self.assertEqual(r_vchunk.status_code, 200)
            self.assertEqual(base64.b64decode(r_vchunk.json()["data_b64"]), mp4_bytes)

            r_achunk = self.client.get(f"/api/artifacts/{ref_art.artifact_id}/chunk/0", headers=org_a_headers)
            self.assertEqual(r_achunk.status_code, 200)
            self.assertEqual(base64.b64decode(r_achunk.json()["data_b64"]), png_bytes)

            # Org B cannot see, read, mutate, or clean up Org A's tasks or artifacts
            r_query_b = self.client.post(
                "/api/dashboard/query",
                headers=org_b_headers,
                json={"page": 1, "page_size": 24, "channel": "all", "project_id": "all", "status": "all", "q": ""},
            )
            self.assertEqual(r_query_b.status_code, 200)
            self.assertEqual(r_query_b.json()["total"], 0)

            r_tasks_b = self.client.post("/api/tasks/query", headers=org_b_headers, json={"limit": 50, "offset": 0})
            self.assertEqual(r_tasks_b.status_code, 200)
            self.assertEqual(r_tasks_b.json()["total"], 0)

            r_stats_b = self.client.get("/api/tasks/stats", headers=org_b_headers)
            self.assertEqual(r_stats_b.status_code, 200)
            self.assertEqual(r_stats_b.json()["total"], 0)

            for forbidden_get in (
                f"/api/tasks/{rec_ok.video_task_id}",
                f"/api/tasks/{rec_ok.video_task_id}/thumbnail-json",
                f"/api/tasks/{rec_ok.video_task_id}/video-chunk/0",
                f"/api/artifacts/{ref_art.artifact_id}/chunk/0",
            ):
                resp = self.client.get(forbidden_get, headers=org_b_headers)
                self.assertEqual(resp.status_code, 403, forbidden_get)
                self.assertEqual(resp.json().get("code"), "PERMISSION_DENIED", forbidden_get)

            for forbidden_post, payload in (
                (f"/api/tasks/{rec_ok.video_task_id}/title", {"title": "Hijacked"}),
                (f"/api/tasks/{rec_ok.video_task_id}/content-rating", {"action": "mark"}),
                (f"/api/tasks/{rec_ok.video_task_id}/delete", {}),
            ):
                resp = self.client.post(forbidden_post, headers=org_b_headers, json=payload)
                self.assertEqual(resp.status_code, 403, forbidden_post)
                self.assertEqual(resp.json().get("code"), "PERMISSION_DENIED", forbidden_post)

            r_cleanup_b = self.client.post(
                "/api/tasks/cleanup",
                headers=org_b_headers,
                json={"clean_unknown": True, "clean_failed": True},
            )
            self.assertEqual(r_cleanup_b.status_code, 200)
            self.assertEqual(r_cleanup_b.json()["cleaned_failed_count"], 0)
            # Confirm Org A's failed task was completely untouched
            self.assertEqual(self.tasks.get(rec_failed_a.video_task_id).status, "failed")


if __name__ == "__main__":
    unittest.main()
