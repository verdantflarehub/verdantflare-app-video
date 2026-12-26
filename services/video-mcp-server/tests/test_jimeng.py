"""Unit tests for Jimeng video channel provider and Video MCP catalog/spec/execution wiring."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import httpx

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

from app.artifacts import ArtifactStore
from app.channel_catalog import supported_operation
from app.channel_registry import ChannelRegistry
from app.channel_specs import external_routes, reference_limits
from app.providers.jimeng import JimengAdapter, MODELS
from app.tasks import TaskStore


class _DummyExecutor:
    def __init__(self, root: Path, *, allow_channel: bool = True):
        self.client = mock.MagicMock()
        self.artifacts = ArtifactStore(root / "artifacts")
        self.tasks = TaskStore(root / "tasks")
        self._allow_channel = allow_channel

    def require_channel(self, route: str, model: str) -> None:
        if not self._allow_channel:
            from app.channel_errors import ChannelError
            raise ChannelError("channel_unavailable", source=route, accepted=False)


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

    def test_external_routes_sync_configured_and_enabled_with_catalog(self):
        adapter = JimengAdapter()
        templates = adapter.capabilities()
        declaration = {
            "capability_id": "seedance_2_6",
            "model_id": "seedance_2_6",
            "display_name": "Seedance 2.6",
            "parameter_schema": {
                "type": "object",
                "properties": {
                    "mode": {"enum": ["text_to_video", "image_to_video", "first_last_frame_to_video", "reference_to_video"]},
                    "resolution": {"enum": ["720p", "1080p", "4k"]},
                    "aspect_ratio": {"enum": ["16:9", "9:16"]},
                    "duration_seconds": {"minimum": 4, "maximum": 30},
                },
            },
        }
        enabled_catalog = {
            "channel_capabilities": {"jimeng": {"capabilities": [declaration]}},
            "execution": {
                "jimeng": {
                    "seedance_2_6": {
                        "state": "enabled",
                        "route": "jimeng",
                        "model": "seedance_2_6",
                        "can_submit": True,
                        "capability_id": "seedance_2_6",
                    }
                }
            },
        }
        routes = external_routes(templates, enabled_catalog)
        self.assertEqual(len(routes), 1)
        self.assertTrue(routes[0]["configured"])
        self.assertTrue(routes[0]["enabled"])
        self.assertTrue(routes[0]["can_submit"])

        disabled_catalog = {
            "channel_capabilities": {"jimeng": {"capabilities": [declaration]}},
            "execution": {
                "jimeng": {
                    "seedance_2_6": {
                        "state": "adapter_disconnected",
                        "route": "jimeng",
                        "model": "seedance_2_6",
                        "can_submit": False,
                        "capability_id": "seedance_2_6",
                    }
                }
            },
        }
        routes_disabled = external_routes(templates, disabled_catalog)
        self.assertEqual(len(routes_disabled), 1)
        self.assertFalse(routes_disabled[0]["configured"])
        self.assertFalse(routes_disabled[0]["enabled"])
        self.assertFalse(routes_disabled[0]["can_submit"])

    def test_preflight_unconfigured_and_ready_with_mode_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            executor = _DummyExecutor(Path(tmp))
            frame_bytes = b"\x89PNG\r\n\x1a\nfake-first-frame"
            art = executor.artifacts.create_from_chunks(
                project_id="proj_s03",
                operation="video.import",
                filename="dy03.png",
                media_type="image/png",
                chunks=(frame_bytes,),
            )

            # 1. Unconfigured endpoint returns explicit blocked reason
            adapter_unconf = JimengAdapter(executor)
            with mock.patch("app.providers.jimeng.authorize", return_value={"user_id": "u1", "organization_id": "org1"}), \
                 mock.patch.object(adapter_unconf, "_resolve_endpoint", return_value=("", "")):
                blocked = adapter_unconf.preflight(
                    project_id="proj_s03",
                    prompt="S03 shot",
                    model="seedance_2_6",
                    duration_seconds=4,
                    aspect_ratio="16:9",
                    resolution="720p",
                    references={"images": [{"artifact_id": art.artifact_id, "purpose": "first_frame"}]},
                )
            self.assertEqual(blocked["status"], "blocked")
            self.assertFalse(blocked["can_submit"])
            self.assertEqual(blocked["blocked_reason"], "channel_not_configured")

            # 2. Healthy gateway validates both explicit and inferred image_to_video
            def handler(request: httpx.Request) -> httpx.Response:
                self.assertEqual(request.url.path, "/health")
                return httpx.Response(200, json={"status": "ok", "authorized": True})

            adapter = JimengAdapter(executor, transport=httpx.MockTransport(handler))
            adapter.url = "http://jimeng.local:8000"
            adapter.token = "t" * 32
            with mock.patch("app.providers.jimeng.authorize", return_value={"user_id": "u1", "organization_id": "org1"}):
                ok = adapter.preflight(
                    project_id="proj_s03",
                    prompt="S03 shot",
                    model="seedance_2_6",
                    mode=None,
                    duration_seconds=4,
                    aspect_ratio="16:9",
                    resolution="720p",
                    references={"images": [{"artifact_id": art.artifact_id, "purpose": "first_frame"}]},
                )
            self.assertEqual(ok["status"], "validated")
            self.assertTrue(ok["can_submit"])
            self.assertEqual(ok["resolved_output"]["mode"], "image_to_video")
            self.assertEqual(ok["resolved_output"]["resolution"], "720p")
            self.assertEqual(ok["resolved_output"]["duration_seconds"], 4)

    def test_generate_idempotent_status_and_result_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            executor = _DummyExecutor(Path(tmp))
            frame_bytes = b"\x89PNG\r\n\x1a\nfirst-frame-data"
            mp4_bytes = b"\x00\x00\x00\x18ftypmp42fake-mp4-video-bytes"
            art = executor.artifacts.create_from_chunks(
                project_id="proj_s03",
                operation="video.import",
                filename="dy03.png",
                media_type="image/png",
                chunks=(frame_bytes,),
            )

            submitted_bodies: list[dict] = []

            def handler(request: httpx.Request) -> httpx.Response:
                if request.method == "POST" and request.url.path == "/v1/calls":
                    body = json.loads(request.content.decode("utf-8"))
                    submitted_bodies.append(body)
                    return httpx.Response(
                        200,
                        json={
                            "call_id": "jm_0123456789abcdef",
                            "state": "accepted",
                            "accepted": 1,
                            "submit_id": "sub-1",
                        },
                    )
                if request.method == "GET" and request.url.path == "/v1/calls/jm_0123456789abcdef":
                    return httpx.Response(
                        200,
                        json={
                            "call_id": "jm_0123456789abcdef",
                            "state": "succeeded",
                            "accepted": 1,
                            "resource_id": "res-1",
                        },
                    )
                if request.method == "GET" and request.url.path == "/v1/calls/jm_0123456789abcdef/result":
                    return httpx.Response(200, content=mp4_bytes, headers={"content-type": "video/mp4"})
                return httpx.Response(404)

            adapter = JimengAdapter(executor, transport=httpx.MockTransport(handler))
            adapter.url = "http://jimeng.local:8000"
            adapter.token = "t" * 32
            actor = {"user_id": "u1", "organization_id": "org1"}

            with mock.patch("app.providers.jimeng.authorize", return_value=actor), \
                 mock.patch("app.providers.jimeng._probe_video", return_value={"width": 1280, "height": 720, "duration_ms": 4000}):
                first = adapter.generate(
                    project_id="proj_s03",
                    idempotency_key="tlbb-s03-dy-03-jimeng-sd26-720-r1",
                    model="seedance_2_6",
                    prompt="S03 shot",
                    mode="image_to_video",
                    resolution="720p",
                    duration_seconds=4,
                    aspect_ratio="16:9",
                    references={"images": [{"artifact_id": art.artifact_id, "purpose": "first_frame"}]},
                )
                second = adapter.generate(
                    project_id="proj_s03",
                    idempotency_key="tlbb-s03-dy-03-jimeng-sd26-720-r1",
                    model="seedance_2_6",
                    prompt="S03 shot",
                    mode="image_to_video",
                    resolution="720p",
                    duration_seconds=4,
                    aspect_ratio="16:9",
                    references={"images": [{"artifact_id": art.artifact_id, "purpose": "first_frame"}]},
                )
                self.assertEqual(first.video_task_id, second.video_task_id)
                self.assertEqual(first.service, "jimeng")
                self.assertEqual(
                    first.request["references"],
                    {"images": [{"artifact_id": art.artifact_id, "purpose": "first_frame"}], "videos": [], "audios": []},
                )
                self.assertEqual(len(submitted_bodies), 1)
                sent = submitted_bodies[0]
                self.assertEqual(sent["model_id"], "seedance_2_6")
                self.assertEqual(sent["parameters"]["resolution"], "720p")
                self.assertEqual(sent["parameters"]["duration_seconds"], 4)
                self.assertEqual(sent["parameters"]["mode"], "image_to_video")
                self.assertEqual(
                    base64.b64decode(sent["references"]["images"][0]["data_base64"]),
                    frame_bytes,
                )

                done = adapter.result(first)
                self.assertEqual(done.status, "succeeded")
                self.assertTrue(done.artifact_id)
                self.assertIs(done.provider_state["archive_on_result"], True)
                self.assertIs(done.provider_state["auto_archive"], True)
                self.assertEqual(done.media["width"], 1280)
                self.assertEqual(done.media["height"], 720)
                self.assertEqual(done.media["sha256"], hashlib.sha256(mp4_bytes).hexdigest())
                saved = executor.artifacts.get(done.artifact_id, "proj_s03")
                self.assertEqual(executor.artifacts.content_path(saved).read_bytes(), mp4_bytes)

    def test_dashboard_presentation_for_jimeng_and_h3_history_timing(self):
        from app.dashboard import public_task
        from app.h3_history import _project
        from app.tasks import TaskRecord, TaskStore

        catalog = {
            "channels": [
                {
                    "id": "jimeng",
                    "display_name": "即梦",
                    "models": [
                        {
                            "id": "video.generate.seedance_2_6",
                            "model_id": "seedance_2_6",
                            "upstream_model_id": "seedance_2_6",
                            "display_name": "SD2.6",
                        }
                    ],
                }
            ],
            "execution": {
                "jimeng": {
                    "video.generate.seedance_2_6": {"model": "seedance_2_6", "state": "enabled", "can_submit": True}
                }
            },
        }
        # Legacy nested-parameters Jimeng record should still render full metadata
        rec = TaskRecord(
            video_task_id="video_task_0123456789abcdef0123456789abcdef",
            service="jimeng",
            runtime_route="jimeng",
            project_id="proj_s03",
            idempotency_key="k1",
            input_digest="sha256:abc",
            request={
                "route": "jimeng",
                "model": "seedance_2_6",
                "parameters": {
                    "prompt": "段誉单图起拍",
                    "mode": "image_to_video",
                    "resolution": "720p",
                    "aspect_ratio": "16:9",
                    "duration_seconds": 4,
                },
            },
            runtime_task_id="jm_123",
            status="succeeded",
            created_at="2026-12-22T17:29:43+00:00",
            updated_at="2026-12-22T17:33:22+00:00",
            completed_at="2026-12-22T17:33:22+00:00",
        )
        pub = public_task(rec, catalog=catalog)
        self.assertTrue(pub["presentation"]["is_generation"])
        self.assertEqual(pub["presentation"]["channel_label"], "即梦")
        self.assertEqual(pub["presentation"]["channel_icon"], "jimeng")
        self.assertEqual(pub["presentation"]["model_label"], "SD2.6")
        self.assertEqual(pub["presentation"]["generation_code"], "I2V")
        self.assertEqual(pub["prompt"], "段誉单图起拍")
        self.assertEqual(pub["resolution"], "720p")
        self.assertEqual(pub["duration_seconds"], 4)
        self.assertEqual(pub["aspect_ratio"], "16:9")

        # Operator H3 history task should carry completed_at so total_seconds is populated
        h3_raw = {
            "taskId": "vec-20261223013231-0001",
            "organizationId": "org1",
            "userId": "u1",
            "projectId": "proj1",
            "appId": "video-engine-cluster",
            "tool": "videoh3.generate",
            "route": "h3-fasth3",
            "status": "succeeded",
            "stage": "completed",
            "createdAt": "2026-12-22T17:32:31+00:00",
            "updatedAt": "2026-12-22T17:34:11+00:00",
            "params": {"prompt": "paper boat", "duration_seconds": 4, "aspect_ratio": "16:9"},
        }
        h3_rec = _project(h3_raw, "org1", "u1", "", "")
        self.assertIsNotNone(h3_rec)
        timed = TaskStore.with_timing(h3_rec)
        self.assertEqual(timed.timing["total_seconds"], 100.0)

    def test_dashboard_detail_returns_references_for_new_and_legacy_jimeng_tasks(self):
        from app.artifacts import ArtifactStore
        from app.dashboard import Dashboard
        from app.tasks import TaskStore

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = TaskStore(root / "tasks")
            artifacts = ArtifactStore(root / "artifacts")
            frame_bytes = b"\x89PNG\r\n\x1a\nfirst-frame"
            art = artifacts.create_from_chunks(
                project_id="proj_s03",
                operation="reference.upload",
                filename="s03_first_frame.png",
                media_type="image/png",
                chunks=(frame_bytes,),
                expected_sha256=hashlib.sha256(frame_bytes).hexdigest(),
            )
            legacy_rec = tasks.create(
                project_id="proj_s03",
                idempotency_key="legacy-jimeng-ref-1",
                input_digest="sha256:legacy",
                request={
                    "route": "jimeng",
                    "model": "seedance_2_6",
                    "prompt": "段誉单图起拍",
                    "mode": "image_to_video",
                    "reference_mapping": [
                        {
                            "role": "images",
                            "artifact_id": art.artifact_id,
                            "purpose": "first_frame",
                            "sha256": art.sha256,
                            "size": art.size,
                        }
                    ],
                },
                runtime_task_id="jm_legacy_1",
                status="succeeded",
                runtime_route="jimeng",
            )
            new_rec = tasks.create(
                project_id="proj_s03",
                idempotency_key="new-jimeng-ref-1",
                input_digest="sha256:new",
                request={
                    "route": "jimeng",
                    "model": "seedance_2_6",
                    "prompt": "段誉单图起拍",
                    "mode": "image_to_video",
                    "references": {
                        "images": [{"artifact_id": art.artifact_id, "purpose": "first_frame"}],
                        "videos": [],
                        "audios": [],
                    },
                    "reference_mapping": [
                        {
                            "role": "images",
                            "artifact_id": art.artifact_id,
                            "purpose": "first_frame",
                            "sha256": art.sha256,
                            "size": art.size,
                        }
                    ],
                },
                runtime_task_id="jm_new_1",
                status="succeeded",
                runtime_route="jimeng",
            )
            executor = types.SimpleNamespace(
                tasks=tasks,
                artifacts=artifacts,
                ratings=None,
                client=None,
                runtime_version="test",
            )
            dash = Dashboard(executor)
            with mock.patch.object(dash, "_authorize_record_for_caller", return_value=None), \
                 mock.patch.object(dash, "_public_task", return_value={"video_task_id": "t", "service": "jimeng"}):
                legacy_detail = dash.detail(legacy_rec.video_task_id)
                new_detail = dash.detail(new_rec.video_task_id)

            for detail in (legacy_detail, new_detail):
                self.assertEqual(len(detail["references"]), 1)
                ref = detail["references"][0]
                self.assertEqual(ref["kind"], "images")
                self.assertEqual(ref["purpose"], "first_frame")
                self.assertEqual(ref["artifact_id"], art.artifact_id)
                self.assertEqual(ref["filename"], "s03_first_frame.png")

            # Also verify _find_owning_task_for_artifact finds legacy reference_mapping-only tasks
            legacy_only_tasks = TaskStore(root / "tasks_legacy_only")
            legacy_only_rec = legacy_only_tasks.create(
                project_id="proj_s03",
                idempotency_key="legacy-only-ref-1",
                input_digest="sha256:legacy-only",
                request={
                    "route": "jimeng",
                    "model": "seedance_2_6",
                    "reference_mapping": [
                        {"role": "images", "artifact_id": art.artifact_id, "purpose": "first_frame"}
                    ],
                },
                runtime_task_id="jm_legacy_only",
                status="succeeded",
                runtime_route="jimeng",
            )
            owner = dash._find_owning_task_for_artifact(legacy_only_tasks, art.artifact_id)
            self.assertIsNotNone(owner)
            self.assertEqual(owner.video_task_id, legacy_only_rec.video_task_id)


if __name__ == "__main__":
    unittest.main()
