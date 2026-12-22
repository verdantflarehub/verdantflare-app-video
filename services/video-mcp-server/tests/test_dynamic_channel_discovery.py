"""Tests for generic dynamic Channel Provider v1 discovery without hardcoding channel names."""
from __future__ import annotations

import base64
from datetime import UTC, datetime
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from app.channel_catalog import project
from app.channel_registry import ChannelRegistry
from app.channel_tokens import get_channel_token


def _b64(val: str) -> str:
    return base64.b64encode(val.encode("utf-8")).decode("ascii")


class DynamicChannelDiscoveryTests(unittest.TestCase):
    def test_unknown_v1_channel_discovered_from_etcd_and_projected_to_catalog(self):
        scope = "scope-test-01"
        channel = "acme-video"
        origin = "http://acme-video-channel.verdantflare-app.svc.cluster.local:8000"
        token_val = "t" * 40
        now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")

        status_doc = {"schema_version": 1, "state": "enabled", "observed_at": now_iso}
        instance_doc = {
            "schema_version": 1,
            "service_identity": channel,
            "channel_id": channel,
            "generation": 1,
            "version": "1.0.0",
            "execution_url": origin,
            "types": ["video"],
            "capabilities": [
                {
                    "capability_id": "acme_v1_gen",
                    "model_id": "acme_v1",
                    "display_name": "Acme Video v1",
                    "operation": "video.generate",
                    "execution_state": "enabled",
                }
            ],
            "state": "enabled",
        }
        caps_doc = {
            "schema_version": 1,
            "channel_id": channel,
            "channel_name": "Acme Video",
            "version": "1.0.0",
            "capabilities": [
                {
                    "capability_id": "acme_v1_gen",
                    "type": "video",
                    "model_id": "acme_v1",
                    "display_name": "Acme Video v1",
                    "operation": "video.generate",
                    "execution_state": "enabled",
                    "parameter_schema": {
                        "type": "object",
                        "properties": {
                            "mode": {"enum": ["text_to_video"]},
                            "duration_seconds": {"type": "integer", "minimum": 4, "maximum": 10},
                            "resolution": {"enum": ["720p", "1080p"]},
                            "aspect_ratio": {"enum": ["16:9", "9:16"]},
                        },
                    },
                }
            ],
        }

        def etcd_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v3/auth/authenticate":
                return httpx.Response(200, json={"token": "etcd-tok"})
            if request.url.path == "/v3/kv/range":
                return httpx.Response(
                    200,
                    json={
                        "kvs": [
                            {
                                "key": _b64(f"/verdantflare/channels/v1/{scope}/{channel}/status"),
                                "value": _b64(json.dumps(status_doc)),
                                "lease": "101",
                            },
                            {
                                "key": _b64(f"/verdantflare/channels/v1/{scope}/{channel}/instances/inst-1"),
                                "value": _b64(json.dumps(instance_doc)),
                                "lease": "101",
                            },
                        ]
                    },
                )
            if request.url.path == "/v3/lease/timetolive":
                return httpx.Response(200, json={"TTL": "250"})
            return httpx.Response(404)

        reg = ChannelRegistry(
            {},
            env={
                "CHANNEL_DISCOVERY_ETCD_URL": "http://etcd.verdantflare-station.svc.cluster.local:2379",
                "CHANNEL_DISCOVERY_SCOPE_ID": scope,
                "ETCD_USERNAME": "reader",
                "ETCD_PASSWORD": "secret",
            },
            transport=httpx.MockTransport(etcd_handler),
        )
        snap = reg.snapshot()
        self.assertIn(channel, snap)
        self.assertTrue(snap[channel]["dynamic"])
        self.assertEqual(snap[channel]["execution_url"], origin)

        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, channel).write_text(token_val + "\n", encoding="utf-8")
            self.assertEqual(get_channel_token(channel, env={"VIDEO_CHANNEL_TOKENS_DIR": tmp}), token_val)

            class DummyCatalog:
                def snapshot(self):
                    return {"channels": [], "entries": []}

            class DummyExec:
                catalog = DummyCatalog()
                fal = type("F", (), {"gateway_url": "", "gateway_token": "", "connected": lambda self: False})()
                grok = type("G", (), {"channel_url": "", "channel_token": ""})()
                google = type("G", (), {"channel_url": "", "channel_token": ""})()
                higgsfield = type("H", (), {"url": "", "token": ""})()

            def fake_read_dir(ch, url, tok, **kwargs):
                if ch == channel and url == origin and tok == token_val:
                    return dict(caps_doc, state="available")
                return {"schema_version": 1, "channel_id": ch, "state": "unavailable", "capabilities": []}

            with (
                patch("app.channel_catalog.ChannelRegistry", return_value=reg),
                patch("app.channel_catalog.read_directory", side_effect=fake_read_dir),
                patch.dict("os.environ", {"VIDEO_CHANNEL_TOKENS_DIR": tmp}),
            ):
                result = project(DummyExec())

            ch_entry = next((c for c in result["channels"] if c["id"] == channel), None)
            self.assertIsNotNone(ch_entry)
            self.assertEqual(ch_entry["display_name"], "Acme Video")
            self.assertEqual(len(ch_entry["models"]), 1)
            self.assertEqual(ch_entry["models"][0]["model_id"], "acme_v1")
            exec_info = result["execution"][channel]["acme_v1_gen"]
            self.assertEqual(exec_info["state"], "enabled")
            self.assertTrue(exec_info["can_submit"])

    def test_image_only_dynamic_channel_is_ignored_by_video_registry(self):
        scope = "scope-test-02"
        channel = "midjourney"
        origin = "http://midjourney-channel.verdantflare-app.svc.cluster.local:8000"
        now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        status_doc = {"schema_version": 1, "state": "enabled", "observed_at": now_iso}
        instance_doc = {
            "schema_version": 1,
            "service_identity": channel,
            "channel_id": channel,
            "generation": 1,
            "version": "1.0.0",
            "execution_url": origin,
            "types": ["image"],
            "capabilities": [
                {
                    "capability_id": "mj_img",
                    "model_id": "mj-v8",
                    "display_name": "Midjourney v8",
                    "operation": "image.generate",
                    "execution_state": "enabled",
                }
            ],
            "state": "enabled",
        }

        def etcd_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v3/auth/authenticate":
                return httpx.Response(200, json={"token": "etcd-tok"})
            if request.url.path == "/v3/kv/range":
                return httpx.Response(
                    200,
                    json={
                        "kvs": [
                            {
                                "key": _b64(f"/verdantflare/channels/v1/{scope}/{channel}/status"),
                                "value": _b64(json.dumps(status_doc)),
                                "lease": "102",
                            },
                            {
                                "key": _b64(f"/verdantflare/channels/v1/{scope}/{channel}/instances/inst-1"),
                                "value": _b64(json.dumps(instance_doc)),
                                "lease": "102",
                            },
                        ]
                    },
                )
            if request.url.path == "/v3/lease/timetolive":
                return httpx.Response(200, json={"TTL": "250"})
            return httpx.Response(404)

        reg = ChannelRegistry(
            {},
            env={
                "CHANNEL_DISCOVERY_ETCD_URL": "http://etcd.verdantflare-station.svc.cluster.local:2379",
                "CHANNEL_DISCOVERY_SCOPE_ID": scope,
                "ETCD_USERNAME": "reader",
                "ETCD_PASSWORD": "secret",
            },
            transport=httpx.MockTransport(etcd_handler),
        )
        self.assertNotIn(channel, reg.snapshot())


if __name__ == "__main__":
    unittest.main()
