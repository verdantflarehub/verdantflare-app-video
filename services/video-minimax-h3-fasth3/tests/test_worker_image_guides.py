"""Exercise the actual worker boundary without a GPU or model download."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import httpx

from h3_fasth3 import omni
from h3_fasth3.errors import RuntimeErrorCode


class WorkerGuides(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "output.mp4"
        self.files = dict(images=[], audios=[], videos=[])
        for i in range(3):
            p = self.root / f"{i}.bin"
            p.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes([i]))
            self.files["images"].append(p)
        self.req = dict(seconds=5, target=dict(aspect_ratio="1:1"), prompt="rain", seed=42)
        self.geo = omni.canvas(self.req, self.files)

    @patch.object(omni, "probe", return_value={"streams": [dict(width=768, height=768)]})
    def test_final_form_detects_post_assembly_drift(self, probe):
        self.req["image_guides"] = [dict(image_index=i, frame_index=t)
                                   for i, t in [(2, 0), (1, 96), (2, 123)]]
        with omni.multipart(self.req, self.files, self.geo) as (data, files):
            for key, value in [("prompt", "different"), ("fps", "12"), ("num_frames", "123"),
                               ("size", "768x512"), ("num_inference_steps", "4"), ("seed", "43"),
                               ("timeline_guides", "[]"), ("timeline_guides", "{")]:
                with self.subTest(key=key), self.assertRaises(RuntimeErrorCode):
                    omni._verify_form(self.req, self.files, {**data, key: value}, files)
            for a, b in ((0, 1), (-1, -2)):
                swapped = files.copy()
                swapped[a], swapped[b] = files[b], files[a]
                with self.assertRaises(RuntimeErrorCode):
                    omni._verify_form(self.req, self.files, data, swapped)
            manifest = json.loads(data["timeline_guides"])
            manifest[-1]["image"]["upload_index"] = 1
            with self.assertRaisesRegex(RuntimeErrorCode, "timeline"):
                omni._verify_form(self.req, self.files, dict(data, timeline_guides=json.dumps(manifest)), files)

    def test_default(self):
        with omni.multipart(self.req, self.files, self.geo) as (data, uploads):
            self.assertNotIn("timeline_guides", data)
            self.assertEqual([k for k, _ in uploads], ["input_references"] * 3)
            self.assertEqual((data["seed"], data["num_frames"]), ("42", "124"))
        self.assertTrue(all(x[1].closed for _, x in uploads))

    @patch.object(omni, "probe", return_value={"streams": [dict(width=768, height=768)]})
    def test_mapping_and_reuse(self, probe):
        self.req["image_guides"] = [dict(image_index=i, frame_index=t)
                                   for i, t in [(2, 0), (1, 96), (2, 123)]]
        with omni.multipart(self.req, self.files, self.geo) as (data, uploads):
            keys = json.loads(data["timeline_guides"])
            self.assertEqual([(k["frame_index"], k["image"]["upload_index"]) for k in keys],
                             [(0, 0), (96, 1), (123, 0)])
            self.assertEqual([x[1].read()[-1] for k, x in uploads if k == "guide_files"], [2, 1])
            self.assertEqual(data["quality"], "lossless")

    @patch.object(omni, "probe", return_value={"streams": [dict(width=768, height=768)]})
    def test_first_frame_and_audio(self, probe):
        self.req.update(image_guidance="first_frame", audio_guidance="timeline")
        wav = self.root / "audio.bin"
        wav.write_bytes(b"RIFF1234WAVE")
        self.files["audios"].append(wav)
        probe.return_value["format"] = {"duration": "4"}
        with omni.multipart(self.req, self.files, self.geo) as (data, uploads):
            self.assertEqual(json.loads(data["timeline_guides"]), [
                dict(frame_index=0, image=dict(upload_index=0), audio=dict(upload_index=1))])

    @patch.object(omni, "service")
    @patch.object(omni, "probe", return_value={"streams": [dict(width=32, height=32)]})
    def test_bad_canvas_before_load(self, probe, service):
        self.req["image_guidance"] = "first_frame"
        with self.assertRaisesRegex(RuntimeErrorCode, "canvas_mismatch"):
            omni.run(self.req, self.files, self.out, self.fail)
        service.assert_not_called()

    @patch.object(omni.subprocess, "Popen")
    @patch.object(omni.httpx, "Client")
    def test_error_reaps_unresponsive_server(self, client, popen):
        proc = popen.return_value
        proc.poll.return_value = None
        proc.wait.side_effect = [subprocess.TimeoutExpired("vllm", 15), 0]
        http = client.return_value.__enter__.return_value
        http.get.return_value.status_code = 200
        http.stream.return_value.__enter__.return_value.status_code = 503
        with self.assertRaisesRegex(RuntimeErrorCode, "omni_http_503"):
            omni.run(self.req, self.files, self.out, lambda _: None)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()
        self.assertFalse(self.out.exists())

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_output_streams_and_atomic_publish(self):
        video = self.root / "clip.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=768x768:r=24",
                        "-f", "lavfi", "-i", "sine", "-frames:v", "124", "-t", "5.17",
                        "-c:v", "mpeg4", "-c:a", "aac", str(video)], check=True, timeout=30)
        payload = video.read_bytes()

        def handler(request):
            self.assertEqual(request.url.path, "/v1/videos/sync")
            self.assertIn(b'name="input_references"', request.read())
            return httpx.Response(200, content=payload)

        def client():
            return httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(handler))

        with patch.object(omni, "service", side_effect=client):
            result = omni.run(self.req, self.files, self.out, lambda _: None)
            self.assertEqual(result["content_sha256"], hashlib.sha256(payload).hexdigest())
            self.assertEqual(result["media"]["audio_codec"], "aac")
            self.req["seconds"] = 10
            with self.assertRaisesRegex(RuntimeErrorCode, "output_mismatch"):
                omni.run(self.req, self.files, self.out, lambda _: None)
            self.assertEqual(self.out.read_bytes(), payload)
            self.assertFalse(self.out.with_suffix(".partial.mp4").exists())
