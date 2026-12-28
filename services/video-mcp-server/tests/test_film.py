"""Offline: the checked request, loss of the client and two recovery boundaries."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from app import film, server
from app.artifact_output import uuid7


class FilmTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.project, self.attempt, self.draft = uuid7(), uuid7(), uuid7()
        self.asset = "art_" + "c"*32
        frame = dict(import_id="imp_"+"d"*32, artifact_id=self.asset, sha256="b"*64,
                     content_ref={k: uuid7() for k in ("store_id", "version_id", "artifact_id")}, image_task_id="imgtask-1")
        shot = dict(schema_version="vf.shot.nature/1", frame=frame, composition="A leaf.", movement="Still.",
                    beats=[dict(id="B1", start=0, end=144, action="Rain falls.")])
        spec = dict(**film.FIXED, duration_seconds=6, prompt="<Picture 1> A leaf. Still. Rain falls.", project_id=self.project,
                    idempotency_key="film-"+self.draft, references={"images":[dict(artifact_id=self.asset,purpose="first frame")]})
        self.state = dict(phase="approved", request=spec, shot=shot, input_digest="a"*64, attempt=self.attempt,
                          approval="approved preview", draft_id=self.draft)
        self.executor = Mock(artifacts=SimpleNamespace(root=Path(folder.name)))
        self.imported = dict(project_id=self.project, status="committed", import_id=frame["import_id"],
                             source_verification="station_artifact", image_task_id="imgtask-1",
                             source_content_ref=frame["content_ref"], sha256=frame["sha256"],
                             artifact=dict(artifact_id=self.asset, sha256=frame["sha256"]))
        self.executor.imports.status.return_value = self.imported
        refs = [dict(tag="<Picture 1>", artifact_id=self.asset)]
        self.preflight = Mock(return_value=SimpleNamespace(is_error=False, structured_content=dict(
            status="validated", input_digest="native", prompt=spec["prompt"], reference_mapping=refs,
            operator_app_id=film.operator_forward.ENGINE_CLUSTER, image_guidance="first_frame", resolved_output={"frames":158})))
        self.result = dict(project_id=self.project, task_id="vec-test", request_id=spec["idempotency_key"],
                           reference_mapping=refs, route=spec["route"], image_guidance="first_frame", status="succeeded")
        self.actor = dict(user_id=uuid7(), organization_id=uuid7())
        self.events = []
        self.auth = self.patch(film, "authorize", return_value=self.actor)
        self.patch(film, "project_call", side_effect=self.callback)
        self.forward = self.patch(film.operator_forward, "forward", return_value=self.result)
        self.patch(film.operator_forward, "status", return_value=self.result)
        self.upload = self.patch(film.film_archive, "archive", return_value={"media":{k: uuid7() for k in ("store_id", "artifact_id", "version_id")}, "sha256":"b"*64})

    def test_duration_and_beats_follow_approved_shot(self):
        def resolve():
            return film.checked_input(self.state, self.project, self.attempt, "a"*64, self.imported)
        self.assertEqual(resolve()["duration_seconds"], 6)
        shot = self.state["shot"]
        request = self.state["request"]
        shot["duration_seconds"] = 15
        shot["beats"][0]["end"] = 360
        with self.assertRaises(ValueError):
            resolve()
        request["duration_seconds"] = 15
        self.assertEqual(resolve()["duration_seconds"], 15)
        # H3 pads planned frames to the supported temporal grid.
        receipt = self.preflight.return_value
        with self.assertRaises(ValueError):
            film.check_preflight(request, receipt)
        receipt.structured_content["resolved_output"] = dict(frames=362, requested_seconds=15, fps=24)
        self.assertEqual(film.check_preflight(request, receipt)["resolved_output"]["frames"], 362)
        for duration, end in [(15, 144), (16, 384), (3, 72), (15.0, 360)]:
            shot["duration_seconds"] = request["duration_seconds"] = duration
            shot["beats"][0]["end"] = end
            with self.assertRaises(ValueError):
                resolve()

    def patch(self, target, attr, **kwargs):
        item = patch.object(target, attr, **kwargs)
        self.addCleanup(item.stop)
        return item.start()

    def callback(self, client, operation, project, actor, **kwargs):
        self.assertEqual((project, actor), (self.project, self.actor))
        if operation == "production_resolve":
            return deepcopy(self.state)
        self.events.append(kwargs)
        self.state.update(phase=kwargs["phase"], task_id=kwargs["task_id"], media=kwargs.get("media"), file_id=uuid7())
        return deepcopy(self.state)

    def submit(self, native="native", action="submit"):
        return film.start(self.executor, self.preflight, self.project, self.attempt, "a"*64, action, native)

    def test_fixed_approved_start(self):
        frame = self.state["shot"]["frame"]
        del frame["import_id"]
        fixed = frame["artifact_id"] = "vfa1_" + frame["content_ref"]["version_id"]
        self.state["request"]["references"]["images"][0]["artifact_id"] = fixed
        imported = dict(self.imported, artifact_id=fixed)
        bind = self.patch(film.image_source, "import_station", return_value=imported)
        receipt = self.submit(action="preflight")
        self.assertEqual(receipt["reference_mapping"], [dict(tag="<Picture 1>", artifact_id=fixed)])
        self.assertEqual(bind.call_args.kwargs["approved_frame"], frame)
        self.forward.assert_not_called()
        imported["image_task_id"] = "other"
        with self.assertRaisesRegex(ValueError, "image_source_mismatch"):
            self.submit()
        self.forward.assert_not_called()
        imported["image_task_id"] = frame["image_task_id"]
        self.submit()
        self.submit()
        self.forward.assert_called_once()
        self.assertEqual(self.forward.call_args.args[1]["references"]["images"][0]["artifact_id"], self.asset)
        self.assertEqual(self.state["request"]["references"]["images"][0]["artifact_id"], fixed)
        film.sync(self.executor)
        self.assertEqual(self.state["phase"], "submitted")

    def test_offline_collection_and_replay(self):
        self.assertEqual(self.submit(action="preflight")["status"], "validated")
        self.forward.assert_not_called()
        self.submit()
        self.assertEqual(self.submit()["task_id"], "vec-test")
        self.forward.assert_called_once()
        film.sync(self.executor)
        self.assertEqual(self.state["phase"], "submitted")
        with film.ledger(self.executor.artifacts) as db:
            db.execute("UPDATE film SET retry_after=0")
        # A restarted collector has no client state.
        restarted = Mock(artifacts=SimpleNamespace(root=self.executor.artifacts.root))
        restarted.tasks.is_record_nsfw.return_value = False
        self.patch(film.h3_history, "get", return_value=SimpleNamespace(
            project_id=self.project, video_task_id="vec-test", authority=self.actor,
            status="succeeded", provider_state={}))
        film.sync(restarted)
        self.assertEqual(self.state["phase"], "archived")
        received = self.submit()
        self.assertEqual(received["status"], "archived")
        self.assertEqual(received["artifact_id"], "vfa1_" + self.state["media"]["version_id"])
        self.assertNotIn("media", received)
        self.state["task_id"] = "vec-other"
        with self.assertRaisesRegex(ValueError, "film_readback_failed"):
            self.submit(action="status")
        self.forward.assert_called_once()
        self.upload.assert_called_once()
        self.assertEqual([e["phase"] for e in self.events], ["submitted","archived"])

    def test_uncertain_receipt_never_resubmits(self):
        self.forward.return_value = {}
        self.assertEqual(self.submit()["status"], "acceptance_unknown")
        self.submit()
        film.sync(self.executor)
        self.forward.assert_called_once()
        self.upload.assert_not_called()

    def test_wrong_role_cost_prompt_or_source(self):
        original = deepcopy(self.state)
        for k,v in (("route","grok"),("quality_profile","other"),("prompt","changed")):
            self.state["request"][k]=v
            with self.assertRaises(ValueError):
                self.submit()
            self.state=deepcopy(original)
        with self.assertRaises(ValueError):
            self.submit("wrong")
        self.imported["source_verification"]="caller_supplied"
        with self.assertRaises(ValueError):
            self.submit()
        self.forward.assert_not_called()

    def test_revoke_and_wrong_task(self):
        self.submit()
        self.auth.side_effect = PermissionError()
        film.sync(self.executor)
        self.assertFalse(self.events)
        with film.ledger(self.executor.artifacts) as db:
            db.execute("UPDATE film SET retry_after=0")
        self.auth.side_effect=None
        self.result["project_id"]=uuid7()
        film.sync(self.executor)
        self.assertFalse(self.events)
        self.upload.assert_not_called()

    def test_discovery(self):
        entry, = [t for t in server.registry.tools if t["name"]=="video.production_shoot"]
        self.assertIn("video.budget", entry["description"])
        self.assertIn("action=submit", entry["description"])
        self.assertNotIn("free H3", entry["description"])
        self.assertNotIn("prompt", entry["inputSchema"]["properties"])
        self.assertNotIn("model", entry["inputSchema"]["properties"])
