import asyncio
import json
from pathlib import Path
from unittest.mock import Mock, patch

from app import operator_forward, server


def query(tool, **args):
    body = {"tool": tool, "arguments": {"project_id": "prj", **args}}
    return asyncio.run(server.mcp.call_tool("video.budget", body)).structured_content


def test_operator_specs():
    cases = json.loads(Path(__file__).with_name("operator_budget_cases.json").read_text(encoding="utf8"))
    executor = Mock()
    with (patch.object(server, "authorize", return_value={}) as auth,
          patch.object(server, "executor", executor),
          patch.object(operator_forward, "operator_url", return_value="http://operator.invalid"),
          patch.object(operator_forward, "forward", side_effect=AssertionError("submitted"))):
        for case in cases:
            args = case["args"]
            if case["source"] == "tela":
                args = {"arguments": args}
            quote = query(case["tool"], **args)
            assert quote["status"] == "unknown" and quote["reason"] == "rate_unknown", case["tool"]
            assert quote["items"] == [dict(source=case["source"], unit=None, amount=None)]
            assert quote["points"] is None
            def internal_url(owner):
                return f"http://{owner}-control.verdantflare-app.svc.cluster.local:8080/mcp"
            with patch.object(operator_forward, "operator_url", side_effect=internal_url):
                local = query(case["tool"], **args)
                assert local["status"] == "free" and local["items"] == [], case["tool"]
                assert local["points"] is None and local["reason"] is None
            assert case["basis"].items() <= quote["basis"].items()
            assert "private" not in json.dumps(quote) and "vfa1_" not in json.dumps(quote)
            auth.assert_called_with(executor.client, "prj", require_write=True)
        assert not executor.mock_calls


def h3_refs():
    return {"images": [dict(artifact_id="vfa1_01234567-89ab-7def-8123-456789abcdef", purpose="subject")]}


def test_h3_options_are_not_silently_dropped_before_operator_forwarding():
    from app import budget, reference_inputs
    executor = Mock(runtime_route="h3-fasth3")
    executor._service_for_route.side_effect = lambda route: route
    args = dict(model="minimax-h3-ref2va", prompt="private", duration_seconds=5,
                aspect_ratio="16:9", references=h3_refs())
    options = [(key, {"workflow_params": {key: None}}) for key in budget.LIMITS]
    options += [(key, {key: value}) for key, value in (
        ("workflow_params", {}), ("resolution", "720p"), ("channel_account_id", "private"),
        ("upscale", "1080p"))]
    with (patch.object(server, "executor", executor),
          patch.object(server, "authorize", return_value={}) as auth,
          patch.object(operator_forward, "operator_url", return_value="http://video-engine-cluster-control:8080/mcp"),
          patch.object(operator_forward, "forward", side_effect=AssertionError("submitted")),
          patch.object(reference_inputs, "bind", side_effect=AssertionError("bound media"))):
        for route in ("h3-fasth3", "h3-singularity", "h3", "local", "h3-vdn", "h3-sol", None):
            request = dict(args, route=route) if route else args
            for tool in ("video.create", "video.generate", "video.preflight"):
                if tool == "video.generate" and not route:
                    continue
                for key, fields in options:
                    if tool != "video.preflight":
                        result = query(tool, **request, **fields)
                        assert result["error"]["field"] == (key if key in budget.LIMITS else "arguments." + key)
                        assert result["error"]["code"] == ("unsupported_parameter" if key in budget.LIMITS else "invalid_argument")
                    body = dict(request, project_id="prj", **fields)
                    if tool != "video.preflight":
                        body["idempotency_key"] = "original"
                    reply = asyncio.run(server.mcp.call_tool(tool, body))
                    assert reply.is_error and reply.structured_content["error"]["field"] == key
                    assert reply.structured_content["error"]["code"] == "unsupported_parameter"
                    assert "private" not in json.dumps(reply.structured_content)
        auth.side_effect = PermissionError()
        assert query("video.create", **args, workflow_params={"budget_limit": 1}) == {
            "error": {"code": "project_access_denied"}}


def test_direct_h3_quote_checks_worker_specs_without_reading_media():
    executor = Mock()
    executor.runtime_routes = {"h3-fasth3": {"url": "http://video-minimax-h3-fasth3:8000"},
                               "h3-vdn": {"url": "http://video-minimax-h3-vdn:8000"}}
    args = dict(prompt="private", references=h3_refs(), route="h3-fasth3")
    with (patch.object(server, "authorize", return_value={}), patch.object(server, "executor", executor),
          patch.object(operator_forward, "operator_url", return_value="")):
        for key, value in [("model", "other"), ("duration_seconds", 3), ("duration_seconds", 16),
                           ("aspect_ratio", "5:1"), ("quality_profile", "du-0"), ("references", {}),
                           ("resolution", "4k"), ("mode", "text_to_video"), ("audio_guidance", "timeline")]:
            result = query("video.create", **{**args, key: value})
            assert result["error"]["field"] == "arguments." + key
        for seconds in (4, 15):
            assert query("video.create", **args, duration_seconds=seconds)["status"] == "free"
        legacy = dict(args, route="h3-vdn", aspect_ratio="9:16")
        assert query("video.create", **legacy, duration_seconds=4)["error"]["field"] == "arguments.duration_seconds"
        assert query("video.create", **legacy, duration_seconds=5)["status"] == "free"
        with patch.object(operator_forward, "operator_url", return_value="http://video-engine-cluster-control:8080/mcp"):
            assert query("video.create", **args, duration_seconds=20)["status"] == "free"
            guided = dict(args, image_guides=[dict(image_index=0, frame_index=123)])
            assert query("video.create", **guided)["status"] == "free"
            assert query("video.create", **guided, duration_seconds=16)["error"]["field"] == "arguments.duration_seconds"
            for index, frame in ((1, 0), (0, 124)):
                guided["image_guides"] = [dict(image_index=index, frame_index=frame)]
                assert query("video.create", **guided)["error"]["field"] == "arguments.image_guides"
            assert query("video.create", **args, audio_guidance="timeline")["error"]["field"] == "arguments.audio_guidance"
        assert not executor.mock_calls


def test_fixed_operator_budget_options():
    src = "vfa1_01990000-0000-7000-8000-000000000001"
    ref = "vfa1_01990000-0000-7000-8000-000000000002"
    inputs = dict(source_artifact_id=src, character_image_artifact_id=ref)
    executor = Mock()
    with (patch.object(server, "authorize", return_value={}),
          patch.object(server, "executor", executor),
          patch("app.tela_inputs.resolve", side_effect=AssertionError("fetched media")),
          patch.object(operator_forward, "forward", side_effect=AssertionError("submitted")),
          patch.object(operator_forward, "operator_url", return_value="https://external.invalid")):
        for name, args, invalid in (
            ("motion_transfer", inputs, dict(audio_mode="bad", character_image_artifact_id="bad")),
            ("character_swap", dict(inputs, prompt="private", lora_strength=1.2),
             dict(prompt="<Picture 2>", lora_strength=2, seed_mode="random", turbo_variant="bad",
                  character_lora_version="bad")),
            ("lipsync", dict(source_video_artifact_id=src, audio_artifact_id=ref),
             dict(audio_artifact_id="bad", guidance_scale=4, inference_steps=51, audio_mix_mode="bad")),
        ):
            for suffix in (("",) if name == "motion_transfer" else ("", ".generate")):
                tool = "video." + name + suffix
                result = query(tool, **args, seed=2**31-1)
                assert result["status"] == "unknown"
                assert all(s not in json.dumps(result) for s in ("private", "seed", "vfa1_"))
                for field, value in [*invalid.items(), ("seed", -1), ("seed", 2**31)]:
                    error = query(tool, **{**args, field: value})["error"]
                    # The shared media guard rejects malformed references before tool validation.
                    expected = "parameters" if field.endswith("_artifact_id") else field
                    assert error == {"code": "invalid_argument", "field": "arguments." + expected}
        assert not executor.mock_calls


def test_invalid_operator_specs():
    with (patch.object(server, "authorize", return_value={}),
          patch.object(operator_forward, "operator_url", return_value="http://operator.invalid")):
        for tool, args in [
            ("create", dict(route="h3-fasth3", prompt="private", duration_seconds=21)),
            ("interpolate", dict(source_artifact_id="src", target_fps_den=0)),
            ("depth", dict(source_artifact_id="src", output_format="private")),
            ("motion_transfer", dict(source_artifact_id="src", character_image_artifact_id="img", quality_preset="private")),
            ("lipsync", dict(source_video_artifact_id="src", audio_artifact_id="a", inference_steps=51)),
            ("tela.render", dict(arguments={"project_id": "other"})),
        ]:
            assert query("video." + tool, **args)["error"]["code"] == "invalid_argument"
        assert query("video.tela.render", arguments={"points": None})["error"]["code"] == "unsupported_parameter"


def test_production_quote_distinguishes_project_and_preflight_digests():
    fixed = dict(project_id="01990000-0000-7000-8000-000000000001",
                 attempt="01990000-0000-7000-8000-000000000002",
                 input_digest="a" * 64, action="submit")
    native = "sha256:" + "b" * 64
    with (patch.object(server, "authorize", return_value={}) as auth,
          patch.object(operator_forward, "operator_url", return_value="http://video-engine-cluster-control:8080/mcp"),
          patch.object(operator_forward, "forward", side_effect=AssertionError("submitted")),
          patch.object(server, "video_preflight", side_effect=AssertionError("preflight"))):
        for field, value in (("input_digest", ""), ("input_digest", native),
                             ("input_digest", "x" * 64), ("input_digest", "a" * 63),
                             ("preflight_digest", fixed["input_digest"]),
                             ("preflight_digest", native + "0"), ("preflight_digest", " ")):
            quote = query("video.production_shoot", **{**fixed, field: value})
            assert quote == {"error": {"code": "invalid_argument", "field": "arguments." + field}}
        auth.assert_not_called()
        for extra in ({}, {"preflight_digest": ""}, {"preflight_digest": native}):
            quote = query("video.production_shoot", **fixed, **extra)
            assert quote["status"] == "free"
            assert fixed["input_digest"] not in json.dumps(quote) and native not in json.dumps(quote)
            assert auth.call_args.kwargs["require_write"] is True


def test_local_and_fixed_shot_quotes():
    from app.h3_shot import compile_shot
    from test_h3_shot import ShotTests
    example = ShotTests()
    example.setUp()
    bindings = {"person": "vfa1_01990000-0000-7000-8000-000000000001",
                "scene": "vfa1_01990000-0000-7000-8000-000000000002"}
    plan = compile_shot(example.text, bindings)
    with (patch.object(server, "authorize", return_value={}),
          patch.object(operator_forward, "operator_url", return_value=""),
          patch.object(operator_forward, "forward", side_effect=AssertionError("submitted"))):
        args = dict(shot_yaml=example.text, preview_digest=plan["digest"], bindings=bindings)
        result = query("video.shot_generate", **args)
        assert result["basis"]["base_frames"] == 362 and "rain_01" not in json.dumps(result)
        direct = {"h3-fasth3": {"url": "http://video-minimax-h3-fasth3:8000"},
                  "h3-singularity": {"url": "http://video-minimax-h3-singularity:8000"}}
        with patch.object(server.executor, "runtime_routes", direct):
            assert query("video.shot_generate", **args)["status"] == "unknown"
            with patch.object(operator_forward, "operator_url", return_value="http://video-engine-cluster-control:8080/mcp"):
                assert query("video.shot_generate", **args)["status"] == "free"
        bad = dict(args, bindings=dict(bindings, person="art_" + "1" * 32))
        assert query("video.shot_generate", **bad)["error"]["code"] == "invalid_argument"
        args["preview_digest"] = "wrong"
        assert query("video.shot_generate", **args)["error"]["field"] == "arguments.preview_digest"
        local = query("video.create", route="h3-singularity", prompt="private", references=h3_refs())
        assert local["items"][0]["source"] == "h3-singularity" and local["basis"]["base_frames"] == 124
        for action in ("submit", "status", "preflight"):
            fixed = dict(project_id="01990000-0000-7000-8000-000000000001",
                         attempt="01990000-0000-7000-8000-000000000002", input_digest="a" * 64, action=action)
            internal = "http://video-engine-cluster-control:8080/mcp"
            for endpoint in ("", "https://outside.invalid", internal):
                with (patch.object(server.executor, "runtime_routes", direct),
                      patch.object(operator_forward, "operator_url", return_value=endpoint)):
                    quote = query("video.production_shoot", **fixed)
                assert quote["points"] is None and "outside.invalid" not in json.dumps(quote)
                if action == "submit" and endpoint != internal:
                    assert quote["status"] == "unknown" and quote["reason"] == "rate_unknown"
                    assert quote["items"] == [dict(source="video-engine-cluster", unit=None, amount=None)]
                else:
                    assert quote["status"] == "free" and quote["items"] == []

def test_route_provenance_includes_postprocessing():
    executor = Mock()
    executor.runtime_routes = {"h3-singularity": {"url": "http://video-minimax-h3-singularity:8000"}}
    executor.processing = {"interpolate": Mock(url="http://video-frame-interpolation:8000")}
    args = dict(route="h3-singularity", prompt="private", references=h3_refs(), postprocess={"interpolate": {"profile": "rife_2x"}})
    with (patch.object(server, "authorize", return_value={}), patch.object(server, "executor", executor),
          patch.object(operator_forward, "operator_url", return_value="")):
        local = query("video.create", **args)
        assert local["status"] == "free" and local["items"] == []
        assert local["basis"]["steps"] == [
            dict(operation="h3-singularity", status="free"), dict(operation="interpolate", status="free")]
        executor.processing["interpolate"].url = "https://outside.invalid"
        mixed = query("video.create", **args)
        assert mixed["status"] == "unknown" and mixed["points"] is None
        assert mixed["items"] == [dict(source="interpolate", unit=None, amount=None)]
        assert mixed["basis"]["steps"] == [
            dict(operation="h3-singularity", status="free"), dict(operation="interpolate", status="unknown")]
        assert "outside.invalid" not in json.dumps(mixed) and "private" not in json.dumps(mixed)
        executor.runtime_routes.clear()
        both = query("video.create", **args)
        assert [item["source"] for item in both["items"]] == ["h3-singularity", "interpolate"]
        executor.processing["interpolate"].url = "http://video-frame-interpolation:8000"
        first = query("video.create", **args)
        assert first["items"] == [dict(source="h3-singularity", unit=None, amount=None)]
        assert first["basis"]["steps"][-1]["status"] == "free"
        assert query("video.create", **dict(args, postprocess={"other": {}}))["error"]["code"] == "invalid_argument"
        for external in ("google", "muse"):
            assert query("video.create", **dict(args, route=external))["error"]["code"] == "invalid_argument"
        executor.google.budget.assert_not_called()
        executor.generate.assert_not_called()


def test_sr_quotes_use_the_selected_backend_without_binding_media(monkeypatch):
    from app import sr_fixed

    fixed = "vfa1_01990000-0000-7000-8000-000000000001"
    standard = dict(source_artifact_id=fixed, target_width=720, target_height=1280)
    ref = dict(standard, backend="video-refvsr", target_width=1440, target_height=2560,
               reference_artifact_ids=[fixed] * 4, first_frame_artifact_id=fixed, prompt="private")
    local = "http://video-refvsr.verdantflare-app.svc.cluster.local:8000"
    worker = server.executor.processing["sr"]
    with (patch.object(server, "authorize", return_value={}) as auth,
          patch.object(sr_fixed, "_bind", side_effect=AssertionError("media read")),
          patch.object(worker, "generate", side_effect=AssertionError("submitted"))):
        for tool in ("video.sr", "video.sr.generate"):
            monkeypatch.setattr(worker, "url", "http://video-super-resolution:8000")
            for url in ("", "http://video-super-resolution:8000", "https://external.invalid"):
                monkeypatch.setenv("VIDEO_REFVSR_RUNTIME_URL", url)
                q = query(tool, **ref)
                assert q["status"] == "unknown" and q["points"] is None
                assert q["items"] == [dict(source="video-refvsr", amount=None, unit=None)]
                assert "private" not in json.dumps(q) and fixed not in json.dumps(q)
                assert query(tool, **standard)["status"] == "free"
            monkeypatch.setattr(worker, "url", "https://external.invalid")
            monkeypatch.setenv("VIDEO_REFVSR_RUNTIME_URL", local)
            q = query(tool, **ref)
            assert q["status"] == "free" and q["items"] == []
            assert q["basis"] == dict(count=1, backend="video-refvsr", target_width=1440, target_height=2560,
                                      quality_mode="standard", reference_count=4, first_frame=True)
            assert query(tool, **standard)["status"] == "unknown"
            for bad in (dict(ref, target_height=1280), dict(ref, reference_artifact_ids=[fixed] * 5),
                        dict(ref, first_frame_artifact_id="bad"), dict(standard, prompt="private"),
                        dict(standard, target_width=721), dict(standard, backend="other")):
                assert query(tool, **bad)["error"]["code"] == "invalid_argument"
            auth.assert_called_with(server.executor.client, "prj", require_write=True)
