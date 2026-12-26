"""Private input binding for direct H3 operator calls."""
import asyncio
import hmac
import json
import os
import sqlite3
import subprocess

import httpx
from starlette.responses import JSONResponse

from . import reference_inputs
from .artifacts import ArtifactError, require_project_id
from .delivery import CALLER
from .imports import UUID7


TOOLS = {"lipsync": ("videolipsync.sync",), "motion": ("h3motion.transfer", "h3motion.preflight"),
         "charswap": ("h3charswap.swap",),
         "h3": ("videoh3.generate", "videoh3.regenerate2k", "videoh3.interpolate", "videoh3.depth")}


def _operator_inputs(name, project, inputs):
    from . import lipsync_fixed, motion_fixed, tela_inputs
    from .server import _active_ratings, authorize, executor

    fixed = {item["kind"]: item["artifact_id"] for item in inputs}
    if len(fixed) != len(inputs) or any(item["kind"] != item["purpose"] for item in inputs):
        raise ValueError("invalid roles")
    required = {"source_artifact_id", "character_image_artifact_id"}
    if name == "lipsync":
        required = {"source_video_artifact_id", "audio_artifact_id"}
    allowed = motion_fixed.FIELDS.keys() if name == "motion" else required
    if not required <= fixed.keys() <= allowed:
        raise ValueError("invalid roles")
    actor = authorize(executor.client, project)
    store = executor.artifacts
    if name == "lipsync":
        versions = []
        refs = dict(source=fixed["source_video_artifact_id"], audio=fixed["audio_artifact_id"])
        local = tela_inputs.resolve(store, actor, project, refs, resolved_versions=versions)
        lipsync_fixed.check_ratings(_active_ratings(), versions)
        bound = dict(source_video_artifact_id=local["source"], audio_artifact_id=local["audio"])
    else:
        if name == "charswap":
            store = store.swap_cache()
        bound = motion_fixed.bind(store, _active_ratings(), actor, project, fixed)
    if authorize(executor.client, project) != actor:
        raise PermissionError("project access denied")
    return [bound[item["kind"]] for item in inputs]


def _bind(body, name="h3"):
    from .server import _bind_processing, _processing_source, authorize, executor
    from .processing_fixed import parameters

    if not isinstance(body, dict):
        raise ValueError("invalid request")
    fields = {"project_id", "tool", "inputs"}
    rates = {"target_fps_num", "target_fps_den"}
    if set(body) != fields and not (body.get("tool") == "videoh3.interpolate" and set(body) == fields | rates):
        raise ValueError("invalid request")
    if not isinstance(body["project_id"], str) or not UUID7.fullmatch(body["project_id"]):
        raise ValueError("invalid project")
    project = require_project_id(body["project_id"])
    tool, inputs = body["tool"], body["inputs"]
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 12:
        raise ValueError("invalid inputs")
    for item in inputs:
        if not isinstance(item, dict) or set(item) != {"kind", "purpose", "artifact_id"}:
            raise ValueError("invalid input")
        fixed = item["artifact_id"]
        if not isinstance(fixed, str) or not fixed.startswith("vfa1_") or not UUID7.fullmatch(fixed[5:]):
            raise ValueError("invalid version")
    if tool not in TOOLS[name]:
        raise ValueError("invalid tool")
    if name != "h3":
        native = _operator_inputs(name, project, inputs)
    elif tool == "videoh3.generate":
        refs = {}
        for item in inputs:
            kind = item["kind"]
            if not isinstance(kind, str) or kind not in reference_inputs.KINDS:
                raise ValueError("invalid kind")
            refs.setdefault(kind, []).append(dict(artifact_id=item["artifact_id"], purpose=item["purpose"]))
        reference_inputs.validate(refs)
        actor = authorize(executor.client, project)
        bound, _ = reference_inputs.bind(executor, authorize, dict(project_id=project, references=refs))
        if authorize(executor.client, project) != actor:
            raise PermissionError("project access denied")
        positions = {kind: iter(rows) for kind, rows in bound["references"].items()}
        native = [next(positions[item["kind"]])["artifact_id"] for item in inputs]
    elif (tool in ("videoh3.regenerate2k", "videoh3.interpolate", "videoh3.depth") and len(inputs) == 1
          and inputs[0]["kind"] == "source" and inputs[0]["purpose"] == "source"):
        fixed = inputs[0]["artifact_id"]
        if tool == "videoh3.regenerate2k":
            native = [_processing_source(project, fixed)]
        else:
            route = tool.split(".")[1]
            params = parameters(route, {k: body[k] for k in rates if k in body})
            native = [_bind_processing(project, fixed, route, params)[0]]
    else:
        raise ValueError("invalid tool")
    return dict(project_id=project, tool=tool, bindings=[
        dict(item, native_id=aid) for item, aid in zip(inputs, native, strict=True)])


async def handle(request):
    from .server import expected_video_bearer_tokens

    name = request.url.path.split("/")[2]
    secret = os.getenv(f"VIDEO_{name.upper()}_BIND_TOKEN", "")
    other = ("VIDEO_H3_ARCHIVE_TOKEN", "VIDEO_LIPSYNC_ARCHIVE_TOKEN", "VIDEO_MOTION_ARCHIVE_TOKEN",
             "VIDEO_CHARSWAP_ARCHIVE_TOKEN", "TELA_SUBMIT_TOKEN", "TELA_CALLBACK_TOKEN",
             "VIDEO_ARTIFACT_SERVICE_TOKEN", "VIDEO_PROJECT_SERVICE_TOKEN")
    other += tuple(f"VIDEO_{key.upper()}_BIND_TOKEN" for key in TOOLS if key != name)
    auth = request.headers.getlist("authorization")
    if (len(secret) < 32 or not secret.isascii() or any(c.isspace() for c in secret)
            or secret in expected_video_bearer_tokens() or any(secret == os.getenv(k) for k in other)
            or len(auth) != 1 or not hmac.compare_digest(auth[0].encode(), ("Bearer " + secret).encode())):
        return JSONResponse({"code": "FORBIDDEN"}, status_code=403)
    actor = {}
    for header, field in (("x-user-id", "user_id"), ("x-organization-id", "organization_id")):
        values = request.headers.getlist(header)
        if len(values) != 1 or not UUID7.fullmatch(values[0]):
            return JSONResponse({"code": "FORBIDDEN"}, status_code=403)
        actor[field] = values[0]
    ctx = CALLER.set(actor)
    try:
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > 128 << 10:
                return JSONResponse({"code": "INVALID_ARGUMENT"}, status_code=400)
            raw.extend(chunk)
        reply = await asyncio.to_thread(_bind, json.loads(raw), name)
        return JSONResponse(reply, headers={"Cache-Control": "no-store"})
    except PermissionError:
        return JSONResponse({"code": "FORBIDDEN"}, status_code=403)
    except (ValueError, TypeError, ArtifactError):
        return JSONResponse({"code": "INVALID_INPUT"}, status_code=400)
    except (KeyError, OSError, RuntimeError, httpx.HTTPError, sqlite3.Error, subprocess.SubprocessError):
        return JSONResponse({"code": "BIND_UNAVAILABLE"}, status_code=503)
    finally:
        CALLER.reset(ctx)
