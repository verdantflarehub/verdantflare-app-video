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


def _bind(body):
    from .server import _processing_source, authorize, executor

    if not isinstance(body, dict) or set(body) != {"project_id", "tool", "inputs"}:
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
    if tool == "videoh3.generate":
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
        native = [_processing_source(project, inputs[0]["artifact_id"])]
    else:
        raise ValueError("invalid tool")
    return dict(project_id=project, tool=tool, bindings=[
        dict(item, native_id=aid) for item, aid in zip(inputs, native, strict=True)])


async def handle(request):
    from .server import expected_video_bearer_tokens

    secret = os.getenv("VIDEO_H3_BIND_TOKEN", "")
    other = ("VIDEO_H3_ARCHIVE_TOKEN", "VIDEO_LIPSYNC_ARCHIVE_TOKEN", "VIDEO_MOTION_ARCHIVE_TOKEN",
             "VIDEO_CHARSWAP_ARCHIVE_TOKEN", "TELA_SUBMIT_TOKEN", "TELA_CALLBACK_TOKEN",
             "VIDEO_ARTIFACT_SERVICE_TOKEN", "VIDEO_PROJECT_SERVICE_TOKEN")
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
        reply = await asyncio.to_thread(_bind, json.loads(raw))
        return JSONResponse(reply, headers={"Cache-Control": "no-store"})
    except PermissionError:
        return JSONResponse({"code": "FORBIDDEN"}, status_code=403)
    except (ValueError, TypeError, ArtifactError):
        return JSONResponse({"code": "INVALID_INPUT"}, status_code=400)
    except (KeyError, OSError, RuntimeError, httpx.HTTPError, sqlite3.Error, subprocess.SubprocessError):
        return JSONResponse({"code": "BIND_UNAVAILABLE"}, status_code=503)
    finally:
        CALLER.reset(ctx)
