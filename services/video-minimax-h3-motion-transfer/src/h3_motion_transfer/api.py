"""Private HTTP surface used by the motion-transfer operator."""
import json
import hmac
import os
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from .inputs import sha256


def create_app(supervisor, root: Path):
    store = supervisor.store

    async def submit(request: Request):
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 65536:
                return JSONResponse({"code": "REQUEST_TOO_LARGE"}, 413)
            body.extend(chunk)
        try:
            payload = json.loads(body)
            if not isinstance(payload, dict):
                raise ValueError("expected an object")
            row = supervisor.submit(payload, request.headers)
        except PermissionError:
            return JSONResponse({"code": "INVALID_GPU_GRANT"}, 403)
        except (ValueError, TypeError, KeyError) as error:
            code = str(error)
            return JSONResponse({"code": code}, 409 if code == "IDEMPOTENCY_CONFLICT" else 422)
        return JSONResponse(row)

    def status(request):
        return JSONResponse(store.status(request.path_params["task"]))

    def cancel(request):
        return JSONResponse(store.cancel(request.path_params["task"]))

    def file_response(request):
        task = request.path_params["task"]
        row = store.status(task)
        if row["status"] != "succeeded":
            return JSONResponse({"code": "RESULT_UNAVAILABLE"}, 409)
        role = "comparison" if request.url.path.endswith("/preview") else "output"
        path = root / task / (role + ".mp4")
        if path.is_symlink() or not path.is_file() or sha256(path) != row.get(role + "_sha256"):
            return JSONResponse({"code": "ARTIFACT_DIGEST_MISMATCH"}, 409)
        return FileResponse(path, media_type="video/mp4")

    def health(request):
        return JSONResponse(supervisor.health())

    async def reclaim(request):
        token = os.environ.get("STATION_GPU_SCHEDULER_TOKEN", "")
        if not token or not hmac.compare_digest(request.headers.get("authorization", ""), "Bearer " + token):
            return JSONResponse({"code": "PERMISSION_DENIED"}, 403)
        try:
            payload = await request.json()
            lease = payload["lease_id"]
            generation = int(payload["fencing_token"])
            if not isinstance(lease, str) or not lease or generation <= 0:
                raise ValueError
        except (ValueError, TypeError, KeyError):
            return JSONResponse({"code": "INVALID_GRANT"}, 422)
        with supervisor.lock:
            count = int(supervisor.active is not None)
            proof = supervisor.fence.reclaim_and_seal(lease_id=lease, fencing_token=generation,
                                                      active_tasks=count, settled=count == 0,
                                                      identity=supervisor.identity)
        if not proof or not proof.get("reclaimed"):
            return JSONResponse({"code": "WORKER_NOT_SETTLED", "settled": False}, 409)
        return JSONResponse({"settled": True, "active_tasks": 0, "reclaim_proof": proof,
                             "gpu_epoch": proof["sealed_gpu_epoch"]})

    async def missing(request, exc):
        return JSONResponse({"code": "TASK_NOT_FOUND"}, 404)

    prefix = "/v1/motion-transfer"
    return Starlette(routes=[
        Route("/health", health),
        Route("/internal/v1/gpu-guard/reclaim", reclaim, methods=["POST"]),
        Route(prefix, submit, methods=["POST"]),
        Route(prefix + "/{task}", status),
        Route(prefix + "/{task}/cancel", cancel, methods=["POST"]),
        Route(prefix + "/{task}/content", file_response),
        Route(prefix + "/{task}/preview", file_response),
    ], exception_handlers={KeyError: missing})
