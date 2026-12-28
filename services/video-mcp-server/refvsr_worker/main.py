"""Cluster-only worker. The controller renews the bound grant every 20 seconds."""
import hmac
import os
from pathlib import Path
import re
import ssl
import time
import json
from urllib.request import Request as HttpRequest, urlopen

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from video_sr.gpu_guard import StaleFenceError
from .engine import Engine, Request as RestoreRequest
from .runtime import create_app


def identify():
    # Project only a short-lived read token limited to the named StatefulSet pod.
    path = Path("/var/run/secrets/kubernetes.io/serviceaccount")
    url = ("https://kubernetes.default.svc/api/v1/namespaces/" + (path / "namespace").read_text()
           + "/pods/" + os.environ["POD_NAME"])
    tls = ssl.create_default_context(cafile=str(path / "ca.crt"))
    for _ in range(45):
        req = HttpRequest(url, headers={"Authorization": "Bearer " + (path / "token").read_text().strip()})
        with urlopen(req, timeout=4, context=tls) as response:
            pod = json.load(response)
        if pod["metadata"]["uid"] != os.environ["POD_UID"]:
            raise RuntimeError("pod_replaced")
        for entry in pod["status"].get("containerStatuses", []):
            if entry["name"] == "worker" and entry.get("state", {}).get("running"):
                cid = entry["containerID"].split("://")[-1]
                if re.fullmatch("[a-f0-9]{64}", cid):
                    return cid
        time.sleep(1)
    raise RuntimeError("container_identity_unavailable")


def create_engine():
    if os.environ.get("VIDEO_GPU_GRANT_POLICY") != "enforce" or not os.getenv("VIDEO_SR_RUNTIME_TOKEN"):
        raise RuntimeError("worker_authentication_required")
    os.environ["CONTAINER_ID"] = identify()
    return Engine()


app = create_app(create_engine, RestoreRequest)


@app.middleware("http")
async def authenticate(request: Request, call_next):
    token = os.getenv("VIDEO_SR_RUNTIME_TOKEN")
    if not token or not hmac.compare_digest(request.headers.get("authorization", "").encode(),
                                            ("Bearer " + token).encode()):
        return JSONResponse({"code": "unauthorized"}, status_code=401)
    if request.method == "POST" and request.url.path == "/v1/sr" and (
            not request.headers.get("x-vf-gpu-expires-at")
            or request.headers.get("x-vf-gpu-stage-id") != "refvsr-validation"):
        return JSONResponse({"code": "missing_grant"}, status_code=403)
    return await call_next(request)


class Renewal(BaseModel):
    lease_id: str
    fencing_token: int
    expires_at: str


@app.post("/internal/renew/{task}")
def renew(task: str, receipt: Renewal):
    queue = app.state.queue
    try:
        with queue.lock:
            if task not in queue.active_task_ids():
                raise HTTPException(409, "inactive_task")
            queue.fence_guard.renew_task(task, **receipt.model_dump())
    except (StaleFenceError, KeyError):
        raise HTTPException(409, "inactive_grant") from None
    return {"ok": True}
