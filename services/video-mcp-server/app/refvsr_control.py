"""CPU-only Studio dashboard. No task database, model mounts or GPU credentials."""
import asyncio
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import sys
from datetime import datetime, timezone

STARTED = datetime.now(timezone.utc).isoformat()

import httpx
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from . import __version__ as image_version

__version__ = os.getenv("VF_APP_VERSION", image_version)

APP = "video-refvsr"
POLICY = APP + "-operator-v1"
TOKEN = "STUDIO_APP_VIDEO_REFVSR_TOKEN"
ROOT = Path(__file__).with_name("refvsr_web")
MIME = {"index.html": "text/html", "static/app.js": "text/javascript", "static/app.css": "text/css"}
ASSETS = {name: (ROOT / name).read_bytes() for name in MIME}
GRANTS = ["app.request", "artifact.read", "artifact.write"]
ACTIONS = ("tasks", "status", "result", "preview", "preflight", "submit", "cancel", "engine")


def encode(data):
    return json.dumps(data, separators=(",", ":")).encode()


INDEX = encode(dict(schemaVersion=1, files={k: hashlib.sha256(v).hexdigest() for k, v in ASSETS.items()}))
DECLARATION = encode(dict(schemaVersion=1, appId=APP, appVersion=__version__, dashboard=dict(
    entryRef="dashboard/index.html", artifactDigest="sha256:" + hashlib.sha256(INDEX).hexdigest(),
    adapter="wujie", sdkMajor=1, minimumSdkVersion="1.1.0", requiredCapabilities=GRANTS,
    optionalCapabilities=[], appApiPolicyRef=POLICY, keepAlive=True)))


def registration():
    rules = []
    for action in ("projects", *ACTIONS):
        path = "/api/v1/projects" + ("" if action == "projects" else "/:projectId/" + action)
        read = action in ("projects", "tasks", "engine")
        rules.append(dict(method="GET" if read else "POST", path=path, upstreamPath=path,
                          maxBody=0 if read else 65536, timeoutSeconds=30))
    return dict(appApiPolicyRef=POLICY, backend=dict(
        origin="http://video-refvsr-control.verdantflare-app.svc.cluster.local:8080", tokenEnv=TOKEN,
        declarationPath="/studio/dashboard-declaration.json", indexPath="/studio/asset-index.json",
        assetPath="/studio/assets/", assetPrefix="dashboard/"), grants=GRANTS, rules=rules)


def ready():
    studio, bridge = os.getenv(TOKEN, ""), os.getenv("REFVSR_SUBMIT_TOKEN", "")
    return (min(len(studio), len(bridge)) >= 32 and studio != bridge
            and all(os.getenv(k) for k in ("ORGANIZATION_ID", "STATION_ID", "INSTALLATION_ID")))


def authenticated(req):
    values = req.headers.getlist("authorization")
    return ready() and len(values) == 1 and hmac.compare_digest(values[0], "Bearer " + os.environ[TOKEN])


async def health(req):
    return JSONResponse({"version": __version__}, status_code=200 if ready() else 503)


async def asset(req):
    if not authenticated(req):
        return Response(status_code=403)
    name = req.path_params["name"]
    if name in ("dashboard-declaration.json", "asset-index.json"):
        return Response(INDEX if name.startswith("asset") else DECLARATION, media_type="application/json")
    prefix = "assets/"
    if name.startswith(prefix) and name[len(prefix):] in ASSETS:
        key = name[len(prefix):]
        return Response(ASSETS[key], media_type=MIME[key])
    return Response(status_code=404)


def safe_logs(raw):
    lines = str(raw).splitlines()[-40:]
    private = re.compile(r"(?i)token|bearer|secret|password|https?://|/state/|/source/|[a-z0-9_-]{24,}")
    return "\n".join(line[:200] for line in lines if not private.search(line))[-4000:]


async def engine():
    async def read(client, name, resource):
        try:
            token = Path("/run/operator/token").read_text().strip()
            res = await client.get("http://station-runtime.verdantflare-station.svc:5056/internal/v1/operator-engine/"
                                   + APP + "/" + resource, params={"workload": name},
                                   headers={"Authorization": "Bearer " + token})
            res.raise_for_status()
            return res.json()
        except (httpx.HTTPError, ValueError, OSError):
            return {}
    async with httpx.AsyncClient(trust_env=False, timeout=5) as client:
        async def fetch(name):
            if name == APP:
                return dict(name=name, status=dict(readyReplicas=1, desiredReplicas=1, startedAt=STARTED),
                            events=[dict(timestamp=STARTED, reason="控制服务已启动")], logs=STARTED+"  控制服务已启动")
            status, events, logs = await asyncio.gather(*(read(client, name, k) for k in ("status", "events", "logs")))
            return dict(name=name, status={k: status[k] for k in ("readyReplicas", "desiredReplicas", "cpu", "memory",
                        "gpu", "startedAt", "desiredState") if k in status}, leased=bool(status.get("leaseHolder")),
                        events=[dict(timestamp=e.get("timestamp"), reason=e.get("reason")) for e in events.get("items", [])[:10]],
                        logs=safe_logs(logs.get("text") or logs.get("logs") or ""))
        return dict(version=__version__, items=await asyncio.gather(fetch(APP), fetch(APP + "-worker")))


async def api(req):
    headers = {h: req.headers.get(h, "") for h in ("X-User-Id", "X-Organization-Id", "X-Station-Id")}
    if (not authenticated(req) or not headers["X-User-Id"]
            or headers["X-Organization-Id"] != os.environ["ORGANIZATION_ID"]
            or headers["X-Station-Id"] != os.environ["STATION_ID"]):
        return Response(status_code=403)
    action = req.path_params.get("action", "projects")
    pid = req.path_params.get("pid", "")
    if pid and (action not in ACTIONS or not re.fullmatch("[a-f0-9-]{36}", pid)):
        return Response(status_code=404)
    if req.method != ("GET" if action in ("projects", "tasks", "engine") else "POST"):
        return Response(status_code=405)
    try:
        body = await req.body()
        if len(body) > 65536:
            return Response(status_code=413)
        payload = json.loads(body) if body else {}
        if not isinstance(payload, dict):
            raise ValueError
    except ValueError:
        return Response(status_code=400)
    headers.update(Authorization="Bearer " + os.environ["REFVSR_SUBMIT_TOKEN"],
                   Accept="application/json, text/event-stream")
    args = dict(action=action, project_id=pid, payload=payload)
    rpc = dict(jsonrpc="2.0", id=1, method="tools/call",
               params=dict(name="video.refvsr.workspace", arguments=args))
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=27) as client:
            res = await client.post("http://video-mcp-server:8000/mcp", headers=headers, json=rpc)
            res.raise_for_status()
            result = res.json()["result"]
            data = result["structuredContent"]
            if result.get("isError") or not isinstance(data, dict) or "error" in data and not data.get("task_id"):
                raise ValueError
            if data.get("failure") in (403, 422):
                return Response(status_code=data["failure"])
            if action == "engine":
                if data.get("authorized") is not True:
                    return Response(status_code=403)
                data = await engine()
            return JSONResponse(data, headers={"Cache-Control": "no-store"})
    except (httpx.HTTPError, ValueError, TypeError, KeyError):
        return Response(status_code=503)


app = Starlette(routes=[Route("/health", health), Route("/studio/{name:path}", asset),
                        Route("/api/v1/projects", api),
                        Route("/api/v1/projects/{pid}/{action}", api, methods=["GET", "POST"])])

if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "asset-index.json").write_bytes(INDEX)
    (dest / "dashboard-declaration.json").write_bytes(DECLARATION)
    (dest / "registration.json").write_bytes(encode(registration()))
    # The Chart mounts the control adapter and desktop bundle on its CPU pod.
    if "--control" in sys.argv:
        files = dest.parent / "files"
        files.mkdir(exist_ok=True)
        (files / "refvsr_control.py").write_bytes(Path(__file__).read_bytes())
        for key, value in ASSETS.items():
            (files / Path(key).name).write_bytes(value)
