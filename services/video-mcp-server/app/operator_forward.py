"""Forwarding of migrated Video tools to their operator apps.

FastH3, Regenerate 2K, Singularity, RIFE and Depth belong to the
``video-engine-cluster`` operator; LipSync and H3 character swap belong to
their own operators. When an operator MCP URL is configured, Video MCP keeps
the old tool names as forwarding aliases: arguments are mapped onto the
canonical tool, the verified caller (user, organization, project) and the
idempotency key are passed through, and the operator's ``APP_STOPPED`` gate is
returned unchanged. Video MCP holds no queue, no :5056 lease and no engine
scaling for these calls, so nothing is queued or leased twice.
"""

from __future__ import annotations

import json
import os
import uuid
from urllib.parse import urlsplit, urlunsplit

import httpx

ENGINE_CLUSTER = "video-engine-cluster"
LIPSYNC = "video-lipsync"
CHARSWAP = "video-minimax-h3-character-swap"

MOTION_TRANSFER = "video-minimax-h3-motion-transfer"

OPERATORS: dict[str, dict[str, str]] = {
    MOTION_TRANSFER: {"env": "H3_MOTION_TRANSFER_OPERATOR_MCP_URL", "status_tool": "h3motion.status", "prefix": "hmt-"},
    ENGINE_CLUSTER: {"env": "VIDEO_ENGINE_CLUSTER_MCP_URL", "status_tool": "videoh3.status", "prefix": "vec-"},
    LIPSYNC: {"env": "VIDEO_LIPSYNC_OPERATOR_MCP_URL", "status_tool": "videolipsync.status", "prefix": "vls-"},
    CHARSWAP: {"env": "H3_CHARSWAP_OPERATOR_MCP_URL", "status_tool": "h3charswap.status", "prefix": "hcs-"},
}

# Video MCP service name -> owning operator app.
OPERATOR_FOR_SERVICE: dict[str, str] = {
    "h3-fasth3": ENGINE_CLUSTER,
    "h3-singularity": ENGINE_CLUSTER,
    "regenerate_2k": ENGINE_CLUSTER,
    "interpolate": ENGINE_CLUSTER,
    "depth": ENGINE_CLUSTER,
    "lipsync": LIPSYNC,
    "character_swap": CHARSWAP,
    "motion_transfer": MOTION_TRANSFER,
}

# Legacy alias -> canonical operator tool.
CANONICAL_TOOLS: dict[str, str] = {
    "video.generate": "videoh3.generate",
    "video.create": "videoh3.generate",
    "video.regenerate_2k": "videoh3.regenerate2k",
    "video.interpolate": "videoh3.interpolate",
    "video.depth": "videoh3.depth",
    "video.lipsync": "videolipsync.sync",
    "video.character_swap": "h3charswap.swap",
    "video.motion_transfer": "h3motion.transfer",
}

_client: httpx.Client | None = None


def set_client(client: httpx.Client | None) -> None:
    """Inject an HTTP client (tests)."""
    global _client
    _client = client


def operator_url(app_id: str) -> str:
    spec = OPERATORS.get(app_id)
    return os.environ.get(spec["env"], "").strip() if spec else ""


def operator_for_task(task_id: str) -> str | None:
    for app_id, spec in OPERATORS.items():
        if isinstance(task_id, str) and task_id.startswith(spec["prefix"]) and operator_url(app_id):
            return app_id
    return None


def _caller() -> dict:
    from .delivery import CALLER
    return CALLER.get() or {}


def call_tool(app_id: str, tool: str, arguments: dict, *, project_id: str, idempotency_key: str | None = None) -> tuple[int, dict]:
    """POST one JSON-RPC tools/call to the operator; returns (http_status, body)."""
    url = operator_url(app_id)
    if not url:
        raise RuntimeError("operator_not_configured")
    caller = _caller()
    request_id = (idempotency_key or "").strip() or uuid.uuid4().hex
    args = {k: v for k, v in arguments.items() if v is not None}
    args["project_id"] = project_id
    if not tool.endswith((".status", ".preflight", ".result", ".preview")):
        args["request_id"] = request_id
    headers = {
        "Content-Type": "application/json",
        "X-User-Id": str(caller.get("user_id") or ""),
        "X-Organization-Id": str(caller.get("organization_id") or ""),
        "X-Project-Id": project_id,
        "X-Idempotency-Key": request_id,
        "X-Forwarded-Tool-Alias": "true",
    }
    payload = {"jsonrpc": "2.0", "id": request_id, "method": "tools/call", "params": {"name": tool, "arguments": args}}
    client = _client or httpx.Client(timeout=30, trust_env=False)
    try:
        response = client.post(url, content=json.dumps(payload), headers=headers)
    except httpx.HTTPError as exc:
        return 409, {
            "error": {
                "code": "APP_STOPPED",
                "message": f"APP_STOPPED: {app_id} operator control plane is stopped or unreachable ({exc.__class__.__name__})",
            }
        }
    finally:
        if _client is None:
            client.close()
    try:
        body = response.json()
    except ValueError:
        body = {"error": {"message": response.text or "operator_error"}}
    return response.status_code, body if isinstance(body, dict) else {}


def _shape(status_code: int, body: dict, *, canonical_tool: str, app_id: str, alias: bool) -> dict:
    meta = {"canonical_tool": canonical_tool, "operator_app_id": app_id}
    if alias:
        meta["deprecated_alias"] = True
    raw_result = dict(body.get("result") or {}) if isinstance(body.get("result"), dict) else {}
    is_tool_err = bool(raw_result.get("isError"))
    if isinstance(raw_result.get("structuredContent"), dict):
        result = dict(raw_result["structuredContent"])
    else:
        result = {k: v for k, v in raw_result.items() if k not in {"content", "structuredContent", "isError"}}

    if is_tool_err or status_code >= 400 or "error" in body:
        err = result.get("error") if isinstance(result.get("error"), dict) else (
            body.get("error") if isinstance(body.get("error"), dict) else {}
        )
        message = str(err.get("message") or result.get("message") or f"operator_error_{status_code}")
        raw_code = str(err.get("code") or result.get("error_code") or result.get("code") or "").strip()
        if raw_code and not raw_code.lstrip("-").isdigit():
            code = raw_code
        else:
            code = message.split(":", 1)[0].strip() or "operator_error"
        if "APP_STOPPED" in code.upper() or "APP_STOPPED" in message.upper():
            code = "APP_STOPPED"
        return {
            **meta,
            "status": "failed",
            "error_code": code,
            "error": {"code": code, "message": message, "retryable": status_code >= 500 and code != "APP_STOPPED"},
        }

    task_id = result.get("task_id")
    out = {**result, **meta}
    if task_id:
        out.setdefault("video_task_id", task_id)
    return out


def forward(alias: str, arguments: dict, *, project_id: str, idempotency_key: str | None = None) -> dict:
    """Forward one legacy tool call; the caller must have authorized the project already."""
    canonical = CANONICAL_TOOLS[alias]
    namespace = canonical.split(".", 1)[0]
    app_id = next(owner for owner, spec in OPERATORS.items() if spec["status_tool"] == f"{namespace}.status")
    status_code, body = call_tool(app_id, canonical, arguments, project_id=project_id, idempotency_key=idempotency_key)
    # video.generate / video.create stay hub tools; the per-engine names are D4 aliases.
    return _shape(status_code, body, canonical_tool=canonical, app_id=app_id,
                  alias=alias not in {"video.generate", "video.create", "video.motion_transfer"})


def motion_preflight(arguments: dict, *, project_id: str) -> dict:
    tool = "h3motion.preflight"
    status_code, body = call_tool(MOTION_TRANSFER, tool, arguments, project_id=project_id)
    return _shape(status_code, body, canonical_tool=tool, app_id=MOTION_TRANSFER, alias=False)


def h3_preflight_admission(*, project_id: str) -> dict:
    """Read the owning control plane's stop gate without warming a GPU worker.

    A scaled-to-zero worker is expected between operator tasks. The operator,
    not this preflight, owns the lease/warm/submit/reclaim sequence.
    """
    url = operator_url(ENGINE_CLUSTER)
    if not url:
        raise RuntimeError("operator_not_configured")
    parts = urlsplit(url)
    path = parts.path.rstrip("/")
    profile_path = path.removesuffix("/mcp") + "/api/v1/profile"
    profile_url = urlunsplit((parts.scheme, parts.netloc, profile_path, "", ""))
    caller = _caller()
    headers = {
        "X-User-Id": str(caller.get("user_id") or ""),
        "X-Organization-Id": str(caller.get("organization_id") or ""),
        "X-Project-Id": project_id,
    }

    def failed(code: str, message: str, retryable: bool = False) -> dict:
        return {"status": "failed", "operator_app_id": ENGINE_CLUSTER,
                "error": {"code": code, "message": message, "retryable": retryable}}

    client = _client or httpx.Client(timeout=30, trust_env=False)
    try:
        response = client.get(profile_url, headers=headers, follow_redirects=False)
        if response.status_code != 200:
            # Do not expose arbitrary upstream bodies or accept a redirect to
            # another service. In particular, a live worker cannot override an
            # unavailable or unauthorized owning control plane.
            code = "PERMISSION_DENIED" if response.status_code in (401, 403) else "operator_unavailable"
            return failed(code, "H3 operator admission could not be verified.", response.status_code >= 500)
        profile = response.json()
    except (httpx.HTTPError, ValueError):
        return failed("operator_unavailable", "H3 operator admission could not be verified.", True)
    finally:
        if _client is None:
            client.close()
    if (not isinstance(profile, dict) or profile.get("appId") != ENGINE_CLUSTER
            or type(profile.get("stopped")) is not bool):
        return failed("operator_unavailable", "H3 operator returned an invalid admission response.", True)
    if profile["stopped"]:
        return failed("APP_STOPPED", "APP_STOPPED: video-engine-cluster application is stopped")
    return {"operator_app_id": ENGINE_CLUSTER, "runtime_readiness": "operator_managed",
            "wake_on_task": True, "runtime_verified": False}


def status(task_id: str, *, project_id: str = "", action: str = "status") -> dict:
    app_id = operator_for_task(task_id)
    if app_id is None:
        raise KeyError(task_id)
    tool = OPERATORS[app_id]["status_tool"]
    if app_id == MOTION_TRANSFER and action in {"result", "preview", "cancel"}:
        tool = f"h3motion.{action}"
    status_code, body = call_tool(app_id, tool, {"task_id": task_id}, project_id=project_id)
    return _shape(status_code, body, canonical_tool=tool, app_id=app_id, alias=False)


def capabilities() -> dict:
    """Capability projection for video.capabilities: migrated tools point at operators."""
    out: dict[str, dict] = {}
    for app_id in OPERATORS:
        configured = bool(operator_url(app_id))
        namespace = OPERATORS[app_id]["status_tool"].split(".", 1)[0]
        tools = sorted({tool for tool in CANONICAL_TOOLS.values() if tool.startswith(f"{namespace}.")})
        if app_id == MOTION_TRANSFER:
            tools = sorted([*tools, "h3motion.preflight", "h3motion.cancel", "h3motion.status", "h3motion.result", "h3motion.preview"])
        aliases = sorted(a for a, t in CANONICAL_TOOLS.items() if t in tools)
        out[app_id] = {"configured": configured, "tools": tools, "aliases": aliases,
                       "services": sorted(s for s, owner in OPERATOR_FOR_SERVICE.items() if owner == app_id)}
    return out
