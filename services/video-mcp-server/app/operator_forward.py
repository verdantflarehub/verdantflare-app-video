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
TELA = "tela"

OPERATORS: dict[str, dict[str, str]] = {
    MOTION_TRANSFER: {"env": "H3_MOTION_TRANSFER_OPERATOR_MCP_URL", "status_tool": "h3motion.status", "cancel_tool": "h3motion.cancel", "prefix": "hmt-"},
    ENGINE_CLUSTER: {"env": "VIDEO_ENGINE_CLUSTER_MCP_URL", "status_tool": "videoh3.status", "cancel_tool": "videoh3.cancel", "prefix": "vec-"},
    LIPSYNC: {"env": "VIDEO_LIPSYNC_OPERATOR_MCP_URL", "status_tool": "videolipsync.status", "cancel_tool": "videolipsync.cancel", "prefix": "vls-"},
    CHARSWAP: {"env": "H3_CHARSWAP_OPERATOR_MCP_URL", "status_tool": "h3charswap.status", "cancel_tool": "h3charswap.cancel", "prefix": "hcs-"},
    TELA: {"env": "TELA_OPERATOR_MCP_URL", "status_tool": "tela.status", "cancel_tool": "", "prefix": "tela-"},
}

ROUTE_WORKLOAD: dict[str, str] = {
    "h3-fasth3": "video-minimax-h3-fasth3",
    "h3-singularity": "video-minimax-h3-singularity",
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
    if not spec:
        return ""
    explicit = os.environ.get(spec["env"], "").strip()
    if explicit:
        return explicit
    if app_id == TELA and os.environ.get("TELA_CALLBACK_TOKEN", "").strip():
        return "http://tela-control:8080/mcp"
    return ""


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
    if not tool.endswith((".status", ".preflight", ".result", ".preview", ".cancel")):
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


def _fixed_tela(value):
    from .imports import UUID7
    return value if isinstance(value, str) and value.startswith("vfa1_") and UUID7.fullmatch(value[5:]) else None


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
    if app_id == TELA:
        fixed = _fixed_tela(result.get("output_artifact_id"))
        result = {k: result[k] for k in ("task_id", "project_id", "status", "stage", "created_at",
                                         "updated_at", "error_code") if k in result}
        if result.get("status") == "succeeded":
            if fixed:
                result.update(artifact_id=fixed, output_artifact_id=fixed)
            else:
                result["status"] = "unavailable"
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


def _fetch_engine_cluster_profile(*, project_id: str = "", timeout: float = 30.0) -> tuple[int, dict | None]:
    url = operator_url(ENGINE_CLUSTER)
    if not url:
        raise RuntimeError("operator_not_configured")
    parts = urlsplit(url)
    path = parts.path.rstrip("/")
    profile_path = path.removesuffix("/mcp") + "/api/v1/profile"
    profile_url = urlunsplit((parts.scheme, parts.netloc, profile_path, "", ""))
    caller = _caller()
    headers = {
        "X-User-Id": str(caller.get("user_id") or "video-mcp-probe"),
        "X-Organization-Id": str(caller.get("organization_id") or "system"),
        "X-Project-Id": project_id,
    }
    client = _client or httpx.Client(timeout=timeout, trust_env=False)
    try:
        response = client.get(profile_url, headers=headers, follow_redirects=False)
        if response.status_code != 200:
            return response.status_code, None
        data = response.json()
        return 200, data if isinstance(data, dict) else None
    except (httpx.HTTPError, ValueError):
        return 0, None
    finally:
        if _client is None:
            client.close()


def _summarize_engine_cluster_queue(profile: dict, route: str | None) -> dict:
    extra: dict[str, object] = {}
    queue_state = profile.get("queueState")
    if not isinstance(queue_state, dict):
        return extra
    extra["queue_state"] = queue_state
    wl = ROUTE_WORKLOAD.get(route or "", "")
    recent = queue_state.get("recent_failures")
    last_failure = recent.get(wl) if isinstance(recent, dict) and wl else None
    if isinstance(last_failure, dict) and last_failure.get("error_code"):
        extra["runtime_readiness"] = "degraded"
        extra["last_error"] = last_failure
        extra["engine_notice"] = (
            f"视频引擎 {wl} 最近启动失败（{last_failure['error_code']}），"
            "提交后将尝试唤醒恢复并允许在排队期取消"
        )
    elif queue_state.get("busy"):
        active = str(queue_state.get("active_task_id") or "").strip()
        extra["engine_notice"] = (
            f"当前执行槽正被前置任务 {active} 占用，提交后将进入排队并允许取消"
            if active else "当前执行槽繁忙，提交后将进入排队并允许取消"
        )
    return extra


def h3_preflight_admission(*, project_id: str, route: str | None = None) -> dict:
    """Read the owning control plane's stop gate without warming a GPU worker.

    A scaled-to-zero worker is expected between operator tasks. The operator,
    not this preflight, owns the lease/warm/submit/reclaim sequence.
    """
    def failed(code: str, message: str, retryable: bool = False) -> dict:
        return {"status": "failed", "operator_app_id": ENGINE_CLUSTER,
                "error": {"code": code, "message": message, "retryable": retryable}}

    status_code, profile = _fetch_engine_cluster_profile(project_id=project_id, timeout=30.0)
    if status_code != 200:
        if status_code in (401, 403):
            return failed("PERMISSION_DENIED", "H3 operator admission could not be verified.", False)
        return failed("operator_unavailable", "H3 operator admission could not be verified.", status_code == 0 or status_code >= 500)
    if (not isinstance(profile, dict) or profile.get("appId") != ENGINE_CLUSTER
            or type(profile.get("stopped")) is not bool):
        return failed("operator_unavailable", "H3 operator returned an invalid admission response.", True)
    if profile["stopped"]:
        return failed("APP_STOPPED", "APP_STOPPED: video-engine-cluster application is stopped")
    out: dict[str, object] = {
        "operator_app_id": ENGINE_CLUSTER,
        "runtime_readiness": "operator_managed",
        "wake_on_task": True,
        "runtime_verified": False,
        "cancellable_while_queued": True,
        "submission_lookup": profile.get("submissionLookup") is True,
    }
    out.update(_summarize_engine_cluster_queue(profile, route))
    return out


def h3_operator_route_health(route: str) -> dict | None:
    """Classify a cold/unreachable direct H3 worker through its owning operator profile."""
    if not operator_url(ENGINE_CLUSTER) or route not in ROUTE_WORKLOAD:
        return None
    status_code, profile = _fetch_engine_cluster_profile(timeout=5.0)
    if status_code != 200 or not isinstance(profile, dict) or profile.get("appId") != ENGINE_CLUSTER:
        return {
            "readiness": "unreachable",
            "operator_managed": True,
            "wake_on_task": False,
            "notice": "video-engine-cluster 控制面不可达",
        }
    if profile.get("stopped") is True:
        return {
            "readiness": "stopped",
            "operator_managed": True,
            "wake_on_task": False,
            "notice": "video-engine-cluster 应用当前已停用",
        }
    wl = ROUTE_WORKLOAD[route]
    queue_state = profile.get("queueState") if isinstance(profile.get("queueState"), dict) else {}
    recent = queue_state.get("recent_failures") if isinstance(queue_state.get("recent_failures"), dict) else {}
    last_failure = recent.get(wl)
    if isinstance(last_failure, dict) and last_failure.get("error_code"):
        return {
            "readiness": "degraded",
            "operator_managed": True,
            "wake_on_task": True,
            "last_error": last_failure,
            "notice": f"视频引擎 {wl} 最近启动失败（{last_failure['error_code']}），提交后将尝试唤醒恢复",
        }
    out: dict[str, object] = {
        "readiness": "scaled_to_zero",
        "operator_managed": True,
        "wake_on_task": True,
        "notice": "视频引擎按需零副本冷待机，提交任务时自动唤醒",
    }
    if queue_state.get("busy"):
        out["queue_busy"] = True
        if queue_state.get("active_task_id"):
            out["active_task_id"] = queue_state["active_task_id"]
    return out


def lookup_h3(project_id: str, key: str) -> dict | None:
    """Only an explicit negative from a recovery-aware operator means absence."""
    if not operator_url(ENGINE_CLUSTER):
        return None
    tool = OPERATORS[ENGINE_CLUSTER]["status_tool"]
    code, body = call_tool(ENGINE_CLUSTER, tool, {"idempotency_key": key}, project_id=project_id)
    data = _shape(code, body, canonical_tool=tool, app_id=ENGINE_CLUSTER, alias=False)
    if code == 404 and data.get("error_code") == "SUBMISSION_NOT_FOUND":
        return None
    tid, state = data.get("task_id"), data.get("status")
    if (code != 200 or data.get("error") or data.get("project_id") != project_id
            or data.get("idempotency_key") != key or not isinstance(tid, str)
            or operator_for_task(tid) != ENGINE_CLUSTER or data.get("video_task_id") != tid
            or not isinstance(state, str) or not state):
        raise RuntimeError("submission_lookup_unavailable")
    return {"task_id": tid, "video_task_id": tid, "project_id": project_id,
            "idempotency_key": key, "status": state}


def status(task_id: str, *, project_id: str = "", action: str = "status") -> dict:
    app_id = operator_for_task(task_id)
    if app_id is None:
        raise KeyError(task_id)
    tool = OPERATORS[app_id]["status_tool"]
    if action == "cancel":
        tool = OPERATORS[app_id]["cancel_tool"]
        if not tool:
            return {
                "error": {
                    "code": "UNSUPPORTED_OPERATION",
                    "message": f"{app_id} does not support MCP cancel forwarding",
                },
                "operator_app_id": app_id,
            }
    elif app_id == MOTION_TRANSFER and action in {"result", "preview"}:
        tool = f"h3motion.{action}"
    status_code, body = call_tool(app_id, tool, {"task_id": task_id}, project_id=project_id)
    shaped = _shape(status_code, body, canonical_tool=tool, app_id=app_id, alias=False)
    if app_id == TELA and isinstance(shaped, dict) and not shaped.get("error"):
        shaped.setdefault("tela_task_path", f"#/apps/tela/tasks/{task_id}")
    return shaped


def _tela_api_url(path: str) -> str:
    mcp_url = operator_url(TELA)
    if not mcp_url:
        return ""
    parts = urlsplit(mcp_url)
    base_path = parts.path.rstrip("/")
    if base_path.endswith("/mcp"):
        base_path = base_path[:-4]
    return urlunsplit((parts.scheme, parts.netloc, f"{base_path}{path}", "", ""))


def list_tela_tasks(*, project_id: str, status: str | None = None, timeout: float = 10.0) -> list[dict]:
    """List visible Tela tasks for an explicit project using the caller's identity.

    Tela control enforces project ACL and excludes hidden tasks. Returns an empty
    list on permission denial or unreachable operator without leaking metadata.
    """
    if not project_id or not operator_url(TELA):
        return []
    caller = _caller()
    user_id = str(caller.get("user_id") or "").strip()
    org_id = str(caller.get("organization_id") or "").strip()
    if not user_id or not org_id:
        return []
    url = _tela_api_url("/api/v1/tasks")
    if not url:
        return []
    headers = {
        "X-User-Id": user_id,
        "X-Organization-Id": org_id,
        "X-Project-Id": project_id,
    }
    client = _client or httpx.Client(timeout=timeout, trust_env=False)
    try:
        response = client.get(url, params={"project_id": project_id}, headers=headers)
    except httpx.HTTPError:
        return []
    finally:
        if _client is None:
            client.close()
    if response.status_code != 200:
        return []
    try:
        payload = response.json()
    except ValueError:
        return []
    raw_items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(raw_items, list):
        return []
    out: list[dict] = []
    for item in raw_items:
        if not isinstance(item, dict) or item.get("hidden"):
            continue
        tid = str(item.get("taskId") or "").strip()
        if not tid:
            continue
        item_status = str(item.get("status") or "")
        if item.get("projectId") != project_id:
            continue
        fixed = _fixed_tela(item.get("fixedMediaId")) if item_status == "succeeded" else None
        if item_status == "succeeded" and not fixed:
            item_status = "archiving" if item.get("archivePending") is True else "unavailable"
        if status and item_status != status:
            continue
        out.append({
            "task_id": tid,
            "video_task_id": tid,
            "project_id": str(item.get("projectId") or project_id),
            "service": "tela",
            "runtime_route": "tela",
            "operator_app_id": TELA,
            "canonical_tool": str(item.get("tool") or "tela.render"),
            "status": item_status,
            "stage": str(item.get("stage") or ""),
            "artifact_id": fixed,
            "created_at": str(item.get("createdAt") or ""),
            "updated_at": str(item.get("updatedAt") or ""),
            "source": str(item.get("source") or ""),
            "tela_task_path": f"#/apps/tela/tasks/{tid}",
        })
    return out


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
                       "cancel_tool": OPERATORS[app_id]["cancel_tool"],
                       "services": sorted(s for s, owner in OPERATOR_FOR_SERVICE.items() if owner == app_id)}
    return out
