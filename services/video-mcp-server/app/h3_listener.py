"""Run Video once, with a dedicated cluster-only port per operator."""
from contextlib import ExitStack
import os
import socket

import uvicorn
from starlette.responses import Response

BRIDGES = {
    8001: ("h3", ("VIDEO_H3_BIND_TOKEN", "VIDEO_H3_ARCHIVE_TOKEN")),
    8002: ("lipsync", ("VIDEO_LIPSYNC_BIND_TOKEN", "VIDEO_LIPSYNC_ARCHIVE_TOKEN")),
    8003: ("motion", ("VIDEO_MOTION_BIND_TOKEN", "VIDEO_MOTION_ARCHIVE_TOKEN")),
    8004: ("charswap", ("VIDEO_CHARSWAP_BIND_TOKEN", "VIDEO_CHARSWAP_ARCHIVE_TOKEN")),
}
PRIVATE_PATHS = {port: {f"/internal/{name}/archive", f"/internal/{name}/bind"}
                 for port, (name, _) in BRIDGES.items()}
PRIVATE_PREFIXES = tuple(f"{prefix}/internal/{name}/" for name, _ in BRIDGES.values()
                         for prefix in ("", "/video"))


async def serve(scope, receive, send):
    from .server import app

    if scope["type"] in ("http", "websocket"):
        port = scope["server"][1]
        path = scope["path"]
        if port in PRIVATE_PATHS:
            allowed = (scope.get("method") == "POST" and path in PRIVATE_PATHS[port]
                       and scope.get("raw_path") == path.encode() and not scope["query_string"])
        else:
            allowed = port == 8000 and not path.startswith(PRIVATE_PREFIXES)
        if not allowed:
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close", "code": 1008})
            return await Response(status_code=404)(scope, receive, send)
    await app(scope, receive, send)


def listener_ports():
    ports = [8000]
    used = {os.getenv(key) for key in ("TELA_SUBMIT_TOKEN", "TELA_CALLBACK_TOKEN", "VIDEO_MCP_BEARER_TOKEN",
                                      "STUDIO_APP_VIDEO_MCP_TOKEN", "VIDEO_PROJECT_SERVICE_TOKEN",
                                      "VIDEO_ARTIFACT_SERVICE_TOKEN")}
    for port, (name, keys) in BRIDGES.items():
        if not any(key in os.environ for key in keys):
            continue
        for key in keys:
            value = os.getenv(key, "")
            if value in used or len(value) < 32 or not value.isascii() or any(c.isspace() for c in value):
                raise SystemExit(f"Missing or invalid {name} bridge credentials")
            used.add(value)
        ports.append(port)
    if len(ports) == 1:
        raise SystemExit("Missing operator bridge credentials")
    return ports


def main():
    if os.getenv("VIDEO_CHARSWAP_CACHE") == "1":
        from .artifacts import ArtifactStore
        ArtifactStore.from_environment().swap_cache()
    # A single ASGI lifespan owns the registry, task pollers and MCP sessions.
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.create_server(("0.0.0.0", port))) for port in listener_ports()]
        uvicorn.Server(uvicorn.Config(serve, workers=1, lifespan="on")).run(sockets=sockets)


if __name__ == "__main__":
    main()
