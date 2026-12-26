"""Run the Video app once, isolating H3 callbacks on the cluster-only port."""
from contextlib import ExitStack
import os
import socket

import uvicorn
from starlette.responses import Response


async def serve(scope, receive, send):
    from .server import app

    if scope["type"] in ("http", "websocket"):
        port = scope["server"][1]
        path = scope["path"]
        if port == 8001:
            allowed = (scope.get("method") == "POST" and path in ("/internal/h3/bind", "/internal/h3/archive")
                       and scope.get("raw_path") == path.encode() and not scope["query_string"])
        else:
            allowed = port == 8000 and not path.startswith(("/internal/h3/", "/video/internal/h3/"))
        if not allowed:
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close", "code": 1008})
            return await Response(status_code=404)(scope, receive, send)
    await app(scope, receive, send)


def main():
    bind, archive = (os.getenv(key, "") for key in ("VIDEO_H3_BIND_TOKEN", "VIDEO_H3_ARCHIVE_TOKEN"))
    if bind == archive or any(len(key) < 32 or not key.isascii() or any(c.isspace() for c in key)
                              for key in (bind, archive)):
        raise SystemExit("Missing or invalid H3 bridge credentials")
    # A single ASGI lifespan owns the registry, task pollers and MCP sessions.
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.create_server(("0.0.0.0", port))) for port in (8000, 8001)]
        uvicorn.Server(uvicorn.Config(serve, workers=1, lifespan="on")).run(sockets=sockets)


if __name__ == "__main__":
    main()
