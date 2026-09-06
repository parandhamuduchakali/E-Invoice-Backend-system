"""ASGI middleware for request correlation and access logging.

Every HTTP request gets a request id (taken from an incoming ``X-Request-ID``
header or generated), which is:

* stored in :data:`app.logging_config.request_id_var` so every log record
  emitted while handling the request carries it,
* echoed back in the ``X-Request-ID`` response header so a client can quote it
  when reporting a problem,
* written in one summary line per request: method, path, status, duration.

Implemented as pure ASGI (not ``BaseHTTPMiddleware``) so streaming responses
and background tasks are unaffected.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from app.logging_config import request_id_var

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

logger = logging.getLogger("app.access")

REQUEST_ID_HEADER = b"x-request-id"


class RequestContextMiddleware:
    """Assigns a request id, times the request, and logs one access line.

    Args:
        app: The wrapped ASGI application.
        skip_paths: Paths that are not logged (health checks, docs assets).
    """

    def __init__(self, app: ASGIApp, skip_paths: tuple[str, ...] = ("/health",)) -> None:
        self.app = app
        self.skip_paths = skip_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = next((v for k, v in scope.get("headers", []) if k == REQUEST_ID_HEADER), None)
        request_id = incoming.decode("latin-1")[:64] if incoming else uuid.uuid4().hex
        token = request_id_var.set(request_id)

        status_code = 500
        started = time.perf_counter()

        async def send_with_header(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = list(message.get("headers", []))
                headers.append((REQUEST_ID_HEADER, request_id.encode("latin-1")))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_header)
        finally:
            duration_ms = (time.perf_counter() - started) * 1000
            path = scope.get("path", "")
            if path not in self.skip_paths:
                level = logging.ERROR if status_code >= 500 else logging.WARNING if status_code >= 400 else logging.INFO
                logger.log(
                    level,
                    "%s %s -> %d in %.1f ms",
                    scope.get("method", "-"),
                    path + (f"?{scope['query_string'].decode()}" if scope.get("query_string") else ""),
                    status_code,
                    duration_ms,
                    extra={"method": scope.get("method"), "path": path, "status": status_code, "duration_ms": round(duration_ms, 1)},
                )
            request_id_var.reset(token)
