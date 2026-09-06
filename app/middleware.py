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

from app.config import get_settings
from app.core import metrics
from app.core.request_context import (
    USER_AGENT_MAX_LENGTH,
    client_ip_var,
    user_agent_var,
)
from app.logging_config import request_id_var

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

logger = logging.getLogger("app.access")

REQUEST_ID_HEADER = b"x-request-id"
FORWARDED_FOR_HEADER = b"x-forwarded-for"
USER_AGENT_HEADER = b"user-agent"


def _header(scope: Scope, name: bytes) -> str | None:
    """The first value of ``name`` in the ASGI scope, decoded, or None."""
    raw = next((v for k, v in scope.get("headers", []) if k == name), None)
    return raw.decode("latin-1") if raw is not None else None


def caller_ip(scope: Scope) -> str:
    """The address to attribute the request to.

    ``X-Forwarded-For`` is only believed when ``TRUST_PROXY_HEADERS=true``, for
    the same reason the login limiter does not believe it by default: the header
    is client-supplied, so trusting it without a proxy that overwrites it lets a
    caller claim any address they like.
    """
    if get_settings().trust_proxy_headers:
        forwarded = _header(scope, FORWARDED_FOR_HEADER)
        if forwarded:
            return forwarded.split(",")[0].strip()[:64]
    client = scope.get("client")
    return client[0] if client else "unknown"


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

        incoming = _header(scope, REQUEST_ID_HEADER)
        request_id = incoming[:64] if incoming else uuid.uuid4().hex
        token = request_id_var.set(request_id)
        # Read by app.services.audit_service so audit rows carry the caller's
        # identity without every service taking a Request parameter.
        ip_token = client_ip_var.set(caller_ip(scope))
        agent_token = user_agent_var.set((_header(scope, USER_AGENT_HEADER) or "")[:USER_AGENT_MAX_LENGTH] or None)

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
            elapsed = time.perf_counter() - started
            duration_ms = elapsed * 1000
            path = scope.get("path", "")
            # Labelled by route template, never the resolved path: one series
            # per route rather than one per invoice id.
            metrics.observe_request(
                scope.get("method", "-"), metrics.route_template(scope), status_code, elapsed
            )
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
            client_ip_var.reset(ip_token)
            user_agent_var.reset(agent_token)
