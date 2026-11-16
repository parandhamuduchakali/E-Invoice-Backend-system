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
import re
import time
import uuid
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse

from app.config import get_settings
from app.core import metrics, observability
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


class RequestBodyLimitMiddleware:
    """Bound incoming bytes before JSON/multipart parsing and upload spooling."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        content_length = _header(scope, b"content-length")
        if content_length is not None:
            try:
                length = int(content_length)
                if length < 0:
                    raise ValueError
            except ValueError:
                await JSONResponse({"error": "BAD_REQUEST", "detail": "Invalid Content-Length."}, status_code=400)(scope, receive, send)
                return
            if length > self.max_bytes:
                await JSONResponse({"error": "PAYLOAD_TOO_LARGE", "detail": "Request body exceeds the configured limit."}, status_code=413)(scope, receive, send)
                return
        received = 0

        async def bounded_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise HTTPException(413, "Request body exceeds the configured limit.")
            return message

        await self.app(scope, bounded_receive, send)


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
        request_id = incoming if incoming and re.fullmatch(r"[A-Za-z0-9._-]{1,64}", incoming) else uuid.uuid4().hex
        token = request_id_var.set(request_id)
        # Read by app.services.audit_service so audit rows carry the caller's
        # identity without every service taking a Request parameter.
        ip_token = client_ip_var.set(caller_ip(scope))
        agent_token = user_agent_var.set((_header(scope, USER_AGENT_HEADER) or "")[:USER_AGENT_MAX_LENGTH] or None)

        status_code = 500
        started = time.perf_counter()
        telemetry_span = observability.start_request(scope.get("method", "OTHER"))

        async def send_with_header(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = list(message.get("headers", []))
                headers.append((REQUEST_ID_HEADER, request_id.encode("latin-1")))
                present = {name.lower() for name, _ in headers}
                for name, value in (
                    (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
                ):
                    if name not in present:
                        headers.append((name, value))
                if scope.get("path", "").startswith("/api/") and b"cache-control" not in present:
                    headers.append((b"cache-control", b"no-store"))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_header)
        finally:
            try:
                elapsed = time.perf_counter() - started
                duration_ms = elapsed * 1000
                observability.finish_request(telemetry_span, scope, status_code, duration_ms)
                raw_method = scope.get("method", "OTHER")
                method = raw_method if raw_method in {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"} else "OTHER"
                route = metrics.route_template(scope)
                try:
                    metrics.observe_request(method, route, status_code, elapsed)
                except Exception:
                    logger.debug("Request metrics could not be recorded.")
                if scope.get("path", "") not in self.skip_paths:
                    level = logging.ERROR if status_code >= 500 else logging.WARNING if status_code >= 400 else logging.INFO
                    logger.log(
                        level, "%s %s -> %d in %.1f ms", method, route, status_code, duration_ms,
                        extra={"method": method, "path": route, "status": status_code, "duration_ms": round(duration_ms, 1)},
                    )
            finally:
                request_id_var.reset(token)
                client_ip_var.reset(ip_token)
                user_agent_var.reset(agent_token)
