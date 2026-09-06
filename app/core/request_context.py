"""Per-request context that is awkward to thread through call signatures.

:class:`app.middleware.RequestContextMiddleware` fills these in at the edge of
every HTTP request; :mod:`app.services.audit_service` reads them so an audit row
can carry the caller's address, user agent and request id without every service
function growing a ``request`` parameter.

Values are :class:`~contextvars.ContextVar`s, so they are per-task and safe
under concurrency.  Outside a request (a worker, a test calling a service
directly) they read as ``None``.
"""

from __future__ import annotations

from contextvars import ContextVar

from app.logging_config import request_id_var

# Caller address, already resolved against ``TRUST_PROXY_HEADERS``.
client_ip_var: ContextVar[str | None] = ContextVar("client_ip", default=None)
# Raw User-Agent header, truncated to what the audit column holds.
user_agent_var: ContextVar[str | None] = ContextVar("user_agent", default=None)

USER_AGENT_MAX_LENGTH = 255


def current_request_id() -> str | None:
    """The id of the request being handled, or None outside one."""
    return request_id_var.get() or None


def current_ip() -> str | None:
    """The caller's address for the request being handled, or None."""
    return client_ip_var.get()


def current_user_agent() -> str | None:
    """The caller's User-Agent for the request being handled, or None."""
    return user_agent_var.get()
