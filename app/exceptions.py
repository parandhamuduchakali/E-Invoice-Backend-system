"""Custom exception hierarchy and FastAPI exception handlers.

All domain errors inherit from :class:`AppError` so callers can catch a
single base class.  Each subclass maps to an appropriate HTTP status code
via the registered handlers in :func:`register_exception_handlers`.

Usage::

    from app.exceptions import NotFoundError
    raise NotFoundError("Invoice", invoice_id)
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


# ── Base ──────────────────────────────────────────────────────────────────


class AppError(Exception):
    """Root exception for all application-level errors.

    Attributes:
        message: Human-readable description of the error.
        status_code: HTTP status code to return to the client.
        error_code: Machine-readable error identifier for clients.
    """

    status_code: int = 500
    error_code: str = "INTERNAL_ERROR"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message

    def to_dict(self) -> dict[str, str]:
        """Serialises the error to a JSON-compatible dict."""
        return {"error": self.error_code, "detail": self.message}


# ── 400 Bad Request ───────────────────────────────────────────────────────


class BadRequestError(AppError):
    """Raised for malformed or logically invalid requests."""

    status_code = 400
    error_code = "BAD_REQUEST"


# ── 401 Unauthorised ──────────────────────────────────────────────────────


class AuthenticationError(AppError):
    """Raised when credentials are missing or invalid."""

    status_code = 401
    error_code = "AUTHENTICATION_ERROR"


class InvalidTokenError(AppError):
    """Raised when a JWT token cannot be decoded or has expired."""

    status_code = 401
    error_code = "INVALID_TOKEN"


# ── 403 Forbidden ─────────────────────────────────────────────────────────


class PermissionDeniedError(AppError):
    """Raised when an authenticated user lacks required permission."""

    status_code = 403
    error_code = "PERMISSION_DENIED"


# ── 404 Not Found ─────────────────────────────────────────────────────────


class NotFoundError(AppError):
    """Raised when a requested resource does not exist.

    Args:
        resource: Human-readable resource type (e.g. ``"Invoice"``).
        identifier: The ID or key used in the lookup.
    """

    status_code = 404
    error_code = "NOT_FOUND"

    def __init__(self, resource: str, identifier: int | str) -> None:
        super().__init__(f"{resource} with id '{identifier}' was not found.")
        self.resource = resource
        self.identifier = identifier


# ── 409 Conflict ──────────────────────────────────────────────────────────


class ConflictError(AppError):
    """Raised when a resource already exists (e.g. duplicate email)."""

    status_code = 409
    error_code = "CONFLICT"


# ── 422 Unprocessable ─────────────────────────────────────────────────────


class BusinessRuleError(AppError):
    """Raised when an operation violates a business rule.

    Examples: deleting a paid invoice, negative tax rate, etc.
    """

    status_code = 422
    error_code = "BUSINESS_RULE_VIOLATION"


# ── 413 Payload Too Large ─────────────────────────────────────────────────


class PayloadTooLargeError(AppError):
    """Raised when an uploaded file exceeds the configured size limit."""

    status_code = 413
    error_code = "PAYLOAD_TOO_LARGE"


# ── 429 Too Many Requests ─────────────────────────────────────────────────


class RateLimitedError(AppError):
    """Raised when a caller exceeds a rate limit (e.g. login attempts).

    Args:
        message: Human-readable description.
        retry_after: Seconds until the caller may try again (sent as ``Retry-After``).
    """

    status_code = 429
    error_code = "RATE_LIMITED"

    def __init__(self, message: str, retry_after: int) -> None:
        super().__init__(message)
        self.retry_after = max(1, int(retry_after))


# ── 503 Service Unavailable ───────────────────────────────────────────────


class ServiceUnavailableError(AppError):
    """Raised when an optional subsystem (e.g. the OCR engine) is not installed."""

    status_code = 503
    error_code = "SERVICE_UNAVAILABLE"


# ── Handlers ──────────────────────────────────────────────────────────────


def register_exception_handlers(app: FastAPI) -> None:
    """Attaches global exception handlers to a FastAPI application.

    Args:
        app: The FastAPI application instance to configure.
    """

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default includes the rejected `input`, which may be a
        # password, reset token or an entire submitted invoice. Clients only
        # need the field location and validation message.
        errors = [{key: error[key] for key in ("type", "loc", "msg") if key in error} for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        logger.warning(
            "Application error: %s — %s %s",
            exc.message,
            request.method,
            request.url.path,
            extra={"error_code": exc.error_code, "status_code": exc.status_code},
        )
        headers = {"Retry-After": str(exc.retry_after)} if isinstance(exc, RateLimitedError) else None
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict(), headers=headers)

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "Unhandled exception on %s %s",
            request.method,
            request.url.path,
        )
        return JSONResponse(
            status_code=500,
            content={"error": "INTERNAL_ERROR", "detail": "An unexpected error occurred."},
        )
