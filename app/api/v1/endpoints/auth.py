"""Authentication endpoints — registration, login, token refresh, password reset.

Routes
------
POST /api/v1/auth/register          Create a new account (manager; first account = admin).
POST /api/v1/auth/login             Authenticate and receive access + refresh tokens (rate limited).
POST /api/v1/auth/refresh           Exchange a refresh token for a new token pair.
POST /api/v1/auth/forgot-password   Email a single-use reset link (always 202; rate limited).
POST /api/v1/auth/reset-password    Set a new password with the emailed token.
GET  /api/v1/auth/me                Return the current authenticated user.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.dependencies import get_current_user
from app.core.rate_limit import login_limiter
from app.database import get_db
from app.models.user import User
from app.schemas.user import (
    ForgotPasswordRequest,
    RefreshRequest,
    ResetPasswordRequest,
    TokenResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
)
from app.services import auth_service, password_reset_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _frontend_base_url(request: Request) -> str:
    """Where password-reset links should point: ``FRONTEND_URL`` if set, else the caller's origin."""
    configured = get_settings().frontend_url.strip()
    if configured:
        return configured
    origin = request.headers.get("origin") or request.headers.get("referer")
    if origin:
        return origin.split("?")[0].rstrip("/").removesuffix("/login").removesuffix("/forgot-password")
    return str(request.base_url).rstrip("/")


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
)
async def register(
    payload: UserRegisterRequest,
    db: AsyncSession = Depends(get_db),
) -> UserResponse:
    """Create a new account.

    The first account becomes ``admin``; later self-registrations become
    ``manager`` and can be disabled with ``ALLOW_SELF_REGISTRATION=false``.

    Raises:
        403 Forbidden: Self-registration disabled.
        409 Conflict: When the email is already registered.
    """
    logger.info("Received registration request for '%s'.", payload.email)
    return await auth_service.register_user(db, payload)


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Authenticate and receive access + refresh tokens",
)
async def login(
    payload: UserLoginRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """Authenticate with email and password.

    Attempts are rate limited per client IP and email (``LOGIN_RATE_LIMIT_*``);
    a successful login resets the counter.

    Raises:
        401 Unauthorised: When credentials are invalid or account is inactive.
        429 Too Many Requests: When the limiter trips (see ``Retry-After``).
    """
    key = f"{_client_ip(request)}|{payload.email.lower()}"
    login_limiter().check(key)
    logger.info("Received login request for '%s'.", payload.email)
    tokens = await auth_service.login_user(db, payload.email, payload.password)
    login_limiter().reset(key)
    return tokens


@router.post("/refresh", response_model=TokenResponse, summary="Refresh the session")
async def refresh(
    payload: RefreshRequest,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """Exchange a valid refresh token for a new access + refresh token pair.

    Raises:
        401 Unauthorised: Refresh token invalid/expired, revoked by a password
            reset, or account deactivated.
    """
    return await auth_service.refresh_tokens(db, payload.refresh_token)


@router.post(
    "/forgot-password",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=None,
    response_class=Response,
    summary="Email a password reset link",
)
async def forgot_password(
    payload: ForgotPasswordRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Send a single-use reset link to the address, if an active account uses it.

    The response is ``202`` whether or not the account exists, so the endpoint
    cannot be used to discover registered emails.  With ``EMAIL_BACKEND=console``
    the link is written to the server log instead of being sent.

    Raises:
        429 Too Many Requests: Same limiter as login, keyed per IP + email.
        503 Service Unavailable: SMTP backend selected but delivery failed.
    """
    login_limiter().check(f"forgot|{_client_ip(request)}|{payload.email.lower()}")
    logger.info("Password reset requested for '%s'.", payload.email)
    await password_reset_service.request_reset(db, payload.email, _frontend_base_url(request))
    return Response(status_code=status.HTTP_202_ACCEPTED)


@router.post(
    "/reset-password",
    status_code=status.HTTP_204_NO_CONTENT,
    response_model=None,
    response_class=Response,
    summary="Set a new password using a reset token",
)
async def reset_password(
    payload: ResetPasswordRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Redeem the emailed token and set a new password.

    All sessions that existed before the reset are signed out; the user logs in
    again with the new password.

    Raises:
        400 Bad Request: Token unknown, already used, or expired.
        429 Too Many Requests: Too many attempts from one IP.
    """
    login_limiter().check(f"reset|{_client_ip(request)}")
    await password_reset_service.reset_password(db, payload.token, payload.new_password)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/me",
    response_model=UserResponse,
    summary="Return the currently authenticated user",
)
async def get_me(current_user: User = Depends(get_current_user)) -> UserResponse:
    """Return the profile of the authenticated caller."""
    return UserResponse.model_validate(current_user)
