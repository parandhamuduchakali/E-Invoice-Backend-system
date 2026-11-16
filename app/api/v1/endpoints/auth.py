"""Authentication endpoints — registration, login, token refresh, password reset.

Routes
------
POST /api/v1/auth/register          Create a new account (manager; first account = admin).
POST /api/v1/auth/login             Authenticate; access token in the body, refresh in a cookie (rate limited).
POST /api/v1/auth/refresh           Exchange the refresh cookie for a new token pair.
POST /api/v1/auth/logout            Revoke the refresh token, clear the cookie, end the session.
POST /api/v1/auth/mfa/verify        Second step of sign-in for accounts with a second factor.
POST /api/v1/auth/mfa/setup         Begin enrolling an authenticator app (signed in).
POST /api/v1/auth/mfa/enable        Confirm enrolment with a code; returns recovery codes once.
POST /api/v1/auth/mfa/disable       Turn the second factor off (needs a current or recovery code).
POST /api/v1/auth/forgot-password   Email a single-use reset link (always 202; rate limited).
POST /api/v1/auth/reset-password    Set a new password with the emailed token.
GET  /api/v1/auth/me                Return the current authenticated user.

Refresh tokens are delivered as an HttpOnly cookie rather than in the JSON body
— see :mod:`app.core.auth_cookies` for why and for the non-browser escape hatch.
Every outcome here is written to the audit trail, failed logins included; those
use :func:`app.services.audit_service.record_detached` because the request
session is rolled back when the login raises.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core import auth_cookies, rate_limit
from app.core.dependencies import get_current_user
from app.core.permissions import workspace_id
from app.database import get_db
from app.exceptions import AppError, InvalidTokenError, ServiceUnavailableError
from app.middleware import caller_ip
from app.models.audit import AuditAction
from app.models.user import User
from app.schemas.user import (
    ForgotPasswordRequest,
    MfaChallengeResponse,
    MfaCodeRequest,
    MfaEnabledResponse,
    MfaSetupResponse,
    MfaVerifyRequest,
    RefreshRequest,
    ResetPasswordRequest,
    TokenResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
)
from app.services import audit_service, auth_service, mfa_service, password_reset_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _client_ip(request: Request) -> str:
    """The address the rate limiters key on.

    Shares :func:`app.middleware.caller_ip` with the access log and the audit
    trail so all three agree on who the caller is — including the rule that
    ``X-Forwarded-For`` is only honoured when ``TRUST_PROXY_HEADERS=true``,
    since a client-supplied header would otherwise let a caller present a fresh
    address on every request and never trip a limiter.
    """
    return caller_ip(request.scope)


def _frontend_base_url(request: Request) -> str:
    """Where password-reset links point.

    ``FRONTEND_URL`` decides it, and production refuses to start without one.
    The fallback is deliberately narrow: ``/forgot-password`` is unauthenticated,
    so anyone who can reach it could otherwise put their own host in a real
    user's reset email and be handed the token when the victim clicks. CORS does
    not stop that — it constrains browsers, not ``curl``. So the ``Origin`` is
    honoured only when this deployment already lists it, and ``Referer`` (just as
    forgeable, and it leaks paths) is not consulted at all.
    """
    settings = get_settings()
    configured = settings.frontend_url.strip()
    if configured:
        return configured.rstrip("/")
    origin = (request.headers.get("origin") or "").strip().rstrip("/")
    if origin and origin in {allowed.rstrip("/") for allowed in settings.origins_list}:
        return origin
    # Host is caller-controlled too. Even development reset emails must use a
    # configured destination rather than reflecting the request's Host header.
    for allowed in settings.origins_list:
        if allowed != "*":
            return allowed.rstrip("/")
    raise ServiceUnavailableError("Configure FRONTEND_URL before requesting password resets.")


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
    user = await auth_service.register_user(db, payload)
    await audit_service.record(
        db,
        action=AuditAction.REGISTERED,
        entity_type="auth",
        entity_id=user.id,
        summary=f"Registered account '{user.email}' as {user.role.value}.",
        workspace_id=user.organization_id or user.id,
        actor_email=user.email,
        changes=audit_service.context(role=user.role.value, full_name=user.full_name),
    )
    return user


@router.post(
    "/login",
    response_model=TokenResponse | MfaChallengeResponse,
    summary="Authenticate and receive access + refresh tokens",
)
async def login(
    payload: UserLoginRequest,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse | MfaChallengeResponse:
    """Authenticate with email and password.

    The access token is returned in the body; the refresh token is set as an
    HttpOnly cookie and is absent from the body unless ``REFRESH_TOKEN_IN_BODY``
    is enabled (see :mod:`app.core.auth_cookies`).

    Attempts are rate limited per client IP and email (``LOGIN_RATE_LIMIT_*``);
    a successful login resets the counter.  Both outcomes are audited.

    For an account with a second factor the response is an
    :class:`MfaChallengeResponse` instead: no session is issued until the code
    is presented at ``POST /auth/mfa/verify``.

    Raises:
        401 Unauthorised: When credentials are invalid or account is inactive.
        429 Too Many Requests: When the limiter trips (see ``Retry-After``).
    """
    key = f"{_client_ip(request)}|{payload.email.lower()}"
    await rate_limit.check(key)
    logger.info("Received login request for '%s'.", payload.email)

    try:
        tokens = await auth_service.login_user(db, payload.email, payload.password)
    except AppError as exc:
        # Attributed to the targeted account's workspace when the address is a
        # real one, so its manager sees attempts against their own team rather
        # than only a platform admin. ``actor_id`` stays null: whoever typed the
        # wrong password is not established to be that user.
        target = await auth_service.load_user(db, payload.email)
        # The request session is discarded when this propagates, so the failure
        # is written through its own connection: a trail that records only
        # successful logins is no use to whoever has to investigate the
        # unsuccessful ones.
        await audit_service.record_detached(
            action=AuditAction.LOGIN_FAILED,
            entity_type="auth",
            entity_id=target.id if target else None,
            summary=f"Failed login for '{payload.email}': {exc.message}",
            actor_email=payload.email,
            workspace_id=(target.organization_id or target.id) if target else None,
        )
        raise

    await rate_limit.reset(key)
    if isinstance(tokens, MfaChallengeResponse):
        # Password accepted, session withheld. Not audited as a sign-in: the
        # sign-in is the successful second step.
        return tokens

    user = await auth_service.load_user(db, payload.email)
    await audit_service.record(
        db,
        action=AuditAction.LOGIN_SUCCEEDED,
        entity_type="auth",
        entity_id=user.id if user else None,
        summary=f"Signed in as '{payload.email}'.",
        actor=user,
    )
    return auth_cookies.attach(response, tokens)


@router.post("/mfa/verify", response_model=TokenResponse, summary="Complete sign-in with a second factor")
async def mfa_verify(
    payload: MfaVerifyRequest,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """Trade the challenge from ``/login`` plus a TOTP or recovery code for a session.

    Rate limited like login, keyed on the caller's address: the challenge token
    is short-lived, but six digits must not be guessable inside its lifetime.

    Raises:
        401 Unauthorised: Wrong or replayed code, or an expired challenge.
        429 Too Many Requests: Too many attempts from one address.
    """
    await rate_limit.check(f"mfa|{_client_ip(request)}")
    try:
        tokens, user, kind = await auth_service.complete_mfa_login(db, payload.mfa_token, payload.code)
    except AppError as exc:
        await audit_service.record_detached(
            action=AuditAction.MFA_FAILED,
            entity_type="auth",
            summary=f"Second-factor check failed: {exc.message}",
        )
        raise
    await audit_service.record(
        db,
        action=AuditAction.LOGIN_SUCCEEDED,
        entity_type="auth",
        entity_id=user.id,
        summary=f"Signed in as '{user.email}' with a second factor ({kind}).",
        actor=user,
        changes=audit_service.context(second_factor=kind),
    )
    return auth_cookies.attach(response, tokens)


@router.post("/mfa/setup", response_model=MfaSetupResponse, summary="Begin enrolling an authenticator app")
async def mfa_setup(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> MfaSetupResponse:
    """Generate a seed and return it for the user's authenticator app.

    Nothing changes about sign-in until ``/mfa/enable`` confirms a code from
    the app, so an abandoned enrolment cannot lock anyone out.

    Raises:
        422 Unprocessable Entity: The second factor is already enabled.
    """
    await mfa_service.lock_user(db, current_user)
    secret, url = mfa_service.begin_enrolment(current_user)
    await db.flush()
    return MfaSetupResponse(secret=secret, otpauth_url=url)


@router.post("/mfa/enable", response_model=MfaEnabledResponse, summary="Turn the second factor on")
async def mfa_enable(
    payload: MfaCodeRequest,
    response: Response,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> MfaEnabledResponse:
    """Confirm the authenticator produces valid codes, then require it at sign-in.

    Returns the recovery codes **once**; they are stored only as hashes.

    Every session opened before this call is revoked, since none of them ever
    met the second factor — people turn this on precisely when they suspect
    someone else is in the account. The caller gets a replacement pair in the
    response and the usual refresh cookie, so enrolment does not sign them out.

    Raises:
        401 Unauthorised: The code did not verify.
        422 Unprocessable Entity: No enrolment in progress, or already enabled.
    """
    await mfa_service.lock_user(db, current_user)
    codes = mfa_service.confirm_enrolment(current_user, payload.code)
    await db.flush()
    tokens = auth_service.issue_tokens(current_user)
    await audit_service.record(
        db,
        action=AuditAction.MFA_ENABLED,
        entity_type="user",
        entity_id=current_user.id,
        summary="Enabled two-factor authentication; sessions opened before it were revoked.",
        actor=current_user,
        workspace_id=workspace_id(current_user),
    )
    auth_cookies.attach(response, tokens)
    return MfaEnabledResponse(
        recovery_codes=codes, access_token=tokens.access_token, expires_in=tokens.expires_in
    )


@router.post(
    "/mfa/disable",
    status_code=status.HTTP_204_NO_CONTENT,
    response_model=None,
    response_class=Response,
    summary="Turn the second factor off",
)
async def mfa_disable(
    payload: MfaCodeRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Disable the second factor. Needs a current TOTP code or a recovery code,
    so a stolen session alone cannot remove the protection.

    Raises:
        401 Unauthorised: The code did not verify.
        422 Unprocessable Entity: The second factor is not enabled.
    """
    await mfa_service.lock_user(db, current_user)
    mfa_service.disable(current_user, payload.code)
    await db.flush()
    await audit_service.record(
        db,
        action=AuditAction.MFA_DISABLED,
        entity_type="user",
        entity_id=current_user.id,
        summary="Disabled two-factor authentication.",
        actor=current_user,
        workspace_id=workspace_id(current_user),
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/refresh", response_model=TokenResponse, summary="Refresh the session")
async def refresh(
    request: Request,
    response: Response,
    payload: RefreshRequest | None = None,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """Exchange a valid refresh token for a new access + refresh token pair.

    Browsers send no body at all — the token rides in the HttpOnly cookie.  A
    body is still accepted for API clients that hold the token themselves.  The
    rotated refresh token replaces the cookie.

    Not audited: the SPA calls this on a timer, so recording it would bury the
    events a reviewer is looking for under one row per half hour per session.
    The sign-in that started the session is recorded instead.

    Raises:
        401 Unauthorised: No token presented, or the token is invalid, expired,
            revoked by a password reset, or the account is deactivated.
        403 Forbidden: An untrusted browser origin presented the refresh cookie.
    """
    tokens = await auth_service.refresh_tokens(db, auth_cookies.presented(request, payload))
    return auth_cookies.attach(response, tokens)


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    response_model=None,
    response_class=Response,
    summary="End the session and clear the refresh cookie",
)
async def logout(
    request: Request,
    payload: RefreshRequest | None = None,
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Clear the refresh cookie so the session cannot be renewed.

    Deliberately unauthenticated and always ``204``: a client whose access
    token has already expired must still be able to drop its cookie, and a
    caller with no session has nothing to report.  The refresh token is
    revoked server-side so a copy taken earlier is useless from now on; the
    access token is stateless and simply falls out of the SPA's memory. To
    revoke every outstanding token at once, change the password, which bumps
    ``token_version``.

    Cookie-authenticated requests from an untrusted browser origin are refused
    with 403, before rotating/revoking a token or clearing the cookie.
    """
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    auth_cookies.clear(response)

    # The body is read as well as the cookie, so an integration running with
    # REFRESH_TOKEN_IN_BODY can revoke its token instead of waiting a week for
    # it to expire on its own.
    try:
        presented = auth_cookies.presented(request, payload)
    except InvalidTokenError:
        # A missing session is already signed out. Still expire any stale
        # browser cookie and keep logout safe to retry.
        return response
    if presented:
        # Revoked server-side, not merely dropped by the browser: a copy taken
        # earlier stops working now, not when it expires.
        user = await auth_service.revoke_refresh_token(db, presented)
        if user is not None:
            await audit_service.record(
                db,
                action=AuditAction.LOGOUT,
                entity_type="auth",
                entity_id=user.id,
                summary=f"Signed out '{user.email}'; refresh token revoked.",
                actor=user,
            )
    return response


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
    await rate_limit.check(f"forgot|{_client_ip(request)}|{payload.email.lower()}")
    logger.info("Password reset requested for '%s'.", payload.email)
    await password_reset_service.request_reset(db, payload.email, _frontend_base_url(request))
    # Recorded for every address, registered or not: the trail has to show the
    # attempt.  The response is a bare 202 either way, so this reveals nothing
    # to the caller.
    await audit_service.record(
        db,
        action=AuditAction.PASSWORD_RESET_REQUESTED,
        entity_type="auth",
        summary=f"Password reset requested for '{payload.email}'.",
        actor_email=payload.email,
    )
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
    await rate_limit.check(f"reset|{_client_ip(request)}")
    user = await password_reset_service.reset_password(db, payload.token, payload.new_password)
    await audit_service.record(
        db,
        action=AuditAction.PASSWORD_RESET_COMPLETED,
        entity_type="auth",
        entity_id=user.id,
        summary=f"Password reset completed for '{user.email}'; all sessions were signed out.",
        actor=user,
        workspace_id=workspace_id(user),
    )
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    # The old session is dead (token_version has moved on): drop the stale
    # cookie rather than leaving the browser to present it and collect a 401.
    auth_cookies.clear(response)
    return response


@router.get(
    "/me",
    response_model=UserResponse,
    summary="Return the currently authenticated user",
)
async def get_me(current_user: User = Depends(get_current_user)) -> UserResponse:
    """Return the profile of the authenticated caller."""
    return UserResponse.model_validate(current_user)
