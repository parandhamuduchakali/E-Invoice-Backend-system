"""Authentication service — registration, login, and token issuance.

This module contains pure business logic with no FastAPI-specific code.
All database access is performed through the injected AsyncSession.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_refresh_token,
    hash_password,
    token_user_id,
    verify_password,
)
from app.exceptions import (
    AuthenticationError,
    ConflictError,
    InvalidTokenError,
    PermissionDeniedError,
    ServiceUnavailableError,
)
from app.models.audit import AuditAction
from app.models.revoked_token import RevokedRefreshToken
from app.models.user import User, UserRole
from app.schemas.user import MfaChallengeResponse, TokenResponse, UserRegisterRequest, UserResponse
from app.services import mfa_service

logger = logging.getLogger(__name__)

# Verified instead of a real hash when the email is unknown, so a failed login
# costs the same whether or not the account exists. Computed once at import.
_DUMMY_PASSWORD_HASH = hash_password("password-that-is-never-valid")


async def register_user(
    db: AsyncSession,
    payload: UserRegisterRequest,
) -> UserResponse:
    """Creates a new user account.

    Args:
        db: Active database session.
        payload: Validated registration data from the request body.

    Returns:
        The newly created user as a :class:`~app.schemas.user.UserResponse`.

    Raises:
        ConflictError: When the email address is already registered.
    """
    logger.info("Registering new user with email '%s'.", payload.email)

    # Self-registration creates a workspace owner. The very first account on
    # an empty system becomes the platform admin so someone can manage users.
    await _serialize_registration(db)
    existing = (await db.execute(select(func.count(User.id)))).scalar_one()
    if existing and not get_settings().allow_self_registration:
        raise PermissionDeniedError(
            "Self-registration is disabled. Ask a manager or admin to create your account."
        )
    role = UserRole.ADMIN if existing == 0 else UserRole.MANAGER

    user = User(
        email=payload.email,
        full_name=payload.full_name,
        hashed_password=hash_password(payload.password),
        role=role,
        is_admin=role == UserRole.ADMIN,
    )
    db.add(user)

    try:
        await db.flush()  # Detect unique-constraint violations before commit.
    except IntegrityError:
        await db.rollback()
        logger.warning("Registration failed — email '%s' already exists.", payload.email)
        raise ConflictError(f"The email address '{payload.email}' is already registered.")

    logger.info("User id=%d registered successfully.", user.id)
    return UserResponse.model_validate(user)


async def _serialize_registration(db: AsyncSession) -> None:
    """Make bootstrap election atomic across processes, including an empty DB.

    Locking a selected user cannot protect the first registration: there is no
    user row yet. SQLite's write lock and PostgreSQL's transaction advisory lock
    both survive until the registration commits or rolls back.
    """
    dialect = db.get_bind().dialect.name
    if dialect == "sqlite":
        await db.execute(
            update(User).where(User.id == -1)
            .values(token_version=User.token_version)
            .execution_options(autoflush=False, synchronize_session=False)
        )
    elif dialect == "postgresql":
        acquired = (await db.execute(select(func.pg_try_advisory_xact_lock(1162432086)))).scalar_one()
        if not acquired:
            raise ServiceUnavailableError("Another registration is in progress. Please retry.")
    else:
        raise ServiceUnavailableError("Registration is unavailable for this database backend.")


async def login_user(
    db: AsyncSession,
    email: str,
    password: str,
) -> TokenResponse | MfaChallengeResponse:
    """Authenticates a user and issues a session — or a second-factor challenge.

    Args:
        db: Active database session.
        email: The email address to authenticate.
        password: The plaintext password to verify.

    Returns:
        A :class:`~app.schemas.user.TokenResponse` when the account has no
        second factor; otherwise a :class:`~app.schemas.user.MfaChallengeResponse`
        whose token the client trades, together with a TOTP code, at
        ``POST /auth/mfa/verify``. The password step alone never yields a session
        for an MFA-enabled account.

    Raises:
        AuthenticationError: When the credentials are invalid or the account
            is inactive.
    """
    logger.info("Login attempt for email '%s'.", email)

    try:
        result = await db.execute(select(User).where(User.email == email))
        user: User | None = result.scalar_one_or_none()
    except Exception:
        logger.exception("Database error during login for '%s'.", email)
        raise

    # Always run one bcrypt verification, even when the address is unknown:
    # short-circuiting on ``user is None`` would return in microseconds while a
    # real address costs tens of milliseconds, which is a reliable oracle for
    # enumerating registered users.
    hashed = user.hashed_password if user is not None else _DUMMY_PASSWORD_HASH
    password_ok = verify_password(password, hashed)

    if user is None or not password_ok:
        logger.warning("Failed login attempt for email '%s'.", email)
        raise AuthenticationError("Invalid email address or password.")

    if not user.is_active:
        logger.warning("Disabled account login attempt for email '%s'.", email)
        raise AuthenticationError("This account has been deactivated.")

    if user.mfa_enabled:
        token, expires_in = mfa_service.issue_challenge(user)
        logger.info("User id=%d passed the password step; second factor required.", user.id)
        return MfaChallengeResponse(mfa_token=token, expires_in=expires_in)

    logger.info("User id=%d logged in successfully.", user.id)
    return issue_tokens(user)


async def complete_mfa_login(db: AsyncSession, mfa_token: str, code: str) -> tuple[TokenResponse, User, str]:
    """Second step of sign-in for an MFA-enabled account.

    Returns:
        ``(tokens, user, kind)`` where ``kind`` is ``totp`` or ``recovery``.

    Raises:
        InvalidTokenError: The challenge token is missing, wrong, or expired.
        AuthenticationError: Wrong code, replayed code, or account deactivated.
    """
    challenge = mfa_service.decode_challenge(mfa_token)
    user = (
        await db.execute(select(User).where(User.id == token_user_id(challenge)))
    ).scalar_one_or_none()
    if user is None or not user.is_active:
        raise AuthenticationError("Account not found or deactivated.")
    await mfa_service.lock_user(db, user)
    if not user.is_active:
        raise AuthenticationError("Account not found or deactivated.")
    if challenge.get("ver") != (user.token_version or 0):
        raise InvalidTokenError("This sign-in challenge was revoked. Please sign in again.")
    if not user.mfa_enabled:
        # Enrolment was undone between the two steps; the password alone is
        # no longer enough to have proven anything current. Start over.
        raise AuthenticationError("Two-factor authentication is not enabled for this account. Sign in again.")
    kind = await mfa_service.complete_challenge(db, user, code)
    logger.info("User id=%d completed the second factor (%s).", user.id, kind)
    return issue_tokens(user), user, kind


async def load_user(db: AsyncSession, email: str) -> User | None:
    """The account for ``email``, or None when there is none.

    Used after a successful login to attribute the audit event to a real user
    row; the login path itself works from the same lookup, so this is a cheap
    identity-map hit rather than a second round trip.
    """
    return (await db.execute(select(User).where(User.email == email))).scalar_one_or_none()


def issue_tokens(user: User) -> TokenResponse:
    # ``ver`` ties the tokens to the user's current token_version; a password
    # reset bumps it, which revokes every token issued before.
    claims = {"ver": user.token_version or 0, "uid": user.id}
    access, expires_in = create_access_token(subject=user.email, extra_claims=claims)
    refresh, refresh_expires_in = create_refresh_token(subject=user.email, extra_claims=claims)
    return TokenResponse(
        access_token=access, expires_in=expires_in,
        refresh_token=refresh, refresh_expires_in=refresh_expires_in,
    )


async def refresh_tokens(db: AsyncSession, refresh_token: str) -> TokenResponse:
    """Exchanges a valid refresh token for a new access + refresh token pair.

    The user is re-loaded so a deactivated account cannot keep renewing.

    Raises:
        InvalidTokenError: Token malformed, expired, or not a refresh token.
        AuthenticationError: Account missing or deactivated.
    """
    payload = decode_refresh_token(refresh_token)
    email = payload.get("sub")
    if not email:
        raise InvalidTokenError("Refresh token is missing the 'sub' claim.")
    user = (
        await db.execute(select(User).where(User.id == token_user_id(payload)))
    ).scalar_one_or_none()
    if user is None or not user.is_active:
        raise AuthenticationError("Account not found or deactivated.")
    if payload.get("ver", 0) != (user.token_version or 0):
        raise InvalidTokenError("Session was revoked by a password reset. Please sign in again.")

    # Rotation: a refresh token is exchanged exactly once. Spending it records
    # its id; presenting it again — from this device or a thief's — is refused.
    jti = payload.get("jti")
    if not jti:
        raise InvalidTokenError("Refresh token predates token rotation. Please sign in again.")
    await _spend_refresh_token(db, jti, user, payload.get("exp"), reason="rotated")

    logger.info("User id=%d refreshed their session.", user.id)
    return issue_tokens(user)


async def _spend_refresh_token(
    db: AsyncSession, jti: str, user: User, exp: int | float | None, *, reason: str
) -> None:
    """Marks a refresh token as used. Refuses one that already was.

    The ``jti`` is the primary key, so two concurrent exchanges of the same
    token race at the database and exactly one wins; the loser sees the
    integrity error and is told the token is spent. A savepoint keeps the
    failed insert from poisoning the caller's transaction.

    A token presented a second time after being *rotated* is the classic signal
    that a copy was taken: the thief and the legitimate device now both hold a
    descendant of the same token, and refusing only this one exchange leaves the
    other chain working for the rest of the week. So it is treated as a
    compromise — every session for the account ends, and the event is recorded.

    Raises:
        InvalidTokenError: The token was already spent or revoked.
    """
    expires_at = datetime.fromtimestamp(float(exp), tz=UTC) if exp else datetime.now(UTC)
    try:
        async with db.begin_nested():
            db.add(RevokedRefreshToken(jti=jti, user_id=user.id, expires_at=expires_at, reason=reason))
            await db.flush()
    except IntegrityError:
        logger.warning("Refresh token %s presented again after being %s (user id=%d).", jti[:8], reason, user.id)
        if reason == "rotated":
            await _revoke_every_session(user.id, user.email)
        raise InvalidTokenError(
            "This refresh token has already been used or was revoked. Please sign in again."
        )


async def _revoke_every_session(user_id: int, email: str) -> None:
    """Bumps ``token_version`` in its own session, and records why.

    The request that discovered the reuse is about to fail with a 401, taking
    its transaction with it — which is exactly where the revocation would be
    lost. Writing it separately is the same reasoning as
    :func:`audit_service.record_detached`, and it never raises: a trail that
    cannot be written must not turn a 401 into a 500.
    """
    from app.services import audit_service

    try:
        async with audit_service.session_factory() as session:
            await session.execute(
                update(User)
                .where(User.id == user_id)
                .values(token_version=func.coalesce(User.token_version, 0) + 1)
            )
            await session.commit()
    except Exception:  # pragma: no cover - defensive; the 401 still stands
        logger.exception("Could not revoke sessions for user id=%d after refresh-token reuse.", user_id)
    await audit_service.record_detached(
        action=AuditAction.REFRESH_TOKEN_REUSED,
        entity_type="auth",
        entity_id=user_id,
        summary=(
            "A refresh token was presented again after being rotated; every session for "
            f"'{email}' was ended."
        ),
        actor_email=email,
    )


async def revoke_refresh_token(db: AsyncSession, refresh_token: str) -> User | None:
    """Revokes a presented refresh token on sign-out.

    Lenient on purpose: an expired or malformed token has nothing to revoke,
    and sign-out must never fail. Returns the user for the audit trail, or None.
    """
    try:
        payload = decode_refresh_token(refresh_token)
    except InvalidTokenError:
        return None
    try:
        user_id = token_user_id(payload)
    except InvalidTokenError:
        return None
    user = (await db.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
    jti = payload.get("jti")
    if user is None or not jti:
        return user
    try:
        await _spend_refresh_token(db, jti, user, payload.get("exp"), reason="logout")
    except InvalidTokenError:
        pass  # already spent: nothing more to do
    return user


async def prune_revoked_tokens(db: AsyncSession) -> int:
    """Deletes revocation rows for tokens that have expired on their own.

    Run at startup. An expired token is refused by its ``exp`` claim, so the
    row that names it no longer earns its keep.
    """
    result = await db.execute(
        delete(RevokedRefreshToken).where(RevokedRefreshToken.expires_at < datetime.now(UTC))
    )
    return int(result.rowcount or 0)
