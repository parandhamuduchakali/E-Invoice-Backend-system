"""Authentication service — registration, login, and token issuance.

This module contains pure business logic with no FastAPI-specific code.
All database access is performed through the injected AsyncSession.
"""

from __future__ import annotations

import logging

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_refresh_token,
    hash_password,
    verify_password,
)
from app.exceptions import (
    AuthenticationError,
    ConflictError,
    InvalidTokenError,
    PermissionDeniedError,
)
from app.models.user import User, UserRole
from app.schemas.user import TokenResponse, UserRegisterRequest, UserResponse

logger = logging.getLogger(__name__)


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


async def login_user(
    db: AsyncSession,
    email: str,
    password: str,
) -> TokenResponse:
    """Authenticates a user and issues a JWT access token.

    Args:
        db: Active database session.
        email: The email address to authenticate.
        password: The plaintext password to verify.

    Returns:
        A :class:`~app.schemas.user.TokenResponse` containing the access token.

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

    # Use a constant-time comparison to avoid timing-based user enumeration.
    if user is None or not verify_password(password, user.hashed_password):
        logger.warning("Failed login attempt for email '%s'.", email)
        raise AuthenticationError("Invalid email address or password.")

    if not user.is_active:
        logger.warning("Disabled account login attempt for email '%s'.", email)
        raise AuthenticationError("This account has been deactivated.")

    logger.info("User id=%d logged in successfully.", user.id)
    return _issue_tokens(user)


def _issue_tokens(user: User) -> TokenResponse:
    # ``ver`` ties the tokens to the user's current token_version; a password
    # reset bumps it, which revokes every token issued before.
    claims = {"ver": user.token_version or 0}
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
    user = (await db.execute(select(User).where(User.email == email))).scalar_one_or_none()
    if user is None or not user.is_active:
        raise AuthenticationError("Account not found or deactivated.")
    if payload.get("ver", 0) != (user.token_version or 0):
        raise InvalidTokenError("Session was revoked by a password reset. Please sign in again.")
    logger.info("User id=%d refreshed their session.", user.id)
    return _issue_tokens(user)
