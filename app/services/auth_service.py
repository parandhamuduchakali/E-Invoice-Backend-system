"""Authentication service — registration, login, and token issuance.

This module contains pure business logic with no FastAPI-specific code.
All database access is performed through the injected AsyncSession.
"""

from __future__ import annotations

import logging

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import create_access_token, hash_password, verify_password
from app.exceptions import AuthenticationError, ConflictError
from app.models.user import User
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

    user = User(
        email=payload.email,
        full_name=payload.full_name,
        hashed_password=hash_password(payload.password),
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

    token, expires_in = create_access_token(subject=user.email)
    logger.info("User id=%d logged in successfully.", user.id)
    return TokenResponse(access_token=token, expires_in=expires_in)
