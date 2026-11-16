"""Reusable FastAPI dependency functions.

Import these in endpoint modules via ``Depends()``:

    from app.core.dependencies import get_current_user
"""

from __future__ import annotations

import logging

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import decode_access_token, token_user_id
from app.database import get_db
from app.exceptions import AuthenticationError, InvalidTokenError
from app.models.user import User

logger = logging.getLogger(__name__)

_bearer_scheme = HTTPBearer(auto_error=False)


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    """Resolves the authenticated user from the Bearer token.

    Args:
        credentials: Injected by FastAPI from the ``Authorization`` header.
        db: Async database session injected by FastAPI.

    Returns:
        The active :class:`~app.models.user.User` associated with the token.

    Raises:
        AuthenticationError: When no token is provided, the token is invalid,
            or the referenced user account is inactive.
    """
    if not credentials:
        raise AuthenticationError("Missing authentication token.")

    payload = decode_access_token(credentials.credentials)
    email: str | None = payload.get("sub")
    if not email:
        raise AuthenticationError("Token is missing the 'sub' claim.")

    try:
        result = await db.execute(select(User).where(User.id == token_user_id(payload)))
        user: User | None = result.scalar_one_or_none()
    except Exception:
        logger.exception("Database error while resolving current user.")
        raise

    if user is None:
        logger.warning("Token references unknown email '%s'.", email)
        raise AuthenticationError("User account not found.")

    if not user.is_active:
        raise AuthenticationError("User account has been deactivated.")

    if payload.get("ver", 0) != (user.token_version or 0):
        raise InvalidTokenError("Session was revoked by a password reset. Please sign in again.")

    return user

