"""Reusable FastAPI dependency functions.

Import these in endpoint modules via ``Depends()``:

    from app.core.dependencies import get_current_user, require_admin
"""

from __future__ import annotations

import logging

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import decode_access_token
from app.database import get_db
from app.exceptions import AuthenticationError, PermissionDeniedError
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
        result = await db.execute(select(User).where(User.email == email))
        user: User | None = result.scalar_one_or_none()
    except Exception:
        logger.exception("Database error while resolving current user.")
        raise

    if user is None:
        logger.warning("Token references unknown email '%s'.", email)
        raise AuthenticationError("User account not found.")

    if not user.is_active:
        raise AuthenticationError("User account has been deactivated.")

    return user


async def require_admin(current_user: User = Depends(get_current_user)) -> User:
    """Extends :func:`get_current_user` with an admin-only guard.

    Args:
        current_user: The authenticated user resolved by ``get_current_user``.

    Returns:
        The same user if they have admin privileges.

    Raises:
        PermissionDeniedError: When the user is not an admin.
    """
    if not current_user.is_admin:
        raise PermissionDeniedError("Admin privileges required.")
    return current_user
