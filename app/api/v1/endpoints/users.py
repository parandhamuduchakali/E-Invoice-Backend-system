"""User profile management endpoints.

Routes
------
GET   /api/v1/users/me   Return current user profile.
PATCH /api/v1/users/me   Update current user profile.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_user
from app.database import get_db
from app.exceptions import ConflictError
from app.models.user import User
from app.schemas.user import UserResponse, UserUpdateRequest

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/users", tags=["Users"])


@router.get("/me", response_model=UserResponse, summary="Get current user profile")
async def get_me(current_user: User = Depends(get_current_user)) -> UserResponse:
    """Return the profile of the authenticated user.

    Args:
        current_user: Resolved from Bearer token.

    Returns:
        The authenticated user's profile.
    """
    return UserResponse.model_validate(current_user)


@router.patch("/me", response_model=UserResponse, summary="Update current user profile")
async def update_me(
    payload: UserUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> UserResponse:
    """Partially update the authenticated user's profile.

    Args:
        payload: Fields to update (all optional).
        current_user: The authenticated user.
        db: Injected database session.

    Returns:
        The updated user profile.

    Raises:
        409 Conflict: When the new email is already taken.
    """
    from sqlalchemy import select
    from sqlalchemy.exc import IntegrityError

    updates = payload.model_dump(exclude_unset=True)
    if not updates:
        return UserResponse.model_validate(current_user)

    for field, value in updates.items():
        setattr(current_user, field, value)

    try:
        await db.flush()
    except IntegrityError:
        await db.rollback()
        raise ConflictError(f"Email '{payload.email}' is already in use.")

    logger.info("User id=%d profile updated.", current_user.id)
    return UserResponse.model_validate(current_user)
