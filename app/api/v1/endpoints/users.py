"""User profile and workspace-member management endpoints.

Routes
------
PATCH /api/v1/users/me         Update own profile (seller fields need manager/admin).
GET   /api/v1/users/roles      Role → permission matrix (for UIs).
GET   /api/v1/users/           List manageable users (admin: all; manager: workspace).
POST  /api/v1/users/           Create a member (manager / engineer / client; admin by admins).
PATCH /api/v1/users/{id}       Change a member's role, client binding, name or active flag.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, status
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_user
from app.core.permissions import ROLE_PERMISSIONS, Permission, require
from app.database import get_db
from app.models.user import User
from app.schemas.user import (
    PasswordChangeRequest,
    UserAdminUpdateRequest,
    UserCreateRequest,
    UserResponse,
    UserUpdateRequest,
)
from app.services import user_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/users", tags=["Users"])


@router.patch("/me", response_model=UserResponse, summary="Update current user profile")
async def update_me(
    payload: UserUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> UserResponse:
    """Partially update the authenticated user's profile.

    Name and email are open to every role; the GST seller fields require the
    ``seller_profile:write`` permission (manager / admin) and are only stored
    on workspace owners.

    Raises:
        403 Forbidden: Seller fields sent by an engineer or client user.
        409 Conflict: When the new email is already taken.
        422 Unprocessable Entity: Seller fields sent by a workspace member.
    """
    return await user_service.update_profile(db, current_user, payload)


@router.post("/me/password", status_code=status.HTTP_204_NO_CONTENT, response_model=None, response_class=Response, summary="Change own password")
async def change_password(
    payload: PasswordChangeRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    """Change the caller's password after re-verifying the current one.

    Raises:
        401 Unauthorized: Current password is wrong.
        422 Unprocessable Entity: New password too short or same as the old one.
    """
    await user_service.change_password(db, current_user, payload.current_password, payload.new_password)


@router.get("/workspace", response_model=UserResponse, summary="Workspace owner profile")
async def workspace(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> UserResponse:
    """Return the profile (incl. GST seller details) of the workspace the caller works in.

    Owners get their own record; engineers and client users get their manager's,
    so the UI can show the correct seller state for tax previews.
    """
    return await user_service.get_workspace_owner(db, current_user)


@router.get("/roles", summary="Role → permission matrix")
async def roles(_: User = Depends(get_current_user)) -> dict[str, list[str]]:
    """Return which permissions each role holds (mirrors the backend matrix)."""
    return {role.value: sorted(p.value for p in perms) for role, perms in ROLE_PERMISSIONS.items()}


@router.get("/", response_model=list[UserResponse], summary="List manageable users")
async def list_users(
    current_user: User = Depends(require(Permission.USERS_MANAGE)),
    db: AsyncSession = Depends(get_db),
) -> list[UserResponse]:
    """Admins see every account; managers see their workspace (themselves + members)."""
    return await user_service.list_members(db, current_user)


@router.post("/", response_model=UserResponse, status_code=status.HTTP_201_CREATED, summary="Create a workspace member")
async def create_user(
    payload: UserCreateRequest,
    current_user: User = Depends(require(Permission.USERS_MANAGE)),
    db: AsyncSession = Depends(get_db),
) -> UserResponse:
    """Create an engineer, client user or manager in the caller's workspace.

    Raises:
        403 Forbidden: Role not assignable by the caller (e.g. manager → admin).
        404 / 403: ``client_id`` unknown or outside the workspace.
        409 Conflict: Email already registered.
    """
    return await user_service.create_member(db, current_user, payload)


@router.patch("/{user_id}", response_model=UserResponse, summary="Update a workspace member")
async def update_user(
    user_id: int,
    payload: UserAdminUpdateRequest,
    current_user: User = Depends(require(Permission.USERS_MANAGE)),
    db: AsyncSession = Depends(get_db),
) -> UserResponse:
    """Change a member's role, linked client, display name or active flag.

    Raises:
        404 Not Found: Unknown user or a user in another manager's workspace.
        403 Forbidden: Role not assignable, or changing your own role / deactivating yourself.
        422 Unprocessable Entity: ``client`` role without a client record.
    """
    return await user_service.update_member(db, current_user, user_id, payload)
