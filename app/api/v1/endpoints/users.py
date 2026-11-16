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

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import auth_cookies
from app.core.dependencies import get_current_user
from app.core.permissions import ROLE_PERMISSIONS, Permission, require, workspace_id
from app.database import get_db
from app.models.audit import AuditAction
from app.models.user import User
from app.schemas.user import (
    PasswordChangeRequest,
    TokenResponse,
    UserAdminUpdateRequest,
    UserCreateRequest,
    UserResponse,
    UserUpdateRequest,
)
from app.services import audit_service, user_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/users", tags=["Users"])

# The GST seller block on a workspace owner. Changing any of these changes what
# every future e-invoice claims about the supplier, so it is audited under its
# own action rather than as a plain profile edit.
SELLER_FIELDS = frozenset(
    {"legal_name", "trade_name", "gstin", "address1", "address2", "location", "pincode", "state_code", "phone"}
)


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
    before = UserResponse.model_validate(current_user)
    after = await user_service.update_profile(db, current_user, payload)
    changes = audit_service.diff(before, after)
    if changes:
        seller_changed = SELLER_FIELDS & set(changes)
        await audit_service.record(
            db,
            action=AuditAction.SELLER_PROFILE_UPDATED if seller_changed else AuditAction.PROFILE_UPDATED,
            entity_type="user",
            entity_id=current_user.id,
            summary=(
                f"Updated the seller profile ({', '.join(sorted(seller_changed))})."
                if seller_changed
                else f"Updated own profile ({', '.join(sorted(changes))})."
            ),
            actor=current_user,
            workspace_id=workspace_id(current_user),
            changes=changes,
        )
    return after


@router.post("/me/password", response_model=TokenResponse, summary="Change own password")
async def change_password(
    payload: PasswordChangeRequest,
    response: Response,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """Change the caller's password after re-verifying the current one.

    Every session that existed before the change is signed out.  The returned
    token pair replaces the caller's own tokens, so the device making the
    change stays signed in.

    Raises:
        401 Unauthorized: Current password is wrong.
        422 Unprocessable Entity: New password too short or same as the old one.
    """
    tokens = await user_service.change_password(
        db, current_user, payload.current_password, payload.new_password
    )
    await audit_service.record(
        db,
        action=AuditAction.PASSWORD_CHANGED,
        entity_type="user",
        entity_id=current_user.id,
        summary="Changed own password; all other sessions were signed out.",
        actor=current_user,
        workspace_id=workspace_id(current_user),
    )
    # The bumped token_version invalidated the cookie this browser is holding;
    # replace it with the new pair so the device that made the change stays
    # signed in, exactly as the body's access token does.
    return auth_cookies.attach(response, tokens)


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
    member = await user_service.create_member(db, current_user, payload)
    await audit_service.record(
        db,
        action=AuditAction.USER_CREATED,
        entity_type="user",
        entity_id=member.id,
        summary=f"Created {member.role.value} account '{member.email}'.",
        actor=current_user,
        workspace_id=member.organization_id or member.id,
        changes=audit_service.context(
            email=member.email,
            full_name=member.full_name,
            role=member.role.value,
            client_id=member.client_id,
        ),
    )
    return member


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
        403 Forbidden: Role not assignable, changing your own role / deactivating yourself,
            or changing your own password without the password-change endpoint.
        422 Unprocessable Entity: ``client`` role without a client record.
    """
    before = await user_service.get_member(db, current_user, user_id)
    after = await user_service.update_member(db, current_user, user_id, payload)
    changes = audit_service.diff(before, after)
    if payload.password:
        # The hash never reaches UserResponse, so a manager resetting a
        # member's password would otherwise leave no trace at all.
        changes["password_reset"] = {"from": None, "to": True}
    if changes:
        await audit_service.record(
            db,
            action=AuditAction.USER_UPDATED,
            entity_type="user",
            entity_id=user_id,
            summary=f"Updated account '{after.email}' ({', '.join(sorted(changes))}).",
            actor=current_user,
            workspace_id=after.organization_id or after.id,
            changes=changes,
        )
    return after
