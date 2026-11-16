"""User and workspace-member management (roles, client portal users, profiles)."""

from __future__ import annotations

import logging

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm.attributes import set_committed_value

from app.core.permissions import (
    ASSIGNABLE_ROLES,
    Permission,
    has_permission,
    workspace_id,
)
from app.core.security import hash_password, verify_password
from app.exceptions import (
    AuthenticationError,
    BusinessRuleError,
    ConflictError,
    NotFoundError,
    PermissionDeniedError,
)
from app.models.client import Client
from app.models.user import User, UserRole
from app.schemas.user import (
    SELLER_PROFILE_FIELDS,
    TokenResponse,
    UserAdminUpdateRequest,
    UserCreateRequest,
    UserResponse,
    UserUpdateRequest,
    normalise_email,
)
from app.services.auth_service import issue_tokens
from app.services.password_reset_service import invalidate_pending_resets

logger = logging.getLogger(__name__)


def _sync_admin_flag(user: User) -> None:
    user.is_admin = user.role == UserRole.ADMIN


async def _bump_token_version(db: AsyncSession, user: User) -> None:
    """Increment at the database so concurrent changes cannot share a version."""
    version = (
        await db.execute(
            update(User).where(User.id == user.id)
            .values(token_version=func.coalesce(User.token_version, 0) + 1)
            .returning(User.token_version)
            .execution_options(autoflush=False, synchronize_session=False)
        )
    ).scalar_one()
    # SQL already persisted it. Marking this committed prevents a stale ORM
    # flush from writing an earlier version over another transaction's value.
    set_committed_value(user, "token_version", version)


async def ensure_admin_exists(db: AsyncSession) -> bool:
    """Promotes the oldest account to ``admin`` when no admin exists.

    Runs at startup so a database created before roles were introduced (or one
    whose only admin was demoted) always has someone who can manage users.

    Returns:
        True when a user was promoted.
    """
    admins = (await db.execute(select(func.count(User.id)).where(User.role == UserRole.ADMIN))).scalar_one()
    if admins:
        return False
    oldest = (await db.execute(select(User).order_by(User.id).limit(1))).scalar_one_or_none()
    if oldest is None:
        return False
    oldest.role = UserRole.ADMIN
    oldest.organization_id = None
    _sync_admin_flag(oldest)
    await db.flush()
    logger.warning("No admin present — promoted user id=%d (%s) to admin.", oldest.id, oldest.email)
    return True


async def normalise_user_emails(db: AsyncSession) -> int:
    """Lower-cases any stored address that predates email normalisation.

    New accounts are normalised by the request schemas, but rows created
    before that still carry the casing the user typed, which breaks the
    forgot-password lookup.  Runs at startup next to :func:`ensure_admin_exists`.

    A row whose lower-cased address would collide with another account is left
    untouched and logged: merging two real accounts is an operator decision,
    not something startup should silently do.

    Returns:
        The number of addresses rewritten.
    """
    users = (await db.execute(select(User))).scalars().all()
    taken = {u.email for u in users}
    changed = 0
    for user in users:
        wanted = normalise_email(user.email)
        if wanted == user.email:
            continue
        if wanted in taken:
            logger.warning(
                "User id=%d email '%s' cannot be normalised: '%s' already exists. "
                "Resolve the duplicate manually.",
                user.id, user.email, wanted,
            )
            continue
        taken.discard(user.email)
        taken.add(wanted)
        user.email = wanted
        changed += 1
    if changed:
        await db.flush()
        logger.warning("Normalised %d user email address(es) to lower case.", changed)
    return changed


async def _validate_client_in_workspace(db: AsyncSession, client_id: int, owner_id: int) -> None:
    result = await db.execute(select(Client.owner_id).where(Client.id == client_id))
    client_owner = result.scalar_one_or_none()
    if client_owner is None:
        raise NotFoundError("Client", client_id)
    if client_owner != owner_id:
        raise PermissionDeniedError("That client does not belong to this workspace.")


def _check_role_assignable(actor: User, role: UserRole) -> None:
    if role not in ASSIGNABLE_ROLES.get(actor.role, frozenset()):
        raise PermissionDeniedError(f"Role '{actor.role.value}' cannot assign the '{role.value}' role.")


async def list_members(db: AsyncSession, actor: User) -> list[UserResponse]:
    """Lists the users the actor may manage.

    Admins see everyone; managers see themselves plus their workspace members.
    """
    if not has_permission(actor, Permission.USERS_MANAGE):
        raise PermissionDeniedError("You cannot manage users.")
    query = select(User).order_by(User.id)
    if actor.role != UserRole.ADMIN:
        ws = workspace_id(actor)
        query = query.where((User.id == ws) | (User.organization_id == ws))
    users = (await db.execute(query)).scalars().all()
    return [UserResponse.model_validate(u) for u in users]


async def get_member(db: AsyncSession, actor: User, user_id: int) -> UserResponse | None:
    """The member as the actor may see them, or None when out of reach.

    Same visibility rule as :func:`update_member` — admins see everyone,
    managers only their own workspace — but returns None instead of raising:
    the only caller is the audit trail capturing a "before" snapshot, and a
    failed lookup there must not change the status code of the real request.
    """
    if not has_permission(actor, Permission.USERS_MANAGE):
        return None
    target = (await db.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
    if target is None:
        return None
    if actor.role != UserRole.ADMIN and workspace_id(target) != workspace_id(actor):
        return None
    return UserResponse.model_validate(target)


async def create_member(db: AsyncSession, actor: User, payload: UserCreateRequest) -> UserResponse:
    """Creates a member in the actor's workspace.

    Managers may create managers (as members of their workspace), engineers and
    client users; only admins may create admins.  ``client`` users must point
    at a client record inside the workspace.

    Raises:
        PermissionDeniedError: Caller lacks the permission or the role is not assignable.
        NotFoundError / PermissionDeniedError: ``client_id`` missing or foreign.
        ConflictError: Email already registered.
    """
    if not has_permission(actor, Permission.USERS_MANAGE):
        raise PermissionDeniedError("You cannot manage users.")
    _check_role_assignable(actor, payload.role)

    ws = workspace_id(actor)
    if payload.client_id is not None:
        await _validate_client_in_workspace(db, payload.client_id, ws)

    user = User(
        email=payload.email,
        full_name=payload.full_name,
        hashed_password=hash_password(payload.password),
        role=payload.role,
        # Admins created by an admin own their own workspace; everyone else joins the actor's.
        organization_id=None if payload.role == UserRole.ADMIN else ws,
        client_id=payload.client_id,
    )
    _sync_admin_flag(user)
    db.add(user)
    try:
        await db.flush()
    except IntegrityError:
        await db.rollback()
        raise ConflictError(f"The email address '{payload.email}' is already registered.")

    logger.info("User id=%d created member id=%d role=%s.", actor.id, user.id, user.role.value)
    return UserResponse.model_validate(user)


async def update_member(
    db: AsyncSession, actor: User, user_id: int, payload: UserAdminUpdateRequest
) -> UserResponse:
    """Changes a member's role, client binding, name or active flag.

    Raises:
        NotFoundError: Unknown user, or a user outside the manager's workspace.
        PermissionDeniedError: Role not assignable, or attempting to demote /
            deactivate yourself.
        BusinessRuleError: ``client`` role without a client id.
    """
    if not has_permission(actor, Permission.USERS_MANAGE):
        raise PermissionDeniedError("You cannot manage users.")

    target = (await db.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
    if target is None:
        raise NotFoundError("User", user_id)
    ws = workspace_id(actor)
    if actor.role != UserRole.ADMIN and workspace_id(target) != ws:
        raise NotFoundError("User", user_id)  # do not reveal users of other workspaces

    updates = payload.model_dump(exclude_unset=True)

    if target.id == actor.id and ("role" in updates or updates.get("is_active") is False):
        raise PermissionDeniedError("You cannot change your own role or deactivate yourself.")
    if target.id == actor.id and updates.get("password"):
        raise PermissionDeniedError("Use the password-change endpoint and verify your current password.")

    # A workspace owner has no organization_id — they *are* the workspace. Every
    # member of it passes the visibility check above, so without this a second
    # manager could deactivate or demote the owner and lock the workspace out of
    # its own seller profile and IRP credentials, with nobody left to undo it.
    if target.organization_id is None and target.id != actor.id and actor.role != UserRole.ADMIN:
        raise PermissionDeniedError(
            "Only an administrator can change the workspace owner's account."
        )

    new_role = updates.get("role") or target.role
    if "role" in updates and updates["role"] is not None:
        _check_role_assignable(actor, updates["role"])
        if actor.role != UserRole.ADMIN and target.role == UserRole.ADMIN:
            raise PermissionDeniedError("Only an admin can change another admin's role.")
        target.role = updates["role"]
        if target.role == UserRole.ADMIN:
            target.organization_id = None
        elif target.organization_id is None and target.id != ws:
            target.organization_id = ws
        _sync_admin_flag(target)

    if "client_id" in updates:
        if updates["client_id"] is not None:
            await _validate_client_in_workspace(db, updates["client_id"], workspace_id(target))
        target.client_id = updates["client_id"]

    if new_role == UserRole.CLIENT and target.client_id is None:
        raise BusinessRuleError("A 'client' user must be linked to a client record (client_id).")
    if new_role != UserRole.CLIENT:
        target.client_id = None

    if "is_active" in updates and updates["is_active"] is not None:
        if target.is_active != updates["is_active"]:
            # Reactivating an account must never restore pre-deactivation
            # access/refresh tokens or password-reset links.
            await invalidate_pending_resets(db, target.id)
            await _bump_token_version(db, target)
        target.is_active = updates["is_active"]
    if updates.get("full_name"):
        target.full_name = updates["full_name"]
    if updates.get("password"):
        target.hashed_password = hash_password(updates["password"])
        await invalidate_pending_resets(db, target.id)
        await _bump_token_version(db, target)

    await db.flush()
    logger.info(
        "User id=%d updated member id=%d (%s).",
        actor.id, target.id, sorted(k for k in updates if k != "password"),
    )
    return UserResponse.model_validate(target)


async def change_password(
    db: AsyncSession, user: User, current_password: str, new_password: str
) -> TokenResponse:
    """Changes the caller's own password after re-verifying the current one.

    Bumps ``token_version``, which revokes every access and refresh token
    issued before this call — the same thing the emailed reset and a
    manager-driven reset already do.  Changing your own password is the flow
    someone reaches for after a suspected compromise, so it must not be the
    one that leaves the attacker's sessions alive.

    Returns:
        A freshly issued token pair, so the device that made the change stays
        signed in while every other session is cut.

    Raises:
        AuthenticationError: When ``current_password`` is wrong.
    """
    if not verify_password(current_password, user.hashed_password):
        raise AuthenticationError("Current password is incorrect.")
    user.hashed_password = hash_password(new_password)
    await invalidate_pending_resets(db, user.id)
    await _bump_token_version(db, user)
    await db.flush()
    logger.info("User id=%d changed their password; earlier sessions revoked.", user.id)
    return issue_tokens(user)


async def get_workspace_owner(db: AsyncSession, user: User) -> UserResponse:
    """Returns the profile of the workspace this user works in.

    For owners that is themselves; for members it is the manager/admin whose
    GST seller profile is used on every invoice they touch.
    """
    owner_id = workspace_id(user)
    if owner_id == user.id:
        return UserResponse.model_validate(user)
    owner = (await db.execute(select(User).where(User.id == owner_id))).scalar_one_or_none()
    if owner is None:
        raise NotFoundError("User", owner_id)
    return UserResponse.model_validate(owner)


async def update_profile(db: AsyncSession, user: User, payload: UserUpdateRequest) -> UserResponse:
    """Updates the caller's own profile.

    Account fields (name, email) are open to everyone; GST seller fields need
    ``SELLER_PROFILE_WRITE`` and only make sense on a workspace owner.

    Raises:
        PermissionDeniedError: Seller fields sent by a role without the permission.
        ConflictError: Email already in use.
    """
    updates = payload.model_dump(exclude_unset=True)
    if not updates:
        return UserResponse.model_validate(user)

    seller_changes = SELLER_PROFILE_FIELDS.intersection(updates)
    if seller_changes and not has_permission(user, Permission.SELLER_PROFILE_WRITE):
        raise PermissionDeniedError(
            f"Role '{user.role.value}' cannot change the seller profile ({', '.join(sorted(seller_changes))})."
        )
    if seller_changes and user.organization_id is not None:
        raise BusinessRuleError(
            "The seller profile lives on the workspace owner's account; ask the workspace manager to update it."
        )

    if updates.get("email") and updates["email"] != user.email:
        await invalidate_pending_resets(db, user.id)
    for field, value in updates.items():
        setattr(user, field, value)

    try:
        await db.flush()
    except IntegrityError:
        await db.rollback()
        raise ConflictError(f"Email '{payload.email}' is already in use.")

    logger.info("User id=%d profile updated.", user.id)
    return UserResponse.model_validate(user)
