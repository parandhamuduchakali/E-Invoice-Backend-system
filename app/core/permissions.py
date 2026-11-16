"""Role-based access control: roles, permissions and the matrix between them.

Model
-----
* A **workspace** is the account of a ``manager`` or ``admin``. Clients and
  invoices are stored against the workspace owner's user id (``owner_id``).
* **Members** (``engineer``, ``client``) belong to a workspace through
  ``User.organization_id`` and operate on that workspace's data.
* A ``client`` member is additionally pinned to one :class:`Client` record via
  ``User.client_id`` and may only see invoices addressed to that client.

Use :func:`has_permission` in services and :func:`require` as a FastAPI
dependency.  The matrix below is the single source of truth; the frontend
mirrors it in ``src/lib/permissions.ts`` for showing/hiding controls, but the
backend always enforces it.
"""

from __future__ import annotations

import enum
from collections.abc import Callable

from fastapi import Depends, Header
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_user
from app.database import get_db
from app.exceptions import NotFoundError, PermissionDeniedError
from app.models.user import User, UserRole


class Permission(str, enum.Enum):
    """Granular actions a role may perform."""

    CLIENTS_READ = "clients:read"
    CLIENTS_WRITE = "clients:write"
    CLIENTS_DELETE = "clients:delete"
    INVOICES_READ = "invoices:read"
    INVOICES_WRITE = "invoices:write"
    INVOICES_DELETE = "invoices:delete"
    EINVOICE_GENERATE = "einvoice:generate"
    IRN_RECORD = "irn:record"
    SELLER_PROFILE_WRITE = "seller_profile:write"
    OCR_RUN = "ocr:run"
    USERS_MANAGE = "users:manage"
    AUDIT_READ = "audit:read"
    DASHBOARD_VIEW = "dashboard:view"


_ALL = frozenset(Permission)

ROLE_PERMISSIONS: dict[UserRole, frozenset[Permission]] = {
    UserRole.ADMIN: _ALL,
    UserRole.MANAGER: _ALL,
    UserRole.ENGINEER: frozenset({
        Permission.CLIENTS_READ,
        Permission.CLIENTS_WRITE,
        Permission.INVOICES_READ,
        Permission.INVOICES_WRITE,
        Permission.EINVOICE_GENERATE,
        Permission.OCR_RUN,
        Permission.DASHBOARD_VIEW,
    }),
    UserRole.CLIENT: frozenset({
        Permission.CLIENTS_READ,
        Permission.INVOICES_READ,
        Permission.DASHBOARD_VIEW,
    }),
}

# Which roles a given role may assign when creating or updating members.
ASSIGNABLE_ROLES: dict[UserRole, frozenset[UserRole]] = {
    UserRole.ADMIN: frozenset(UserRole),
    UserRole.MANAGER: frozenset({UserRole.MANAGER, UserRole.ENGINEER, UserRole.CLIENT}),
    UserRole.ENGINEER: frozenset(),
    UserRole.CLIENT: frozenset(),
}


def has_permission(user: User, permission: Permission) -> bool:
    """True when ``user``'s role grants ``permission``."""
    return permission in ROLE_PERMISSIONS.get(user.role, frozenset())


def workspace_id(user: User) -> int:
    """The owner id whose clients/invoices this user works on."""
    return user.organization_id or user.id


def is_workspace_owner(user: User) -> bool:
    """True for admins/managers acting on their own account."""
    return user.organization_id is None


def scoped_client_id(user: User) -> int | None:
    """For ``client`` users: the only client id they may see; None otherwise."""
    if user.role == UserRole.CLIENT:
        if user.client_id is None:
            raise PermissionDeniedError("This client account is not linked to a client record.")
        return user.client_id
    return None


WORKSPACE_HEADER = "X-Workspace-Id"


async def resolve_workspace_id(
    current_user: User = Depends(get_current_user),
    x_workspace_id: int | None = Header(default=None, alias=WORKSPACE_HEADER, ge=1),
    db: AsyncSession = Depends(get_db),
) -> int:
    """The workspace a request operates on.

    Everyone works in their own workspace. **Admins** may additionally pass
    ``X-Workspace-Id: <owner id>`` to read or manage another workspace; the id
    must belong to a workspace owner (a manager/admin with no
    ``organization_id``).

    Raises:
        PermissionDeniedError: Non-admin sent the header.
        NotFoundError: Header does not name an existing workspace owner.
    """
    if x_workspace_id is None or x_workspace_id == workspace_id(current_user):
        return workspace_id(current_user)
    if current_user.role != UserRole.ADMIN:
        raise PermissionDeniedError("Only admins can act on another workspace.")
    owner = (
        await db.execute(select(User).where(User.id == x_workspace_id, User.organization_id.is_(None)))
    ).scalar_one_or_none()
    if owner is None:
        raise NotFoundError("Workspace", x_workspace_id)
    return owner.id


def require(*permissions: Permission) -> Callable[..., User]:
    """FastAPI dependency: the current user must hold every listed permission.

    Example::

        @router.delete("/{id}")
        async def delete(..., user: User = Depends(require(Permission.INVOICES_DELETE))):
    """

    async def dependency(current_user: User = Depends(get_current_user)) -> User:
        missing = [p for p in permissions if not has_permission(current_user, p)]
        if missing:
            raise PermissionDeniedError(
                f"Role '{current_user.role.value}' cannot perform "
                f"{', '.join(p.value for p in missing)}."
            )
        return current_user

    return dependency
