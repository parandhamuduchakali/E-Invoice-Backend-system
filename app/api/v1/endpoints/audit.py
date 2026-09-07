"""Audit trail endpoints — read and export the append-only business event log.

Routes
------
GET /api/v1/audit/            Paginated event list      (audit:read)
GET /api/v1/audit/actions     Known action values       (audit:read)
GET /api/v1/audit/export.csv  CSV export of the filter  (audit:read)
GET /api/v1/audit/integrity   Verify the hash chain     (audit:read, admin)

Scope
-----
Every route is workspace-scoped through :func:`resolve_workspace_id`, so a
manager reads their own workspace and an admin may inspect another one with
``X-Workspace-Id``.  Admins alone may pass ``scope=all`` to read across every
workspace, which is also the only way to see events with no workspace (failed
logins against addresses that are not registered).

There is deliberately no write, update or delete route: the trail is append-only
(see :mod:`app.models.audit`).
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.permissions import Permission, require, resolve_workspace_id
from app.database import get_db
from app.exceptions import PermissionDeniedError
from app.models.audit import AuditAction
from app.models.user import User, UserRole
from app.schemas.audit import AuditIntegrityResponse, PaginatedAuditEvents
from app.services import audit_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/audit", tags=["Audit"])


def _scoped_workspace(current_user: User, ws: int, scope: str) -> int | None:
    """The workspace filter to apply, or None for a platform-wide read.

    Raises:
        PermissionDeniedError: When a non-admin asks for ``scope=all``.
    """
    if scope != "all":
        return ws
    if current_user.role != UserRole.ADMIN:
        raise PermissionDeniedError("Only admins can read the audit trail across workspaces.")
    return None


@router.get("/actions", summary="Known audit action values")
async def actions(_: User = Depends(require(Permission.AUDIT_READ))) -> list[str]:
    """Return every action the application records, for populating a filter menu.

    Static catalogue rather than a ``SELECT DISTINCT``: an action that has not
    happened yet should still be offered as a filter, and this costs no query.
    """
    return AuditAction.all()


@router.get("/integrity", response_model=AuditIntegrityResponse, summary="Verify the audit trail's hash chain")
async def integrity(
    current_user: User = Depends(require(Permission.AUDIT_READ)),
    db: AsyncSession = Depends(get_db),
) -> AuditIntegrityResponse:
    """Recompute every row's hash and check each links to the one before.

    Admin only: the chain spans every workspace, so the answer does too. The
    same check runs from the command line as ``python -m app.audit_verify``.

    Raises:
        403 Forbidden: Not an admin.
    """
    if current_user.role != UserRole.ADMIN:
        raise PermissionDeniedError("Only admins can verify the audit trail.")
    report = await audit_service.verify_chain(db)
    return AuditIntegrityResponse(
        checked=report.checked, hashed=report.hashed, intact=report.intact,
        broken_at=report.broken_at, reason=report.reason,
    )


@router.get("/", response_model=PaginatedAuditEvents, summary="List audit events (paginated)")
async def list_events(
    page: int = Query(default=1, ge=1, description="1-based page number"),
    size: int = Query(default=25, ge=1, le=200, description="Results per page"),
    action: str | None = Query(default=None, max_length=64, description="Exact action match"),
    entity_type: str | None = Query(default=None, max_length=32, description="invoice / client / user / document / auth"),
    entity_id: str | None = Query(default=None, max_length=64, description="Identifier of one record"),
    actor_id: int | None = Query(default=None, ge=1, description="Only events by this user"),
    date_from: datetime | None = Query(default=None, description="Inclusive lower bound on occurred_at"),
    date_to: datetime | None = Query(default=None, description="Inclusive upper bound on occurred_at"),
    scope: Literal["workspace", "all"] = Query(default="workspace", description="Admins only: 'all' reads every workspace"),
    current_user: User = Depends(require(Permission.AUDIT_READ)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> PaginatedAuditEvents:
    """Return a page of audit events, newest first.

    Raises:
        403 Forbidden: Role without ``audit:read``, or ``scope=all`` from a
            non-admin.
    """
    return await audit_service.list_events(
        db,
        workspace_id=_scoped_workspace(current_user, ws, scope),
        page=page,
        size=size,
        action=action,
        entity_type=entity_type,
        entity_id=entity_id,
        actor_id=actor_id,
        date_from=date_from,
        date_to=date_to,
    )


@router.get(
    "/export.csv",
    response_class=Response,
    response_model=None,
    summary="Export the filtered audit trail as CSV",
)
async def export(
    action: str | None = Query(default=None, max_length=64),
    entity_type: str | None = Query(default=None, max_length=32),
    entity_id: str | None = Query(default=None, max_length=64),
    actor_id: int | None = Query(default=None, ge=1),
    date_from: datetime | None = Query(default=None),
    date_to: datetime | None = Query(default=None),
    scope: Literal["workspace", "all"] = Query(default="workspace"),
    current_user: User = Depends(require(Permission.AUDIT_READ)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Download matching events as CSV, oldest first.

    Capped at :data:`app.services.audit_service.EXPORT_MAX_ROWS` rows; narrow
    the date range to export a longer history in parts.

    Raises:
        403 Forbidden: Role without ``audit:read``, or ``scope=all`` from a
            non-admin.
    """
    body = await audit_service.export_csv(
        db,
        workspace_id=_scoped_workspace(current_user, ws, scope),
        action=action,
        entity_type=entity_type,
        entity_id=entity_id,
        actor_id=actor_id,
        date_from=date_from,
        date_to=date_to,
    )
    filename = f"audit-{datetime.now().date().isoformat()}.csv"
    return Response(
        content=body,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
