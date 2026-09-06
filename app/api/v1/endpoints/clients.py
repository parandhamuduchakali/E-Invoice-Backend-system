"""Client CRUD endpoints (workspace-scoped, role-checked).

Routes
------
GET    /api/v1/clients/          List the workspace's clients (client users: only their own).
POST   /api/v1/clients/          Create a new client            (clients:write).
GET    /api/v1/clients/{id}      Retrieve a single client       (clients:read).
PATCH  /api/v1/clients/{id}      Partially update a client      (clients:write).
DELETE /api/v1/clients/{id}      Delete a client                (clients:delete).
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Query, status
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.permissions import Permission, require, resolve_workspace_id, scoped_client_id
from app.database import get_db
from app.exceptions import PermissionDeniedError
from app.models.audit import AuditAction
from app.models.user import User
from app.schemas.client import ClientCreateRequest, ClientResponse, ClientUpdateRequest
from app.services import audit_service, client_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/clients", tags=["Clients"])


def _assert_client_scope(current_user: User, client_id: int) -> None:
    """Client-portal users may only touch the client record they represent."""
    only = scoped_client_id(current_user)
    if only is not None and only != client_id:
        raise PermissionDeniedError("You do not have access to this client.")


@router.get("/", response_model=list[ClientResponse], summary="List clients")
async def list_clients(
    limit: int = Query(default=500, ge=1, le=1000, description="Maximum clients to return"),
    offset: int = Query(default=0, ge=0, description="Clients to skip, for paging"),
    search: str | None = Query(default=None, description="Match on name, email or GSTIN"),
    current_user: User = Depends(require(Permission.CLIENTS_READ)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> list[ClientResponse]:
    """Return a page of the workspace's clients, ordered by name.

    Always bounded — see :func:`app.services.client_service.list_clients`.
    A ``client`` user receives only the record they are linked to.
    """
    clients = await client_service.list_clients(db, ws, limit=limit, offset=offset, search=search)
    only = scoped_client_id(current_user)
    return [c for c in clients if only is None or c.id == only]


@router.post("/", response_model=ClientResponse, status_code=status.HTTP_201_CREATED, summary="Create a new client")
async def create_client(
    payload: ClientCreateRequest,
    current_user: User = Depends(require(Permission.CLIENTS_WRITE)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> ClientResponse:
    """Create a billing client in the caller's workspace.

    Raises:
        403 Forbidden: Role without ``clients:write`` (client users).
        409 Conflict: A client with the same email already exists in the workspace.
    """
    client = await client_service.create_client(db, payload, ws)
    await audit_service.record(
        db,
        action=AuditAction.CLIENT_CREATED,
        entity_type="client",
        entity_id=client.id,
        summary=f"Created client '{client.name}'.",
        actor=current_user,
        workspace_id=ws,
        changes=audit_service.context(name=client.name, email=client.email, gstin=client.gstin),
    )
    return client


@router.get("/{client_id}", response_model=ClientResponse, summary="Get a client by ID")
async def get_client(
    client_id: int,
    current_user: User = Depends(require(Permission.CLIENTS_READ)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> ClientResponse:
    """Retrieve a single client.

    Raises:
        404 Not Found: When the client does not exist.
        403 Forbidden: Client in another workspace, or not the client user's own record.
    """
    _assert_client_scope(current_user, client_id)
    return await client_service.get_client(db, client_id, ws)


@router.patch("/{client_id}", response_model=ClientResponse, summary="Update a client")
async def update_client(
    client_id: int,
    payload: ClientUpdateRequest,
    current_user: User = Depends(require(Permission.CLIENTS_WRITE)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> ClientResponse:
    """Partially update a client record.

    Raises:
        404 Not Found: When the client does not exist.
        403 Forbidden: Client in another workspace or role without ``clients:write``.
        409 Conflict: New email already used by another client in the workspace.
    """
    before = await client_service.get_client(db, client_id, ws)
    after = await client_service.update_client(db, client_id, payload, ws)
    changes = audit_service.diff(before, after)
    if changes:
        await audit_service.record(
            db,
            action=AuditAction.CLIENT_UPDATED,
            entity_type="client",
            entity_id=client_id,
            summary=f"Updated client '{after.name}' ({', '.join(sorted(changes))}).",
            actor=current_user,
            workspace_id=ws,
            changes=changes,
        )
    return after


@router.delete(
    "/{client_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_model=None,
    response_class=Response,
    summary="Delete a client",
)
async def delete_client(
    client_id: int,
    current_user: User = Depends(require(Permission.CLIENTS_DELETE)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> None:
    """Delete a client record (manager / admin only).

    Raises:
        404 Not Found: When the client does not exist.
        403 Forbidden: Client in another workspace or role without ``clients:delete``.
    """
    doomed = await client_service.get_client(db, client_id, ws)
    await client_service.delete_client(db, client_id, ws)
    await audit_service.record(
        db,
        action=AuditAction.CLIENT_DELETED,
        entity_type="client",
        entity_id=client_id,
        summary=f"Deleted client '{doomed.name}'.",
        actor=current_user,
        workspace_id=ws,
        changes=audit_service.context(name=doomed.name, email=doomed.email, gstin=doomed.gstin),
    )
