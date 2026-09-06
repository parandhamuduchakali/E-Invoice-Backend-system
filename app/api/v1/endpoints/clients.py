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

from fastapi import APIRouter, Depends, status
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.permissions import Permission, require, resolve_workspace_id, scoped_client_id
from app.database import get_db
from app.exceptions import PermissionDeniedError
from app.models.user import User
from app.schemas.client import ClientCreateRequest, ClientResponse, ClientUpdateRequest
from app.services import client_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/clients", tags=["Clients"])


def _assert_client_scope(current_user: User, client_id: int) -> None:
    """Client-portal users may only touch the client record they represent."""
    only = scoped_client_id(current_user)
    if only is not None and only != client_id:
        raise PermissionDeniedError("You do not have access to this client.")


@router.get("/", response_model=list[ClientResponse], summary="List clients")
async def list_clients(
    current_user: User = Depends(require(Permission.CLIENTS_READ)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> list[ClientResponse]:
    """Return the workspace's clients ordered by name.

    A ``client`` user receives only the record they are linked to.
    """
    clients = await client_service.list_clients(db, ws)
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
    return await client_service.create_client(db, payload, ws)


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
    return await client_service.update_client(db, client_id, payload, ws)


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
    await client_service.delete_client(db, client_id, ws)
