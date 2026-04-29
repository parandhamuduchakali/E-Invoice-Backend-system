"""Client CRUD endpoints.

Routes
------
GET    /api/v1/clients/          List all clients for the current user.
POST   /api/v1/clients/          Create a new client.
GET    /api/v1/clients/{id}      Retrieve a single client.
PATCH  /api/v1/clients/{id}      Partially update a client.
DELETE /api/v1/clients/{id}      Delete a client.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, status
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_user
from app.database import get_db
from app.models.user import User
from app.schemas.client import ClientCreateRequest, ClientResponse, ClientUpdateRequest
from app.services import client_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/clients", tags=["Clients"])


@router.get("/", response_model=list[ClientResponse], summary="List all clients")
async def list_clients(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[ClientResponse]:
    """Return all clients belonging to the current user.

    Args:
        current_user: The authenticated user.
        db: Injected database session.

    Returns:
        A list of client records ordered by name.
    """
    return await client_service.list_clients(db, current_user.id)


@router.post(
    "/",
    response_model=ClientResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new client",
)
async def create_client(
    payload: ClientCreateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> ClientResponse:
    """Create a new billing client.

    Args:
        payload: Client data.
        current_user: The authenticated user.
        db: Injected database session.

    Returns:
        The newly created client.

    Raises:
        409 Conflict: When a client with the same email already exists.
    """
    return await client_service.create_client(db, payload, current_user.id)


@router.get("/{client_id}", response_model=ClientResponse, summary="Get a client by ID")
async def get_client(
    client_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> ClientResponse:
    """Retrieve a single client by its primary key.

    Args:
        client_id: The client's database ID.
        current_user: The authenticated user.
        db: Injected database session.

    Returns:
        The requested client.

    Raises:
        404 Not Found: When the client does not exist.
        403 Forbidden: When the client belongs to another user.
    """
    return await client_service.get_client(db, client_id, current_user.id)


@router.patch("/{client_id}", response_model=ClientResponse, summary="Update a client")
async def update_client(
    client_id: int,
    payload: ClientUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> ClientResponse:
    """Partially update a client record.

    Args:
        client_id: The client's database ID.
        payload: Fields to update (all optional).
        current_user: The authenticated user.
        db: Injected database session.

    Returns:
        The updated client.

    Raises:
        404 Not Found: When the client does not exist.
        403 Forbidden: When the client belongs to another user.
    """
    return await client_service.update_client(db, client_id, payload, current_user.id)


@router.delete(
    "/{client_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_model=None,
    response_class=Response,
    summary="Delete a client",
)
async def delete_client(
    client_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    """Delete a client record.

    Args:
        client_id: The client's database ID.
        current_user: The authenticated user.
        db: Injected database session.

    Raises:
        404 Not Found: When the client does not exist.
        403 Forbidden: When the client belongs to another user.
    """
    await client_service.delete_client(db, client_id, current_user.id)
