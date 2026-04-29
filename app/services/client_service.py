"""Client management service — CRUD operations for billing contacts."""

from __future__ import annotations

import logging

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.exceptions import ConflictError, NotFoundError, PermissionDeniedError
from app.models.client import Client
from app.schemas.client import ClientCreateRequest, ClientResponse, ClientUpdateRequest

logger = logging.getLogger(__name__)


async def create_client(
    db: AsyncSession,
    payload: ClientCreateRequest,
    owner_id: int,
) -> ClientResponse:
    """Persists a new client record owned by the given user.

    Args:
        db: Active database session.
        payload: Validated client data.
        owner_id: ID of the user creating this client.

    Returns:
        The created client as a :class:`~app.schemas.client.ClientResponse`.

    Raises:
        ConflictError: When the owner already has a client with the same email.
    """
    logger.info("Creating client '%s' for user id=%d.", payload.name, owner_id)

    client = Client(**payload.model_dump(), owner_id=owner_id)
    db.add(client)

    try:
        await db.flush()
    except IntegrityError:
        await db.rollback()
        raise ConflictError(f"A client with email '{payload.email}' already exists.")

    logger.info("Client id=%d created for user id=%d.", client.id, owner_id)
    return ClientResponse.model_validate(client)


async def list_clients(db: AsyncSession, owner_id: int) -> list[ClientResponse]:
    """Returns all clients owned by the given user.

    Args:
        db: Active database session.
        owner_id: ID of the requesting user.

    Returns:
        List of :class:`~app.schemas.client.ClientResponse` objects.
    """
    try:
        result = await db.execute(
            select(Client)
            .where(Client.owner_id == owner_id)
            .order_by(Client.name)
        )
        clients = result.scalars().all()
    except Exception:
        logger.exception("Failed to list clients for user id=%d.", owner_id)
        raise

    return [ClientResponse.model_validate(c) for c in clients]


async def _get_owned_client(db: AsyncSession, client_id: int, owner_id: int) -> Client:
    """Fetches a client and verifies ownership.

    Args:
        db: Active database session.
        client_id: Primary key of the client to fetch.
        owner_id: ID of the user making the request.

    Returns:
        The :class:`~app.models.client.Client` ORM instance.

    Raises:
        NotFoundError: When no client with ``client_id`` exists.
        PermissionDeniedError: When the client belongs to a different user.
    """
    result = await db.execute(select(Client).where(Client.id == client_id))
    client: Client | None = result.scalar_one_or_none()

    if client is None:
        raise NotFoundError("Client", client_id)
    if client.owner_id != owner_id:
        raise PermissionDeniedError("You do not have access to this client.")

    return client


async def get_client(
    db: AsyncSession, client_id: int, owner_id: int
) -> ClientResponse:
    """Returns a single client by ID.

    Args:
        db: Active database session.
        client_id: Primary key to look up.
        owner_id: ID of the requesting user.

    Returns:
        The client as a :class:`~app.schemas.client.ClientResponse`.

    Raises:
        NotFoundError: When the client does not exist.
        PermissionDeniedError: When the client belongs to another user.
    """
    client = await _get_owned_client(db, client_id, owner_id)
    return ClientResponse.model_validate(client)


async def update_client(
    db: AsyncSession,
    client_id: int,
    payload: ClientUpdateRequest,
    owner_id: int,
) -> ClientResponse:
    """Applies a partial update to a client record.

    Args:
        db: Active database session.
        client_id: Primary key of the client to update.
        payload: Fields to update — omitted fields are left unchanged.
        owner_id: ID of the requesting user.

    Returns:
        The updated client as a :class:`~app.schemas.client.ClientResponse`.

    Raises:
        NotFoundError: When the client does not exist.
        PermissionDeniedError: When the client belongs to another user.
    """
    client = await _get_owned_client(db, client_id, owner_id)

    for field, value in payload.model_dump(exclude_unset=True).items():
        setattr(client, field, value)

    await db.flush()
    logger.info("Client id=%d updated by user id=%d.", client_id, owner_id)
    return ClientResponse.model_validate(client)


async def delete_client(
    db: AsyncSession, client_id: int, owner_id: int
) -> None:
    """Deletes a client record.

    Args:
        db: Active database session.
        client_id: Primary key of the client to delete.
        owner_id: ID of the requesting user.

    Raises:
        NotFoundError: When the client does not exist.
        PermissionDeniedError: When the client belongs to another user.
    """
    client = await _get_owned_client(db, client_id, owner_id)
    await db.delete(client)
    await db.flush()
    logger.info("Client id=%d deleted by user id=%d.", client_id, owner_id)
