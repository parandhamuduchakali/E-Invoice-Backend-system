"""Client management service — CRUD operations for billing contacts."""

from __future__ import annotations

import logging

from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.exceptions import ConflictError, NotFoundError, PermissionDeniedError
from app.models.client import Client
from app.models.invoice import Invoice
from app.models.user import User
from app.schemas.client import ClientCreateRequest, ClientResponse, ClientUpdateRequest

logger = logging.getLogger(__name__)


async def _email_in_use(
    db: AsyncSession,
    owner_id: int,
    email: str,
    exclude_client_id: int | None = None,
) -> bool:
    """Returns True when the owner already has a client with this email.

    Args:
        db: Active database session.
        owner_id: ID of the owning user.
        email: Contact email to check.
        exclude_client_id: Client ID to ignore (the record being updated).
    """
    query = select(Client.id).where(Client.owner_id == owner_id, Client.email == email)
    if exclude_client_id is not None:
        query = query.where(Client.id != exclude_client_id)
    result = await db.execute(query.limit(1))
    return result.scalar_one_or_none() is not None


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

    if await _email_in_use(db, owner_id, payload.email):
        raise ConflictError(f"A client with email '{payload.email}' already exists.")

    client = Client(**payload.model_dump(), owner_id=owner_id)
    db.add(client)

    try:
        await db.flush()
    except IntegrityError:
        # Guards the race where two requests create the same email concurrently.
        await db.rollback()
        raise ConflictError(f"A client with email '{payload.email}' already exists.")

    logger.info("Client id=%d created for user id=%d.", client.id, owner_id)
    return ClientResponse.model_validate(client)


async def list_clients(
    db: AsyncSession,
    owner_id: int,
    *,
    limit: int = 500,
    offset: int = 0,
    search: str | None = None,
) -> list[ClientResponse]:
    """Returns a bounded page of the clients owned by the given user.

    The query is always limited: a workspace that grows to tens of thousands of
    clients would otherwise load every row into memory on each request. The
    default ceiling is high enough that the UI's client picker still gets one
    page, and ``search`` lets it filter server-side instead of fetching more.

    Args:
        db: Active database session.
        owner_id: ID of the requesting user.
        limit: Maximum rows to return.
        offset: Rows to skip, for paging.
        search: Case-insensitive match on name, email or GSTIN.

    Returns:
        List of :class:`~app.schemas.client.ClientResponse` objects, by name.
    """
    query = select(Client).where(Client.owner_id == owner_id)
    if search:
        term = f"%{search.strip()}%"
        query = query.where(
            or_(Client.name.ilike(term), Client.email.ilike(term), Client.gstin.ilike(term))
        )

    try:
        result = await db.execute(query.order_by(Client.name).offset(offset).limit(limit))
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
        ConflictError: When the new email is already used by another client
            of the same owner.
    """
    client = await _get_owned_client(db, client_id, owner_id)

    updates = payload.model_dump(exclude_unset=True)

    # ``name`` and ``email`` are NOT NULL — ignore explicit nulls for them.
    for required in ("name", "email"):
        if required in updates and updates[required] is None:
            del updates[required]

    new_email = updates.get("email")
    if new_email and new_email != client.email:
        if await _email_in_use(db, owner_id, new_email, exclude_client_id=client_id):
            raise ConflictError(f"A client with email '{new_email}' already exists.")

    for field, value in updates.items():
        setattr(client, field, value)

    try:
        await db.flush()
    except IntegrityError:
        await db.rollback()
        raise ConflictError(f"A client with email '{new_email}' already exists.")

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

    # invoices.client_id is NOT NULL with ON DELETE RESTRICT: a client with
    # invoices cannot be removed. Report it as a conflict instead of a 500.
    invoice_count = (
        await db.execute(select(func.count(Invoice.id)).where(Invoice.client_id == client_id))
    ).scalar_one()
    portal_users = (
        await db.execute(select(func.count(User.id)).where(User.client_id == client_id))
    ).scalar_one()
    if portal_users:
        # A client user can only ever see this one client. Delete the row and
        # they keep signing in to a portal that shows nothing and cannot be
        # repointed — client_id has no foreign key to catch it for us.
        raise ConflictError(
            f"Client '{client.name}' has {portal_users} portal user(s) linked to it. Reassign or "
            "deactivate them first; deleting the client would leave them signed in with no access."
        )

    if invoice_count:
        raise ConflictError(
            f"Client '{client.name}' has {invoice_count} invoice(s) and cannot be deleted. "
            "Delete or cancel those invoices first."
        )

    await db.delete(client)
    await db.flush()
    logger.info("Client id=%d deleted by user id=%d.", client_id, owner_id)
