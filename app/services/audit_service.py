"""Writing and reading the append-only audit trail.

Recording
---------
Endpoints call :func:`record` with the acting user and a short summary.  The
event is added to *the request's own session*, so it commits in the same
transaction as the change it describes: an invoice update that rolls back
leaves no audit row claiming it happened, and a recorded update can never be
missing its audit row.

The one exception is :func:`record_detached`, which opens its own session and
commits immediately.  It exists for events that accompany a *failed* request —
a rejected login raises, so the request session is never committed — and for
background work that has no request session.

Reading
-------
:func:`list_events` and :func:`export_csv` are workspace-scoped: a manager sees
their own workspace, an admin may ask for the whole platform.
"""

from __future__ import annotations

import csv
import io
import logging
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any

from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import ColumnElement

from app.core.request_context import current_ip, current_request_id, current_user_agent
from app.database import AsyncSessionLocal
from app.models.audit import AuditEvent
from app.models.user import User
from app.schemas.audit import AuditEventResponse, PaginatedAuditEvents

logger = logging.getLogger(__name__)

# The session factory :func:`record_detached` opens its own connection with.
# Held as a module attribute so tests can point it at their own engine — a
# detached write would otherwise bypass the ``get_db`` override and land in the
# developer's real database.
session_factory = AsyncSessionLocal

# Never copied into an audit row, whatever the caller passes.  Credentials and
# reset tokens have no business in a table that is deliberately kept forever.
REDACTED_FIELDS = frozenset(
    {
        "password",
        "new_password",
        "current_password",
        "hashed_password",
        "token",
        "refresh_token",
        "access_token",
        "secret",
    }
)

# Long values (a signed QR code is a multi-kilobyte JWT; line_items is a list)
# are stored abbreviated: the trail records *that* a field changed, and enough
# to recognise the change, not a second copy of the invoice.
MAX_VALUE_LENGTH = 300
SUMMARY_MAX_LENGTH = 500
EXPORT_MAX_ROWS = 10_000


# -- Building the ``changes`` payload ---------------------------------------


def snapshot(value: BaseModel | Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalises a response model (or plain mapping) into a comparable dict.

    Args:
        value: A pydantic model, a mapping, or None.

    Returns:
        A JSON-safe dict; empty when ``value`` is None.
    """
    if value is None:
        return {}
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return dict(value)


def _compact(value: Any) -> Any:
    """Shortens a value to something a trail can hold without becoming a copy."""
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, list | dict):
        return f"{type(value).__name__}({len(value)} entries)"
    text = value if isinstance(value, str) else repr(value)
    return text if len(text) <= MAX_VALUE_LENGTH else text[: MAX_VALUE_LENGTH - 3] + "..."


def diff(
    before: BaseModel | Mapping[str, Any] | None,
    after: BaseModel | Mapping[str, Any] | None,
    *,
    ignore: Iterable[str] = ("updated_at",),
) -> dict[str, dict[str, Any]]:
    """Field-level differences between two snapshots.

    Args:
        before: State before the change (None for a creation).
        after: State after the change (None for a deletion).
        ignore: Fields to leave out — by default the bookkeeping timestamp,
            which changes on every write and says nothing about intent.

    Returns:
        ``{field: {"from": old, "to": new}}`` for every field that differs,
        with secrets removed and long values abbreviated.  Empty when nothing
        the trail cares about changed.
    """
    old, new = snapshot(before), snapshot(after)
    skip = set(ignore) | REDACTED_FIELDS
    changed: dict[str, dict[str, Any]] = {}
    for field in sorted(set(old) | set(new)):
        if field in skip:
            continue
        was, now = old.get(field), new.get(field)
        if was != now:
            changed[field] = {"from": _compact(was), "to": _compact(now)}
    return changed


def context(**values: Any) -> dict[str, Any]:
    """Free-form ``changes`` payload for actions that are not field updates.

    Secrets are dropped and long values abbreviated exactly as in :func:`diff`,
    so a careless caller cannot write a password into the trail.
    """
    return {
        key: _compact(value)
        for key, value in values.items()
        if key not in REDACTED_FIELDS and value is not None
    }


# -- Recording --------------------------------------------------------------


def _row(
    *,
    action: str,
    entity_type: str,
    summary: str,
    actor: User | None,
    workspace_id: int | None,
    entity_id: int | str | None,
    changes: Mapping[str, Any] | None,
    actor_email: str | None,
) -> AuditEvent:
    """Builds the ORM row, pulling caller details from the request context."""
    if workspace_id is None and actor is not None:
        workspace_id = actor.organization_id or actor.id

    return AuditEvent(
        workspace_id=workspace_id,
        actor_id=actor.id if actor else None,
        actor_email=actor.email if actor else actor_email,
        actor_role=actor.role.value if actor else None,
        action=action,
        entity_type=entity_type,
        entity_id=None if entity_id is None else str(entity_id)[:64],
        summary=summary[:SUMMARY_MAX_LENGTH],
        changes=dict(changes) if changes else None,
        request_id=current_request_id(),
        ip_address=current_ip(),
        user_agent=current_user_agent(),
    )


async def record(
    db: AsyncSession,
    *,
    action: str,
    entity_type: str,
    summary: str,
    actor: User | None = None,
    workspace_id: int | None = None,
    entity_id: int | str | None = None,
    changes: Mapping[str, Any] | None = None,
    actor_email: str | None = None,
) -> None:
    """Appends an event to the caller's transaction.

    Args:
        db: The request's session — the event commits with the change it
            describes, or not at all.
        action: One of :class:`app.models.audit.AuditAction`.
        entity_type: ``invoice`` / ``client`` / ``user`` / ``document`` / ``auth``.
        summary: One sentence, shown as-is in the audit UI.
        actor: The acting user; None for anonymous events.
        workspace_id: Workspace the event belongs to; defaults to the actor's.
        entity_id: Identifier of the affected record.
        changes: Output of :func:`diff` or :func:`context`.
        actor_email: Address to record when there is no ``actor`` — a failed
            login names an account that may not even exist.
    """
    db.add(
        _row(
            action=action,
            entity_type=entity_type,
            summary=summary,
            actor=actor,
            workspace_id=workspace_id,
            entity_id=entity_id,
            changes=changes,
            actor_email=actor_email,
        )
    )
    await db.flush()


async def record_detached(
    *,
    action: str,
    entity_type: str,
    summary: str,
    actor: User | None = None,
    workspace_id: int | None = None,
    entity_id: int | str | None = None,
    changes: Mapping[str, Any] | None = None,
    actor_email: str | None = None,
) -> None:
    """Records an event in its own session and commits it immediately.

    For events that belong to a request which is about to fail: a rejected
    login raises before the request session is committed, so writing the event
    there would discard exactly the record a security review needs.

    Never raises — a trail that cannot be written must not turn a 401 into a 500.
    """
    try:
        async with session_factory() as session:
            session.add(
                _row(
                    action=action,
                    entity_type=entity_type,
                    summary=summary,
                    actor=actor,
                    workspace_id=workspace_id,
                    entity_id=entity_id,
                    changes=changes,
                    actor_email=actor_email,
                )
            )
            await session.commit()
    except Exception:  # noqa: BLE001 — auditing must never mask the real error
        logger.exception("Failed to write audit event '%s'.", action)


# -- Reading ----------------------------------------------------------------


def _conditions(
    *,
    workspace_id: int | None,
    action: str | None,
    entity_type: str | None,
    entity_id: str | None,
    actor_id: int | None,
    date_from: datetime | None,
    date_to: datetime | None,
) -> Sequence[ColumnElement[bool]]:
    """The shared WHERE clause behind the list and the export."""
    conditions: list[ColumnElement[bool]] = []
    if workspace_id is not None:
        conditions.append(AuditEvent.workspace_id == workspace_id)
    if action:
        conditions.append(AuditEvent.action == action)
    if entity_type:
        conditions.append(AuditEvent.entity_type == entity_type)
    if entity_id:
        conditions.append(AuditEvent.entity_id == entity_id)
    if actor_id is not None:
        conditions.append(AuditEvent.actor_id == actor_id)
    if date_from is not None:
        conditions.append(AuditEvent.occurred_at >= date_from)
    if date_to is not None:
        conditions.append(AuditEvent.occurred_at <= date_to)
    return conditions


async def list_events(
    db: AsyncSession,
    *,
    workspace_id: int | None,
    page: int = 1,
    size: int = 25,
    action: str | None = None,
    entity_type: str | None = None,
    entity_id: str | None = None,
    actor_id: int | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
) -> PaginatedAuditEvents:
    """Returns a page of events, newest first.

    Args:
        db: Active database session.
        workspace_id: Restrict to one workspace; None means every workspace
            (admins only — :mod:`app.api.v1.endpoints.audit` enforces that).
        page: 1-based page number.
        size: Rows per page.
        action / entity_type / entity_id / actor_id: Optional equality filters.
        date_from / date_to: Inclusive bounds on ``occurred_at``.

    Returns:
        A :class:`~app.schemas.audit.PaginatedAuditEvents`.
    """
    conditions = _conditions(
        workspace_id=workspace_id,
        action=action,
        entity_type=entity_type,
        entity_id=entity_id,
        actor_id=actor_id,
        date_from=date_from,
        date_to=date_to,
    )
    total = (await db.execute(select(func.count(AuditEvent.id)).where(*conditions))).scalar_one()
    rows = (
        (
            await db.execute(
                select(AuditEvent)
                .where(*conditions)
                .order_by(AuditEvent.occurred_at.desc(), AuditEvent.id.desc())
                .offset((page - 1) * size)
                .limit(size)
            )
        )
        .scalars()
        .all()
    )

    return PaginatedAuditEvents(
        items=[AuditEventResponse.model_validate(row) for row in rows],
        total=total,
        page=page,
        size=size,
        pages=(total + size - 1) // size if size else 0,
    )


CSV_COLUMNS = (
    "id",
    "occurred_at",
    "action",
    "entity_type",
    "entity_id",
    "actor_email",
    "actor_role",
    "summary",
    "changes",
    "ip_address",
    "request_id",
)


def _describe(changes: Mapping[str, Any] | None) -> str:
    """Renders a ``changes`` payload as one CSV-friendly cell."""
    if not changes:
        return ""
    parts = []
    for field, value in changes.items():
        if isinstance(value, dict) and "to" in value:
            parts.append(f"{field}: {value.get('from')!r} -> {value.get('to')!r}")
        else:
            parts.append(f"{field}: {value!r}")
    return "; ".join(parts)


async def export_csv(
    db: AsyncSession,
    *,
    workspace_id: int | None,
    action: str | None = None,
    entity_type: str | None = None,
    entity_id: str | None = None,
    actor_id: int | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    limit: int = EXPORT_MAX_ROWS,
) -> str:
    """Renders matching events as CSV, oldest first (reading order).

    Capped at ``limit`` rows so one request cannot try to serialise a
    multi-year trail into memory; narrow the date range to export more.
    """
    conditions = _conditions(
        workspace_id=workspace_id,
        action=action,
        entity_type=entity_type,
        entity_id=entity_id,
        actor_id=actor_id,
        date_from=date_from,
        date_to=date_to,
    )
    rows = (
        (
            await db.execute(
                select(AuditEvent)
                .where(*conditions)
                .order_by(AuditEvent.occurred_at.asc(), AuditEvent.id.asc())
                .limit(limit)
            )
        )
        .scalars()
        .all()
    )

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for row in rows:
        writer.writerow(
            [
                row.id,
                row.occurred_at.isoformat() if row.occurred_at else "",
                row.action,
                row.entity_type,
                row.entity_id or "",
                row.actor_email or "",
                row.actor_role or "",
                row.summary,
                _describe(row.changes),
                row.ip_address or "",
                row.request_id or "",
            ]
        )
    return buffer.getvalue()
