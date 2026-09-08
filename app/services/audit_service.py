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
import hashlib
import io
import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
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
        # Set here rather than by the database default so the timestamp is part
        # of the row's hash; a value chosen after the hash would not be covered.
        occurred_at=datetime.now(UTC),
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
    await _append(
        db,
        _row(
            action=action,
            entity_type=entity_type,
            summary=summary,
            actor=actor,
            workspace_id=workspace_id,
            entity_id=entity_id,
            changes=changes,
            actor_email=actor_email,
        ),
    )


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
            await _append(
                session,
                _row(
                    action=action,
                    entity_type=entity_type,
                    summary=summary,
                    actor=actor,
                    workspace_id=workspace_id,
                    entity_id=entity_id,
                    changes=changes,
                    actor_email=actor_email,
                ),
            )
            await session.commit()
    except Exception:  # noqa: BLE001 — auditing must never mask the real error
        logger.exception("Failed to write audit event '%s'.", action)


# -- The hash chain ---------------------------------------------------------
#
# Every row's hash covers its own content and the previous row's hash. Alter
# any row and its hash no longer matches; delete any row and the next row's
# prev_hash points at nothing. prev_hash is UNIQUE, which is what keeps the
# chain linear under concurrency: two writers that both read the same
# predecessor cannot both commit, so the loser re-reads and retries.
#
# This is tamper *evidence*, not tamper *proofing*: someone with write access
# to the table and knowledge of this code could rewrite the whole chain. What
# it rules out is the quiet edit — and on PostgreSQL a trigger refuses UPDATE
# and DELETE outright (see the e5f2a7c93b18 migration).

_HASHED_FIELDS = (
    "occurred_at", "workspace_id", "actor_id", "actor_email", "actor_role", "action",
    "entity_type", "entity_id", "summary", "changes", "request_id", "ip_address", "user_agent",
)
_CHAIN_RETRIES = 5
#: Fixed, so every API instance takes the same lock.
_CHAIN_LOCK_KEY = 0x41554449  # 'AUDI'



def compute_row_hash(row: AuditEvent) -> str:
    """SHA-256 over the row's content and its predecessor's hash, canonically."""
    material: dict[str, Any] = {}
    for name in _HASHED_FIELDS:
        value = getattr(row, name)
        if isinstance(value, datetime):
            # SQLite hands timestamps back naive; PostgreSQL hands them back
            # aware. Both mean UTC here, so canonicalise to one spelling or the
            # hash would differ between writing and re-reading the same row.
            aware = value if value.tzinfo else value.replace(tzinfo=UTC)
            value = aware.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        material[name] = value
    material["prev_hash"] = row.prev_hash
    canonical = json.dumps(material, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


async def _latest_hash(db: AsyncSession) -> str | None:
    """The newest hashed row's hash — the link the next row must carry."""
    return (
        await db.execute(
            select(AuditEvent.row_hash)
            .where(AuditEvent.row_hash.is_not(None))
            .order_by(AuditEvent.id.desc())
            .limit(1)
        )
    ).scalar_one_or_none()


async def _append(db: AsyncSession, row: AuditEvent) -> None:
    """Links the row to the chain and inserts it, retrying on a lost race.

    The insert runs in a savepoint so a uniqueness collision on ``prev_hash``
    rolls back only this row, never the business change the caller made in
    the same transaction.
    """
    for attempt in range(1, _CHAIN_RETRIES + 1):
        # PostgreSQL: hold a lock over the read-then-insert for the rest of this
        # transaction. Without it every concurrent audited write races on the
        # prev_hash unique index, and each loser pays a full round trip to try
        # again; with it they queue for a moment instead.
        if db.bind is not None and db.bind.dialect.name == "postgresql":
            await db.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": _CHAIN_LOCK_KEY})
        row.prev_hash = await _latest_hash(db)
        row.row_hash = compute_row_hash(row)
        try:
            async with db.begin_nested():
                db.add(row)
                await db.flush()
            return
        except IntegrityError:
            if attempt == _CHAIN_RETRIES:
                raise
            # Someone else appended between our read and our write; the row we
            # built now points at a stale predecessor. Detach it and relink.
            db.expunge(row)
            logger.debug("Audit chain collision on attempt %d; relinking.", attempt)


@dataclass(slots=True)
class ChainReport:
    """Result of walking the chain.

    Attributes:
        checked: Rows examined.
        hashed: Rows that carry a hash (rows written before the chain existed
            do not, and are reported rather than failed).
        intact: True when every hashed row verifies and links to its predecessor.
        broken_at: Id of the first row that failed, or None.
        reason: What was wrong with it, or None.
    """

    checked: int
    hashed: int
    intact: bool
    broken_at: int | None = None
    reason: str | None = None


async def verify_chain(db: AsyncSession) -> ChainReport:
    """Recomputes every row's hash and checks each links to the one before.

    Detects an altered row (its hash no longer matches its content), a deleted
    row (the next row's ``prev_hash`` names a hash that is not the previous
    row's), and a reordered or inserted row (same symptom). Rows from before
    the chain existed have no hash and are skipped, not failed.
    """
    checked = hashed = 0
    expected_prev: str | None = None
    seen_hashed = False
    result = await db.stream(select(AuditEvent).order_by(AuditEvent.id))
    async for row in result.scalars():
        checked += 1
        if row.row_hash is None:
            if seen_hashed:
                return ChainReport(checked, hashed, False, row.id, "row has no hash but follows hashed rows")
            continue
        hashed += 1
        if seen_hashed and row.prev_hash != expected_prev:
            return ChainReport(
                checked, hashed, False, row.id,
                "prev_hash does not match the previous row — a row was altered, deleted or inserted",
            )
        if compute_row_hash(row) != row.row_hash:
            return ChainReport(checked, hashed, False, row.id, "row content does not match its hash")
        expected_prev = row.row_hash
        seen_hashed = True
    return ChainReport(checked, hashed, True)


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
