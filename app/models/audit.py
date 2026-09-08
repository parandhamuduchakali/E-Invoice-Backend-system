"""Append-only audit trail of business events.

Why a table and not just the request log
----------------------------------------
``app/middleware.py`` already writes one structured line per HTTP request, but
those lines answer "what traffic did the service see?".  A GST/accounting
deployment has to answer a different question — "who changed this invoice, when,
and from what to what?" — months later, from a queryable, exportable store that
survives log rotation.  That is what :class:`AuditEvent` holds.

Append-only
-----------
The ORM refuses to update or delete an :class:`AuditEvent` (see the mapper
listeners at the bottom of this module), and no endpoint exposes a write, so an
audit row cannot be edited through the application.  Two limits are worth
stating plainly:

* the listeners are ORM-level, so a bulk ``DELETE FROM audit_events`` issued
  straight through SQLAlchemy Core or ``psql`` still works — the row is
  protected against the application, not against the database administrator.
  Grant the application role ``INSERT``/``SELECT`` only if you need that too;
* ``actor_id`` is ``ON DELETE SET NULL`` rather than ``CASCADE`` on purpose:
  deleting a user must never delete the record of what that user did, so the
  human-readable ``actor_email`` and ``actor_role`` are denormalised onto every
  row and stay readable afterwards.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    event,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class AuditAction:
    """Catalogue of ``AuditEvent.action`` values.

    Deliberately plain strings rather than a SQL ``Enum``: new actions are
    added as the application grows, and on PostgreSQL every added enum member
    would otherwise need an ``ALTER TYPE`` migration.  Values are namespaced
    ``<entity>.<verb>`` so a UI can group them.
    """

    # ── Authentication ────────────────────────────────────────────────────
    LOGIN_SUCCEEDED = "auth.login_succeeded"
    LOGIN_FAILED = "auth.login_failed"
    LOGOUT = "auth.logout"
    REGISTERED = "auth.registered"
    # Event names, not secrets: bandit flags the word "password".
    PASSWORD_CHANGED = "auth.password_changed"  # nosec B105
    PASSWORD_RESET_REQUESTED = "auth.password_reset_requested"  # nosec B105
    PASSWORD_RESET_COMPLETED = "auth.password_reset_completed"  # nosec B105
    MFA_ENABLED = "auth.mfa_enabled"
    MFA_DISABLED = "auth.mfa_disabled"
    MFA_FAILED = "auth.mfa_failed"
    REFRESH_TOKEN_REUSED = "auth.refresh_token_reused"  # nosec B105
    # A rotated refresh token presented a second time: someone holds a copy.

    # ── Users / seller profile ────────────────────────────────────────────
    USER_CREATED = "user.created"
    USER_UPDATED = "user.updated"
    PROFILE_UPDATED = "user.profile_updated"
    SELLER_PROFILE_UPDATED = "seller_profile.updated"

    # ── Clients ───────────────────────────────────────────────────────────
    CLIENT_CREATED = "client.created"
    CLIENT_UPDATED = "client.updated"
    CLIENT_DELETED = "client.deleted"

    # ── Invoices ──────────────────────────────────────────────────────────
    INVOICE_CREATED = "invoice.created"
    INVOICE_UPDATED = "invoice.updated"
    INVOICE_DELETED = "invoice.deleted"
    EINVOICE_GENERATED = "invoice.einvoice_generated"
    IRN_RECORDED = "invoice.irn_recorded"
    IRP_SUBMITTED = "invoice.irp_submitted"
    IRP_SUBMISSION_FAILED = "invoice.irp_submission_failed"
    IRN_CANCELLED = "invoice.irn_cancelled"
    IRN_CANCELLATION_FAILED = "invoice.irn_cancellation_failed"

    # ── IRP configuration ───────────────────────────────────────────────
    IRP_CREDENTIALS_UPDATED = "irp.credentials_updated"
    IRP_CREDENTIALS_REMOVED = "irp.credentials_removed"

    # ── Documents ─────────────────────────────────────────────────────────
    DOCUMENT_UPLOADED = "document.uploaded"
    DOCUMENT_DELETED = "document.deleted"
    DOCUMENT_OCR_RETRIED = "document.ocr_retried"

    @classmethod
    def all(cls) -> list[str]:
        """Every known action value, sorted — used to populate filter menus."""
        return sorted(
            value
            for name, value in vars(cls).items()
            if not name.startswith("_") and isinstance(value, str)
        )


class AuditImmutableError(RuntimeError):
    """Raised when code tries to modify or delete a persisted audit event."""


class AuditEvent(Base):
    """One recorded business event: who did what, to which record, when.

    Attributes:
        id: Auto-incremented primary key (also the insertion order).
        occurred_at: UTC timestamp the event was recorded.
        workspace_id: Owner id of the workspace the event belongs to, so a
            manager only ever reads their own workspace's history.  Null for
            events that happen before a workspace is known (a failed login).
        actor_id: The acting user, or null for anonymous/deleted actors.
        actor_email: Actor's email captured at the time of the event; survives
            the user record being deleted or the address being changed.
        actor_role: Actor's role at the time of the event.
        action: One of :class:`AuditAction`, e.g. ``invoice.irn_recorded``.
        entity_type: Resource kind the event is about (``invoice``, ``client``,
            ``user``, ``document``, ``auth``).
        entity_id: Identifier of that resource, as text so non-integer keys fit.
        summary: One human-readable sentence describing the event.
        changes: ``{field: {"from": old, "to": new}}`` for updates; free-form
            context for other actions.  Secrets are stripped and long values
            truncated by :func:`app.services.audit_service.diff`.
        request_id: The ``X-Request-ID`` of the originating request, so an
            audit row can be joined to the access log.
        ip_address: Caller's address (honours ``TRUST_PROXY_HEADERS``).
        user_agent: Caller's ``User-Agent``, truncated.
        prev_hash: ``row_hash`` of the preceding event (null for the first).
        row_hash: SHA-256 over this row's content and ``prev_hash``; see
            :func:`app.services.audit_service.verify_chain`.
    """

    __tablename__ = "audit_events"
    __table_args__ = (
        # The list view is always "this workspace, newest first"; the export
        # and the date filters walk the same index.
        Index("ix_audit_events_workspace_occurred", "workspace_id", "occurred_at"),
        Index("ix_audit_events_entity", "entity_type", "entity_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )
    workspace_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    actor_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    actor_email: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    actor_role: Mapped[str | None] = mapped_column(String(20), nullable=True)
    action: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    entity_type: Mapped[str] = mapped_column(String(32), nullable=False)
    entity_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    summary: Mapped[str] = mapped_column(String(500), nullable=False)
    changes: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    ip_address: Mapped[str | None] = mapped_column(String(64), nullable=True)
    user_agent: Mapped[str | None] = mapped_column(String(255), nullable=True)
    # ── Tamper evidence ─────────────────────────────────────────────────
    # Each row's hash covers its own content *and* the previous row's hash, so
    # altering or deleting any row breaks every hash after it. prev_hash is
    # UNIQUE: two writers that both read the same predecessor cannot both
    # commit, which is what keeps the chain linear under concurrency (the
    # loser retries — see audit_service.record).
    prev_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, unique=True)
    row_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)

    def __repr__(self) -> str:
        return (
            f"<AuditEvent id={self.id} action={self.action!r} "
            f"entity={self.entity_type}:{self.entity_id} actor={self.actor_email!r}>"
        )


@event.listens_for(AuditEvent, "before_update", propagate=True)
def _reject_update(_mapper: Any, _connection: Any, _target: AuditEvent) -> None:
    """Blocks any ORM update of a persisted audit event."""
    raise AuditImmutableError("Audit events are append-only and cannot be modified.")


@event.listens_for(AuditEvent, "before_delete", propagate=True)
def _reject_delete(_mapper: Any, _connection: Any, _target: AuditEvent) -> None:
    """Blocks any ORM delete of a persisted audit event."""
    raise AuditImmutableError("Audit events are append-only and cannot be deleted.")
