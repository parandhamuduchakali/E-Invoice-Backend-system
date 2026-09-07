"""Pydantic schemas for the audit trail API.

Read-only by design: there is no ``AuditEventCreateRequest``.  Audit rows are
written by :mod:`app.services.audit_service` as a side effect of the action
being audited, never by a client.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel


class AuditEventResponse(BaseModel):
    """One recorded event.

    Attributes:
        id: Primary key; also the insertion order.
        occurred_at: UTC timestamp the event was recorded.
        workspace_id: Workspace the event belongs to (null for anonymous events).
        actor_id: Acting user id, or null when the account has since been deleted.
        actor_email: Actor's address as captured at the time of the event.
        actor_role: Actor's role at the time of the event.
        action: Namespaced action, e.g. ``invoice.irn_recorded``.
        entity_type: Resource kind the event is about.
        entity_id: Identifier of that resource, as text.
        summary: One human-readable sentence.
        changes: ``{field: {"from": old, "to": new}}`` for updates, or free-form
            context for other actions; secrets removed, long values abbreviated.
        request_id: Correlates the event with the access log.
        ip_address: Caller's address.
        user_agent: Caller's User-Agent.
    """

    model_config = {"from_attributes": True}

    id: int
    occurred_at: datetime
    workspace_id: int | None
    actor_id: int | None
    actor_email: str | None
    actor_role: str | None
    action: str
    entity_type: str
    entity_id: str | None
    summary: str
    changes: dict[str, Any] | None
    request_id: str | None
    ip_address: str | None
    user_agent: str | None


class PaginatedAuditEvents(BaseModel):
    """Paginated wrapper returned by the audit list endpoint.

    Attributes:
        items: Events on the current page, newest first.
        total: Total number of events matching the query.
        page: Current 1-based page number.
        size: Page size requested.
        pages: Total number of pages available.
    """

    items: list[AuditEventResponse]
    total: int
    page: int
    size: int
    pages: int


class AuditIntegrityResponse(BaseModel):
    """Result of verifying the audit trail's hash chain.

    Attributes:
        checked: Rows examined.
        hashed: Rows carrying a hash (rows written before the chain existed do not).
        intact: True when every hashed row verifies and links to its predecessor.
        broken_at: Id of the first failing row, or null.
        reason: What was wrong with it, or null.
    """

    checked: int
    hashed: int
    intact: bool
    broken_at: int | None = None
    reason: str | None = None
