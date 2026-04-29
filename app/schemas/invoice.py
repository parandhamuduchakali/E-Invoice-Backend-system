"""Pydantic schemas for invoice and line-item CRUD operations."""

from __future__ import annotations

import re
from datetime import datetime

from pydantic import BaseModel, Field, field_validator, model_validator

from app.models.invoice import InvoiceStatus

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _validate_date(value: str, field_name: str) -> str:
    """Ensures a string matches YYYY-MM-DD format.

    Args:
        value: The string to validate.
        field_name: Used in the error message.

    Returns:
        The validated date string unchanged.

    Raises:
        ValueError: When the string does not match ISO-8601 date format.
    """
    if not _DATE_RE.match(value):
        raise ValueError(f"{field_name} must be in YYYY-MM-DD format.")
    return value


# ── Line Item Schemas ──────────────────────────────────────────────────────


class LineItemRequest(BaseModel):
    """A single line on a new or updated invoice.

    Attributes:
        description: What was sold or provided.
        quantity: Number of units (must be positive).
        unit_price: Price per unit in the account currency (must be ≥ 0).
    """

    description: str = Field(min_length=1, max_length=500)
    quantity: float = Field(gt=0)
    unit_price: float = Field(ge=0)


class LineItemResponse(BaseModel):
    """Serialised line item returned to API consumers.

    Attributes:
        id: Database primary key.
        description: Item description.
        quantity: Number of units.
        unit_price: Price per unit.
        amount: Computed quantity × unit_price.
    """

    model_config = {"from_attributes": True}

    id: int
    description: str
    quantity: float
    unit_price: float
    amount: float


# ── Invoice Schemas ────────────────────────────────────────────────────────


class InvoiceCreateRequest(BaseModel):
    """Payload for POST /api/v1/invoices.

    Attributes:
        client_id: Must reference an existing client owned by the caller.
        issue_date: ISO-8601 date the invoice was issued.
        due_date: ISO-8601 date payment is due (must be ≥ issue_date).
        tax_rate: Tax percentage applied to the subtotal (0–100).
        discount: Flat discount deducted from the gross total (≥ 0).
        notes: Optional free-form notes for the client.
        terms: Optional payment terms text.
        line_items: At least one line item is required.
    """

    client_id: int = Field(gt=0)
    issue_date: str
    due_date: str
    tax_rate: float = Field(default=0.0, ge=0, le=100)
    discount: float = Field(default=0.0, ge=0)
    notes: str | None = Field(default=None, max_length=2000)
    terms: str | None = Field(default=None, max_length=2000)
    line_items: list[LineItemRequest] = Field(min_length=1)

    @field_validator("issue_date")
    @classmethod
    def validate_issue_date(cls, v: str) -> str:
        return _validate_date(v, "issue_date")

    @field_validator("due_date")
    @classmethod
    def validate_due_date(cls, v: str) -> str:
        return _validate_date(v, "due_date")

    @model_validator(mode="after")
    def due_date_after_issue_date(self) -> InvoiceCreateRequest:
        """Ensures the due date is not before the issue date."""
        if self.issue_date and self.due_date and self.due_date < self.issue_date:
            raise ValueError("due_date must be on or after issue_date.")
        return self


class InvoiceUpdateRequest(BaseModel):
    """Payload for PATCH /api/v1/invoices/{id} — all fields optional.

    Note:
        Updating ``line_items`` replaces the entire set of existing items.
    """

    status: InvoiceStatus | None = None
    due_date: str | None = None
    tax_rate: float | None = Field(default=None, ge=0, le=100)
    discount: float | None = Field(default=None, ge=0)
    notes: str | None = Field(default=None, max_length=2000)
    terms: str | None = Field(default=None, max_length=2000)
    line_items: list[LineItemRequest] | None = None

    @field_validator("due_date")
    @classmethod
    def validate_due_date(cls, v: str | None) -> str | None:
        if v is not None:
            return _validate_date(v, "due_date")
        return v


class InvoiceResponse(BaseModel):
    """Full invoice representation returned to API consumers.

    Attributes:
        id: Database primary key.
        invoice_number: Human-readable invoice identifier.
        owner_id: ID of the owning user.
        client_id: ID of the billed client.
        status: Current lifecycle state.
        issue_date: ISO-8601 issue date.
        due_date: ISO-8601 due date.
        subtotal: Sum of line item amounts.
        tax_rate: Applied tax percentage.
        tax_amount: Computed tax value.
        discount: Applied discount amount.
        total: Final payable amount.
        notes: Client-visible notes.
        terms: Payment terms text.
        created_at: UTC creation timestamp.
        updated_at: UTC last-modified timestamp (null if never updated).
        line_items: Ordered list of line items.
    """

    model_config = {"from_attributes": True}

    id: int
    invoice_number: str
    owner_id: int
    client_id: int
    status: InvoiceStatus
    issue_date: str
    due_date: str
    subtotal: float
    tax_rate: float
    tax_amount: float
    discount: float
    total: float
    notes: str | None
    terms: str | None
    created_at: datetime
    updated_at: datetime | None
    line_items: list[LineItemResponse]


class InvoiceListItem(BaseModel):
    """Lightweight invoice representation used in list responses."""

    model_config = {"from_attributes": True}

    id: int
    invoice_number: str
    client_id: int
    status: InvoiceStatus
    issue_date: str
    due_date: str
    total: float
    created_at: datetime


class PaginatedInvoicesResponse(BaseModel):
    """Paginated wrapper returned by the invoice list endpoint.

    Attributes:
        items: Invoice summaries for the current page.
        total: Total number of invoices matching the query.
        page: Current 1-based page number.
        size: Page size requested.
        pages: Total number of pages available.
    """

    items: list[InvoiceListItem]
    total: int
    page: int
    size: int
    pages: int


class DashboardStatsResponse(BaseModel):
    """Aggregated statistics returned by the dashboard endpoint.

    Attributes:
        total_invoices: Total invoice count for the current user.
        total_paid: Sum of totals for paid invoices.
        total_pending: Sum of totals for sent (unpaid) invoices.
        overdue_count: Count of invoices with OVERDUE status.
    """

    total_invoices: int
    total_paid: float
    total_pending: float
    overdue_count: int
