"""ORM models for invoices and their constituent line items."""

from __future__ import annotations

import enum
from datetime import datetime

from sqlalchemy import DateTime, Enum, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class InvoiceStatus(str, enum.Enum):
    """Lifecycle states an invoice can occupy.

    Attributes:
        DRAFT: Created but not yet sent to the client.
        SENT: Delivered to the client, awaiting payment.
        PAID: Payment received in full.
        OVERDUE: Past the due date without payment.
        CANCELLED: Voided; should not be paid.
    """

    DRAFT = "draft"
    SENT = "sent"
    PAID = "paid"
    OVERDUE = "overdue"
    CANCELLED = "cancelled"


class Invoice(Base):
    """A single invoice document owned by a user and addressed to a client.

    Monetary values (subtotal, tax_amount, total) are always stored in the
    same currency as configured by the owning user's account.

    Attributes:
        id: Auto-incremented primary key.
        invoice_number: Human-readable unique identifier (e.g. ``INV-2025-0001``).
        owner_id: Foreign key to the issuing user.
        client_id: Foreign key to the billing recipient.
        status: Current lifecycle state.
        issue_date: ISO-8601 date string (``YYYY-MM-DD``) invoice was issued.
        due_date: ISO-8601 date string (``YYYY-MM-DD``) payment is due.
        subtotal: Sum of all line item amounts before tax and discount.
        tax_rate: Tax percentage applied to the subtotal.
        tax_amount: Computed tax value (subtotal × tax_rate / 100).
        discount: Flat discount amount deducted from the gross total.
        total: Final payable amount (subtotal + tax_amount − discount).
        notes: Free-form notes visible to the client.
        terms: Payment terms and conditions.
        created_at: UTC timestamp of record creation.
        updated_at: UTC timestamp of last modification.
    """

    __tablename__ = "invoices"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    invoice_number: Mapped[str] = mapped_column(String(50), unique=True, index=True, nullable=False)
    owner_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    client_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("clients.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    status: Mapped[str] = mapped_column(
        Enum(InvoiceStatus), default=InvoiceStatus.DRAFT, nullable=False
    )
    issue_date: Mapped[str] = mapped_column(String(10), nullable=False)
    due_date: Mapped[str] = mapped_column(String(10), nullable=False)
    subtotal: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    tax_rate: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    tax_amount: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    discount: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    total: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    terms: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), onupdate=func.now(), nullable=True
    )

    owner: Mapped[User] = relationship("User", back_populates="invoices")  # type: ignore[name-defined]  # noqa: F821
    client: Mapped[Client] = relationship("Client", back_populates="invoices")  # type: ignore[name-defined]  # noqa: F821
    line_items: Mapped[list[LineItem]] = relationship(
        "LineItem", back_populates="invoice", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Invoice id={self.id} number={self.invoice_number!r} status={self.status}>"


class LineItem(Base):
    """A single billable item on an invoice.

    Attributes:
        id: Auto-incremented primary key.
        invoice_id: Foreign key to the parent invoice.
        description: Human-readable description of the service or product.
        quantity: Number of units (supports fractional quantities).
        unit_price: Price per unit.
        amount: Computed as ``quantity × unit_price``.
    """

    __tablename__ = "line_items"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    invoice_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("invoices.id", ondelete="CASCADE"), nullable=False, index=True
    )
    description: Mapped[str] = mapped_column(String(500), nullable=False)
    quantity: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    unit_price: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    amount: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    invoice: Mapped[Invoice] = relationship("Invoice", back_populates="line_items")

    def __repr__(self) -> str:
        return f"<LineItem id={self.id} description={self.description!r} amount={self.amount}>"
