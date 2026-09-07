"""ORM models for invoices and their constituent line items.

Field names in the docstrings reference the corresponding key in the GST
e-invoice JSON schema (INV-01) where one exists, e.g. ``SupTyp``.
"""

from __future__ import annotations

import enum
from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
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


STATUS_TRANSITIONS: dict[InvoiceStatus, set[InvoiceStatus]] = {
    InvoiceStatus.DRAFT: {InvoiceStatus.SENT, InvoiceStatus.CANCELLED},
    InvoiceStatus.SENT: {InvoiceStatus.PAID, InvoiceStatus.OVERDUE, InvoiceStatus.CANCELLED},
    InvoiceStatus.OVERDUE: {InvoiceStatus.PAID, InvoiceStatus.CANCELLED},
    InvoiceStatus.PAID: set(),
    InvoiceStatus.CANCELLED: set(),
}
"""Allowed invoice status transitions: draft → sent → paid, sent/overdue → paid,
anything open → cancelled. ``paid`` and ``cancelled`` are terminal."""


class DocumentType(str, enum.Enum):
    """GST document type (``DocDtls.Typ``).

    Attributes:
        INV: Tax invoice.
        CRN: Credit note.
        DBN: Debit note.
    """

    INV = "INV"
    CRN = "CRN"
    DBN = "DBN"


class SupplyType(str, enum.Enum):
    """GST supply type (``TranDtls.SupTyp``).

    Attributes:
        B2B: Business to business.
        B2C: Business to consumer.
        SEZWP: Supply to SEZ with payment of tax.
        SEZWOP: Supply to SEZ without payment of tax.
        EXPWP: Export with payment of tax.
        EXPWOP: Export without payment of tax.
        DEXP: Deemed export.
    """

    B2B = "B2B"
    B2C = "B2C"
    SEZWP = "SEZWP"
    SEZWOP = "SEZWOP"
    EXPWP = "EXPWP"
    EXPWOP = "EXPWOP"
    DEXP = "DEXP"


EXPORT_SUPPLY_TYPES = {SupplyType.EXPWP, SupplyType.EXPWOP}
"""Supply types where the recipient is outside India."""


class Invoice(Base):
    """A single invoice document owned by a user and addressed to a client.

    Monetary values are exact decimals (``Numeric(15, 2)``) in INR, never
    binary floats: an invoice total that is filed with the IRP has to be
    the number that was computed, not the nearest representable double.

    Attributes:
        id: Auto-incremented primary key.
        invoice_number: Human-readable identifier, unique per owner
            (e.g. ``INV-2025-0001``). Maps to ``DocDtls.No`` (max 16 chars).
        owner_id: Foreign key to the issuing user (the GST supplier).
        client_id: Foreign key to the billing recipient (the GST buyer).
        status: Current lifecycle state.
        document_type: ``DocDtls.Typ`` — INV, CRN, or DBN.
        supply_type: ``TranDtls.SupTyp``.
        reverse_charge: ``TranDtls.RegRev`` — tax payable under reverse charge.
        igst_on_intra: ``TranDtls.IgstOnIntra`` — IGST charged on an
            intra-state supply.
        place_of_supply: ``BuyerDtls.Pos`` — 2-digit state code. Resolved
            from the client when not supplied.
        source_reference: Document number printed on an imported (scanned)
            invoice; unique per owner to block duplicate imports.
        issue_date: ISO-8601 date string (``YYYY-MM-DD``) — ``DocDtls.Dt``.
        due_date: ISO-8601 date string (``YYYY-MM-DD``) payment is due.
        preceding_invoice_number: ``PrecDocDtls.InvNo`` — required for
            credit and debit notes.
        preceding_invoice_date: ``PrecDocDtls.InvDt`` (``YYYY-MM-DD``).
        dispatch_from: Optional ``DispDtls`` block stored as JSON.
        ship_to: Optional ``ShipDtls`` block stored as JSON.
        subtotal: Sum of gross line amounts (quantity × unit price).
        tax_rate: Default GST rate applied to items without their own rate.
        tax_amount: Total GST (IGST + CGST + SGST).
        igst_amount: ``ValDtls.IgstVal``.
        cgst_amount: ``ValDtls.CgstVal``.
        sgst_amount: ``ValDtls.SgstVal``.
        discount: Invoice-level flat discount — ``ValDtls.Discount``.
        total: Final payable amount — ``ValDtls.TotInvVal``.
        irn: Invoice Reference Number returned by the IRP (64 chars).
        ack_no: IRP acknowledgement number.
        ack_date: IRP acknowledgement timestamp as returned by the portal.
        signed_qr_code: Signed QR code payload returned by the IRP.
        signed_invoice: Signed invoice JWT from the IRP (live backend only).
        irp_backend: Which backend registered it — ``nic`` or ``mock``.
        irp_submitted_at: When the document was accepted by the portal.
        irn_cancelled_at: When the IRN was cancelled, if it was.
        irn_cancel_reason: Cancellation reason code (1-4).
        irn_cancel_remarks: Free-text cancellation remark sent to the portal.
        irp_payload: The INV-01 document as filed, frozen at registration.
        notes: Free-form notes visible to the client.
        terms: Payment terms and conditions.
        created_at: UTC timestamp of record creation.
        updated_at: UTC timestamp of last modification.
    """

    __tablename__ = "invoices"
    __table_args__ = (
        # Invoice numbers are sequential per owner, so uniqueness is scoped to
        # the owner rather than global.
        UniqueConstraint("owner_id", "invoice_number", name="uq_invoices_owner_number"),
        UniqueConstraint("owner_id", "source_reference", name="uq_invoices_owner_source_ref"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    invoice_number: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    owner_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    client_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("clients.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    status: Mapped[InvoiceStatus] = mapped_column(
        Enum(InvoiceStatus), default=InvoiceStatus.DRAFT, nullable=False
    )

    # ── GST transaction details ─────────────────────────────────────────
    document_type: Mapped[DocumentType] = mapped_column(
        Enum(DocumentType), default=DocumentType.INV, nullable=False
    )
    supply_type: Mapped[SupplyType] = mapped_column(
        Enum(SupplyType), default=SupplyType.B2B, nullable=False
    )
    reverse_charge: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    igst_on_intra: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    place_of_supply: Mapped[str | None] = mapped_column(String(2), nullable=True)

    # ── Document details ────────────────────────────────────────────────
    # For invoices imported from a scanned / uploaded document: the number
    # printed on that source document. Unique per owner so the same paper
    # invoice cannot be imported twice.
    source_reference: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    # Stored upload this invoice was created from (see app/models/document.py).
    document_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    issue_date: Mapped[str] = mapped_column(String(10), nullable=False)
    due_date: Mapped[str] = mapped_column(String(10), nullable=False)
    preceding_invoice_number: Mapped[str | None] = mapped_column(String(16), nullable=True)
    preceding_invoice_date: Mapped[str | None] = mapped_column(String(10), nullable=True)

    # ── Optional party blocks ───────────────────────────────────────────
    dispatch_from: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    ship_to: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    # ── Values ──────────────────────────────────────────────────────────
    subtotal: Mapped[Decimal] = mapped_column(Numeric(15, 2), default=Decimal("0.00"), nullable=False)
    tax_rate: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    tax_amount: Mapped[Decimal] = mapped_column(Numeric(15, 2), default=Decimal("0.00"), nullable=False)
    igst_amount: Mapped[Decimal] = mapped_column(Numeric(15, 2), default=Decimal("0.00"), nullable=False)
    cgst_amount: Mapped[Decimal] = mapped_column(Numeric(15, 2), default=Decimal("0.00"), nullable=False)
    sgst_amount: Mapped[Decimal] = mapped_column(Numeric(15, 2), default=Decimal("0.00"), nullable=False)
    discount: Mapped[Decimal] = mapped_column(Numeric(15, 2), default=Decimal("0.00"), nullable=False)
    total: Mapped[Decimal] = mapped_column(Numeric(15, 2), default=Decimal("0.00"), nullable=False)

    # ── IRP registration result ─────────────────────────────────────────
    irn: Mapped[str | None] = mapped_column(String(64), unique=True, nullable=True)
    ack_no: Mapped[str | None] = mapped_column(String(50), nullable=True)
    ack_date: Mapped[str | None] = mapped_column(String(30), nullable=True)
    signed_qr_code: Mapped[str | None] = mapped_column(Text, nullable=True)
    # The signed invoice JWT. Only the live portal produces a real one, so this
    # stays null for anything the mock backend registered.
    signed_invoice: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Which backend filed it, so a row registered against the mock is never
    # mistaken for one the government has seen.
    irp_backend: Mapped[str | None] = mapped_column(String(10), nullable=True)
    irp_submitted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    irn_cancelled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    irn_cancel_reason: Mapped[str | None] = mapped_column(String(1), nullable=True)
    irn_cancel_remarks: Mapped[str | None] = mapped_column(String(100), nullable=True)
    # The INV-01 exactly as it was sent to (or recorded against) the portal.
    # The invoice's fields are locked after registration, but a client or
    # seller profile can still be edited later; this is what was actually filed.
    irp_payload: Mapped[dict | None] = mapped_column(JSON, nullable=True)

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
        "LineItem",
        back_populates="invoice",
        cascade="all, delete-orphan",
        order_by="LineItem.id",
    )

    def __repr__(self) -> str:
        return f"<Invoice id={self.id} number={self.invoice_number!r} status={self.status}>"


class LineItem(Base):
    """A single billable item on an invoice (``ItemList[]`` in the schema).

    Attributes:
        id: Auto-incremented primary key.
        invoice_id: Foreign key to the parent invoice.
        description: ``PrdDesc`` — max 300 characters.
        hsn_code: ``HsnCd`` — HSN (goods) or SAC (services) code, 4–8 digits.
        is_service: ``IsServc`` — True for services, False for goods.
        unit: ``Unit`` — unit quantity code such as ``NOS`` or ``KGS``.
        quantity: ``Qty`` — number of units (supports fractional quantities).
        unit_price: ``UnitPrice`` — price per unit.
        amount: ``TotAmt`` — gross amount, ``quantity × unit_price``.
        discount: ``Discount`` — item-level discount.
        taxable_value: ``AssAmt`` — ``amount − discount``.
        gst_rate: ``GstRt`` — GST percentage; falls back to the invoice's
            ``tax_rate`` when null.
        igst_amount: ``IgstAmt`` — inter-state tax.
        cgst_amount: ``CgstAmt`` — central share of intra-state tax.
        sgst_amount: ``SgstAmt`` — state share of intra-state tax.
        total_amount: ``TotItemVal`` — ``taxable_value + all taxes``.
    """

    __tablename__ = "line_items"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    invoice_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("invoices.id", ondelete="CASCADE"), nullable=False, index=True
    )
    description: Mapped[str] = mapped_column(String(300), nullable=False)
    hsn_code: Mapped[str | None] = mapped_column(String(8), nullable=True)
    is_service: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    unit: Mapped[str | None] = mapped_column(String(8), nullable=True)
    quantity: Mapped[Decimal] = mapped_column(Numeric(15, 3), default=Decimal("1.000"), nullable=False)
    unit_price: Mapped[Decimal] = mapped_column(Numeric(15, 2), default=Decimal("0.00"), nullable=False)
    amount: Mapped[Decimal] = mapped_column(Numeric(15, 2), default=Decimal("0.00"), nullable=False)
    discount: Mapped[Decimal] = mapped_column(Numeric(15, 2), default=Decimal("0.00"), nullable=False)
    taxable_value: Mapped[Decimal] = mapped_column(Numeric(15, 2), default=Decimal("0.00"), nullable=False)
    gst_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    igst_amount: Mapped[Decimal] = mapped_column(Numeric(15, 2), default=Decimal("0.00"), nullable=False)
    cgst_amount: Mapped[Decimal] = mapped_column(Numeric(15, 2), default=Decimal("0.00"), nullable=False)
    sgst_amount: Mapped[Decimal] = mapped_column(Numeric(15, 2), default=Decimal("0.00"), nullable=False)
    total_amount: Mapped[Decimal] = mapped_column(Numeric(15, 2), default=Decimal("0.00"), nullable=False)

    invoice: Mapped[Invoice] = relationship("Invoice", back_populates="line_items")

    def __repr__(self) -> str:
        return f"<LineItem id={self.id} description={self.description!r} amount={self.amount}>"
