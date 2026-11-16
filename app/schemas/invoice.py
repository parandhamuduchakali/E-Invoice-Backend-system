"""Pydantic schemas for invoice and line-item CRUD operations.

Field docstrings reference the matching key in the GST e-invoice JSON schema
(INV-01) where one exists.
"""

from __future__ import annotations

from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal

from pydantic import BaseModel, Field, computed_field, field_validator, model_validator

from app.core import gst
from app.models.invoice import STATUS_TRANSITIONS, DocumentType, InvoiceStatus, SupplyType
from app.schemas.gst import DispatchDetails, ShipToDetails, optional_state_code

MAX_MONEY = 9_999_999_999_999.99  # Numeric(15, 2)
MAX_QUANTITY = 999_999_999_999.999  # Numeric(15, 3)

# ── Line Item Schemas ──────────────────────────────────────────────────────


class LineItemRequest(BaseModel):
    """A single line on a new or updated invoice.

    Attributes:
        description: ``PrdDesc`` — what was sold or provided (max 300 chars).
        hsn_code: ``HsnCd`` — 4–8 digit HSN/SAC code. Required for GST
            e-invoice submission but optional for drafts.
        is_service: ``IsServc`` — True for services, False for goods.
        unit: ``Unit`` — unit quantity code (e.g. ``NOS``, ``KGS``, ``OTH``).
        quantity: ``Qty`` — number of units (must be positive).
        unit_price: ``UnitPrice`` — price per unit (must be ≥ 0).
        discount: ``Discount`` — item-level discount (≥ 0, ≤ gross amount).
        gst_rate: ``GstRt`` — GST percentage for this item. When omitted the
            invoice-level ``tax_rate`` is used.
    """

    model_config = {"allow_inf_nan": False}

    description: str = Field(min_length=1, max_length=gst.MAX_ITEM_DESCRIPTION_LENGTH)
    hsn_code: str | None = None
    is_service: bool = False
    unit: str | None = Field(default=None, min_length=1, max_length=8)
    quantity: float = Field(gt=0, le=MAX_QUANTITY)
    unit_price: float = Field(ge=0, le=MAX_MONEY)
    discount: float = Field(default=0.0, ge=0, le=MAX_MONEY)
    gst_rate: float | None = Field(default=None, ge=0, le=100)

    @field_validator("hsn_code")
    @classmethod
    def _hsn(cls, v: str | None) -> str | None:
        if v is None or v.strip() == "":
            return None
        return gst.validate_hsn_code(v)

    @field_validator("unit")
    @classmethod
    def _unit_upper(cls, v: str | None) -> str | None:
        return v.strip().upper() if v else None

    @model_validator(mode="after")
    def _discount_within_amount(self) -> LineItemRequest:
        # Compare exactly what the service will persist, including half-up
        # rounding of unit price and quantity before calculating gross.
        quantity = Decimal(str(self.quantity)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
        price = Decimal(str(self.unit_price)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        discount = Decimal(str(self.discount)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        amount = (quantity * price).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if quantity <= 0:
            raise ValueError("Line item quantity must be at least 0.001 after rounding.")
        if discount > amount:
            raise ValueError("Line item discount cannot exceed quantity × unit_price.")
        return self


class LineItemResponse(BaseModel):
    """Serialised line item returned to API consumers.

    Attributes:
        id: Database primary key.
        description: Item description.
        hsn_code: HSN/SAC code (may be null on drafts).
        is_service: True for services.
        unit: Unit quantity code (may be null).
        quantity: Number of units.
        unit_price: Price per unit.
        amount: Gross amount (``TotAmt``) — quantity × unit_price.
        discount: Item-level discount.
        taxable_value: Assessable amount (``AssAmt``) — amount − discount.
        gst_rate: GST rate applied (resolved from the invoice when null).
        igst_amount: IGST on this item.
        cgst_amount: CGST on this item.
        sgst_amount: SGST on this item.
        total_amount: Item total including tax (``TotItemVal``).
    """

    model_config = {"from_attributes": True}

    id: int
    description: str
    hsn_code: str | None
    is_service: bool
    unit: str | None
    quantity: float
    unit_price: float
    amount: float
    discount: float
    taxable_value: float
    gst_rate: float | None
    igst_amount: float
    cgst_amount: float
    sgst_amount: float
    total_amount: float


# ── Invoice Schemas ────────────────────────────────────────────────────────


class _InvoiceGstFieldsMixin(BaseModel):
    """Validators shared by create and update payloads."""

    model_config = {"allow_inf_nan": False}

    @field_validator("place_of_supply", check_fields=False)
    @classmethod
    def _pos(cls, v: str | None) -> str | None:
        return optional_state_code(v)

    @field_validator("preceding_invoice_date", check_fields=False)
    @classmethod
    def _prec_date(cls, v: str | None) -> str | None:
        return gst.validate_iso_date(v, "preceding_invoice_date") if v else v


class InvoiceCreateRequest(_InvoiceGstFieldsMixin):
    """Payload for POST /api/v1/invoices.

    Attributes:
        client_id: Must reference an existing client owned by the caller.
        document_type: ``DocDtls.Typ`` — INV (default), CRN, or DBN.
        document_id: Stored upload (``/documents``) this invoice is created from.
        supply_type: ``TranDtls.SupTyp`` — B2B (default), B2C, SEZWP, …
        reverse_charge: ``TranDtls.RegRev``.
        igst_on_intra: ``TranDtls.IgstOnIntra`` — charge IGST even though
            seller and place of supply are in the same state.
        place_of_supply: ``BuyerDtls.Pos`` — 2-digit state code. Defaults to
            the client's place_of_supply, then the client's state_code.
        source_reference: Number printed on an imported/scanned invoice.
            Unique per owner — a second import of the same document is a 409.
        issue_date: ``DocDtls.Dt`` — ISO-8601 date the invoice was issued.
        due_date: ISO-8601 date payment is due (must be ≥ issue_date).
        preceding_invoice_number: ``PrecDocDtls.InvNo`` — required for
            credit and debit notes (CRN / DBN).
        preceding_invoice_date: ``PrecDocDtls.InvDt`` — ISO-8601 date.
        dispatch_from: Optional ``DispDtls`` block.
        ship_to: Optional ``ShipDtls`` block.
        tax_rate: Default GST rate (0–100) for items without ``gst_rate``.
        discount: ``ValDtls.Discount`` — invoice-level flat discount (≥ 0).
        notes: Optional free-form notes for the client.
        terms: Optional payment terms text.
        line_items: 1 to 1000 line items.
    """

    client_id: int = Field(gt=0)
    document_type: DocumentType = DocumentType.INV
    supply_type: SupplyType = SupplyType.B2B
    reverse_charge: bool = False
    igst_on_intra: bool = False
    place_of_supply: str | None = None
    source_reference: str | None = Field(default=None, min_length=1, max_length=64)
    document_id: int | None = Field(default=None, gt=0)
    issue_date: str
    due_date: str
    preceding_invoice_number: str | None = Field(
        default=None, min_length=1, max_length=gst.MAX_DOCUMENT_NUMBER_LENGTH
    )
    preceding_invoice_date: str | None = None
    dispatch_from: DispatchDetails | None = None
    ship_to: ShipToDetails | None = None
    tax_rate: float = Field(default=0.0, ge=0, le=100)
    discount: float = Field(default=0.0, ge=0, le=MAX_MONEY)
    notes: str | None = Field(default=None, max_length=2000)
    terms: str | None = Field(default=None, max_length=2000)
    line_items: list[LineItemRequest] = Field(min_length=1, max_length=gst.MAX_LINE_ITEMS)

    @field_validator("issue_date")
    @classmethod
    def validate_issue_date(cls, v: str) -> str:
        return gst.validate_iso_date(v, "issue_date")

    @field_validator("due_date")
    @classmethod
    def validate_due_date(cls, v: str) -> str:
        return gst.validate_iso_date(v, "due_date")

    @model_validator(mode="after")
    def _cross_field_rules(self) -> InvoiceCreateRequest:
        """Due date ordering and credit/debit-note prerequisites."""
        if self.due_date < self.issue_date:
            raise ValueError("due_date must be on or after issue_date.")
        if self.document_type in (DocumentType.CRN, DocumentType.DBN) and not (
            self.preceding_invoice_number and self.preceding_invoice_date
        ):
            raise ValueError(
                "preceding_invoice_number and preceding_invoice_date are required "
                "for credit notes (CRN) and debit notes (DBN)."
            )
        return self


class InvoiceUpdateRequest(_InvoiceGstFieldsMixin):
    """Payload for PATCH /api/v1/invoices/{id} — all fields optional.

    Note:
        Updating ``line_items`` replaces the entire set of existing items.
        Totals are always recomputed after an update.
    """

    status: InvoiceStatus | None = None
    document_type: DocumentType | None = None
    supply_type: SupplyType | None = None
    reverse_charge: bool | None = None
    igst_on_intra: bool | None = None
    place_of_supply: str | None = None
    source_reference: str | None = Field(default=None, max_length=64)
    due_date: str | None = None
    preceding_invoice_number: str | None = Field(
        default=None, min_length=1, max_length=gst.MAX_DOCUMENT_NUMBER_LENGTH
    )
    preceding_invoice_date: str | None = None
    dispatch_from: DispatchDetails | None = None
    ship_to: ShipToDetails | None = None
    tax_rate: float | None = Field(default=None, ge=0, le=100)
    discount: float | None = Field(default=None, ge=0, le=MAX_MONEY)
    notes: str | None = Field(default=None, max_length=2000)
    terms: str | None = Field(default=None, max_length=2000)
    line_items: list[LineItemRequest] | None = Field(
        default=None, min_length=1, max_length=gst.MAX_LINE_ITEMS
    )

    @field_validator("due_date")
    @classmethod
    def validate_due_date(cls, v: str | None) -> str | None:
        return gst.validate_iso_date(v, "due_date") if v is not None else v


class InvoiceResponse(BaseModel):
    """Full invoice representation returned to API consumers.

    Attributes:
        id: Database primary key.
        invoice_number: Human-readable invoice identifier (``DocDtls.No``).
        owner_id: ID of the owning user (seller).
        client_id: ID of the billed client (buyer).
        status: Current lifecycle state.
        document_type: INV / CRN / DBN.
        supply_type: B2B, B2C, SEZWP, SEZWOP, EXPWP, EXPWOP, DEXP.
        reverse_charge: Reverse-charge flag.
        igst_on_intra: IGST-on-intra-state flag.
        place_of_supply: Resolved 2-digit state code (may be null on drafts).
        issue_date: ISO-8601 issue date.
        due_date: ISO-8601 due date.
        preceding_invoice_number: For credit / debit notes.
        preceding_invoice_date: For credit / debit notes.
        dispatch_from: Optional dispatch block.
        ship_to: Optional ship-to block.
        subtotal: Sum of gross line amounts.
        tax_rate: Default GST rate.
        tax_amount: Total GST (IGST + CGST + SGST).
        igst_amount: Total IGST.
        cgst_amount: Total CGST.
        sgst_amount: Total SGST.
        discount: Invoice-level discount.
        total: Final payable amount.
        irn: Invoice Reference Number once registered with the IRP.
        ack_no: IRP acknowledgement number.
        ack_date: IRP acknowledgement timestamp.
        signed_qr_code: Signed QR code from the IRP.
        signed_invoice: Signed invoice JWT (only the live portal issues one).
        irp_backend: Which backend registered it — ``nic`` (filed with the
            government) or ``mock`` (simulated locally; not filed).
        irp_submitted_at: When the portal accepted the document.
        irn_cancelled_at: When the IRN was cancelled, if it was.
        irn_cancel_reason: Cancellation reason code (1-4).
        irn_cancel_remarks: Remark sent to the portal with the cancellation.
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
    document_type: DocumentType
    supply_type: SupplyType
    reverse_charge: bool
    igst_on_intra: bool
    place_of_supply: str | None
    source_reference: str | None
    document_id: int | None
    issue_date: str
    due_date: str
    preceding_invoice_number: str | None
    preceding_invoice_date: str | None
    dispatch_from: DispatchDetails | None
    ship_to: ShipToDetails | None
    subtotal: float
    tax_rate: float
    tax_amount: float
    igst_amount: float
    cgst_amount: float
    sgst_amount: float
    discount: float
    total: float
    irn: str | None
    ack_no: str | None
    ack_date: str | None
    signed_qr_code: str | None
    signed_invoice: str | None = None
    irp_backend: str | None = None
    irp_submitted_at: datetime | None = None
    irn_cancelled_at: datetime | None = None
    irn_cancel_reason: str | None = None
    irn_cancel_remarks: str | None = None
    notes: str | None
    terms: str | None
    created_at: datetime
    updated_at: datetime | None
    line_items: list[LineItemResponse]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def allowed_status_transitions(self) -> list[InvoiceStatus]:
        """Statuses this invoice may move to next (see ``STATUS_TRANSITIONS``)."""
        return sorted(STATUS_TRANSITIONS.get(self.status, set()), key=lambda s: s.value)


class InvoiceListItem(BaseModel):
    """Lightweight invoice representation used in list responses."""

    model_config = {"from_attributes": True}

    id: int
    invoice_number: str
    client_id: int
    status: InvoiceStatus
    document_type: DocumentType
    supply_type: SupplyType
    issue_date: str
    due_date: str
    total: float
    irn: str | None
    source_reference: str | None = None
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
        total_invoices: Invoice count for the current user (and client, if filtered).
        total_paid: Sum of totals for paid invoices.
        total_pending: Sum of totals for sent (unpaid) invoices.
        overdue_count: Count of invoices with OVERDUE status.
        client_id: The client filter that was applied, or null for all clients.
        by_status: Invoice count per status (``draft``, ``sent``, ``paid``,
            ``overdue``, ``cancelled``) — always all five keys.
        amount_by_status: Sum of invoice totals per status, same keys.
        total_amount: Sum of all invoice totals regardless of status.
    """

    total_invoices: int
    total_paid: float
    total_pending: float
    overdue_count: int
    client_id: int | None = None
    by_status: dict[str, int] = Field(default_factory=dict)
    amount_by_status: dict[str, float] = Field(default_factory=dict)
    total_amount: float = 0.0


class IrpSubmissionResponse(BaseModel):
    """Result of filing an invoice with the IRP.

    Attributes:
        invoice: The invoice, now carrying its IRN, acknowledgement and QR.
        duplicate: True when the portal already held this document and the
            existing registration was adopted rather than a new one created.
        backend: Which backend filed it — ``nic`` or ``mock``.
        live: False when ``backend`` is the simulator, i.e. nothing actually
            reached the government.
    """

    invoice: InvoiceResponse
    duplicate: bool
    backend: str
    live: bool
