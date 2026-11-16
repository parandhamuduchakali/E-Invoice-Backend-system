"""Invoice management service — CRUD operations and GST tax calculations.

All monetary rounding is performed here so the database always stores
two-decimal-place values.  Tax is computed per line item and split into
IGST (inter-state) or CGST + SGST (intra-state) based on the seller's state
and the place of supply.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

from sqlalchemy import event, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core import gst
from app.exceptions import (
    BadRequestError,
    BusinessRuleError,
    ConflictError,
    NotFoundError,
    PermissionDeniedError,
)
from app.models.audit import AuditAction
from app.models.client import Client
from app.models.invoice import STATUS_TRANSITIONS, DocumentType, Invoice, InvoiceStatus, LineItem
from app.models.user import User
from app.schemas.gst import EInvoiceReadinessResponse, IrnRecordRequest
from app.schemas.invoice import (
    DashboardStatsResponse,
    InvoiceCreateRequest,
    InvoiceResponse,
    InvoiceUpdateRequest,
    LineItemRequest,
    PaginatedInvoicesResponse,
)
from app.services import audit_service, einvoice_service

logger = logging.getLogger(__name__)

_ZERO = Decimal("0.00")
_HUNDRED = Decimal("100")
_MAX_MONEY = Decimal("9999999999999.99")

_IMMUTABLE_STATUSES = {InvoiceStatus.PAID, InvoiceStatus.CANCELLED}

# Fields that may still change after an IRN has been issued.
_POST_IRN_EDITABLE_FIELDS = {"status", "notes", "terms"}


# ── Tax computation ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ItemPricing:
    """Computed monetary values for one line item."""

    amount: Decimal
    taxable_value: Decimal
    gst_rate: float
    igst_amount: Decimal
    cgst_amount: Decimal
    sgst_amount: Decimal
    total_amount: Decimal


def to_money(value: Decimal | float | int | str) -> Decimal:
    """Converts an inbound number to an exact 2-decimal amount.

    Floats arrive from JSON, so they are routed through ``str`` first:
    ``Decimal(0.1)`` is 0.1000000000000000055511151231257827, while
    ``Decimal(str(0.1))`` is exactly ``0.1``.
    """
    return quantise(value if isinstance(value, Decimal) else Decimal(str(value)))


def quantise(value: Decimal, places: str = "0.01") -> Decimal:
    """Rounds to ``places`` half-up — the convention Indian invoices are cast in.

    Python's built-in :func:`round` is banker's rounding, which sends 0.005 to
    the *even* neighbour; a printed invoice and the frontend's live preview
    both round half away from zero, so the three would disagree by a paisa.
    """
    if not value.is_finite():
        raise BusinessRuleError("Invoice quantities and amounts must be finite numbers.")
    try:
        result = value.quantize(Decimal(places), rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise BusinessRuleError("An invoice amount exceeds the supported numeric range.") from exc
    if places == "0.01" and abs(result) > _MAX_MONEY:
        raise BusinessRuleError("An invoice amount exceeds the supported numeric range.")
    return result


def price_item(
    quantity: Decimal | float,
    unit_price: Decimal | float,
    discount: Decimal | float,
    gst_rate: float | None,
    default_rate: float,
    intra_state: bool,
) -> ItemPricing:
    """Computes gross, taxable, tax-split, and total values for one item.

    Args:
        quantity: Number of units.
        unit_price: Price per unit.
        discount: Item-level discount.
        gst_rate: Item GST rate, or None to use ``default_rate``.
        default_rate: Invoice-level default GST rate.
        intra_state: True to split tax into CGST + SGST, False for IGST.

    Returns:
        An :class:`ItemPricing` with all values as exact 2-decimal amounts.
    """
    rate = gst_rate if gst_rate is not None else default_rate
    qty = quantity if isinstance(quantity, Decimal) else Decimal(str(quantity))
    amount = quantise(qty * to_money(unit_price))
    taxable = amount - to_money(discount)
    if taxable < 0:
        raise BusinessRuleError("Line item discount cannot exceed the rounded gross amount.")
    tax = quantise(taxable * Decimal(str(rate)) / _HUNDRED)

    if intra_state:
        half = quantise(tax / 2)
        cgst, sgst, igst = half, tax - half, _ZERO
    else:
        cgst, sgst, igst = _ZERO, _ZERO, tax

    return ItemPricing(
        amount=amount,
        taxable_value=taxable,
        gst_rate=rate,
        igst_amount=igst,
        cgst_amount=cgst,
        sgst_amount=sgst,
        total_amount=taxable + tax,
    )


def _build_line_item(item: LineItemRequest) -> LineItem:
    """Creates an unpriced ORM line item from a request payload.

    Quantities and amounts arrive as JSON numbers and become exact decimals
    here, so no float ever reaches a monetary column.
    """
    return LineItem(
        description=item.description,
        hsn_code=item.hsn_code,
        is_service=item.is_service,
        unit=item.unit,
        quantity=quantise(Decimal(str(item.quantity)), "0.001"),
        unit_price=to_money(item.unit_price),
        discount=to_money(item.discount),
        gst_rate=item.gst_rate,
    )


def recompute_invoice(invoice: Invoice, seller: User, client: Client) -> None:
    """Recomputes every derived monetary value on an invoice in place.

    Resolves the place of supply, decides intra- vs inter-state, prices each
    line item, and aggregates the invoice totals.

    Args:
        invoice: Invoice with ``line_items`` loaded.
        seller: The owning user.
        client: The billed client.
    """
    place_of_supply = einvoice_service.resolve_place_of_supply(invoice, client)
    intra = einvoice_service.is_intra_state(invoice, seller, place_of_supply)

    subtotal = taxable_total = igst = cgst = sgst = _ZERO
    for item in invoice.line_items:
        pricing = price_item(
            item.quantity, item.unit_price, item.discount, item.gst_rate,
            invoice.tax_rate, intra,
        )
        item.amount = pricing.amount
        item.taxable_value = pricing.taxable_value
        item.igst_amount = pricing.igst_amount
        item.cgst_amount = pricing.cgst_amount
        item.sgst_amount = pricing.sgst_amount
        item.total_amount = pricing.total_amount

        subtotal += pricing.amount
        taxable_total += pricing.taxable_value
        igst += pricing.igst_amount
        cgst += pricing.cgst_amount
        sgst += pricing.sgst_amount

    invoice.place_of_supply = place_of_supply
    invoice.subtotal = quantise(subtotal)
    invoice.igst_amount = quantise(igst)
    invoice.cgst_amount = quantise(cgst)
    invoice.sgst_amount = quantise(sgst)
    invoice.tax_amount = quantise(igst + cgst + sgst)
    invoice.discount = to_money(invoice.discount)
    if invoice.discount > taxable_total + invoice.tax_amount:
        raise BusinessRuleError("Invoice discount cannot exceed the total including tax.")
    invoice.total = quantise(taxable_total + invoice.tax_amount - invoice.discount)


# ── Private helpers ────────────────────────────────────────────────────────


async def _generate_invoice_number(db: AsyncSession, owner_id: int) -> str:
    """Generates the next sequential invoice number for an owner.

    Format: ``INV-{YEAR}-{SEQ:04d}``  e.g. ``INV-2025-0042`` (13 chars, within
    the 16-character GST limit).  The sequence is per owner and per year and
    is derived from the highest existing number rather than a row count so
    that deleted invoices never cause a number to be reused.

    Ordering is by *length first*, then lexically.  Sorting the padded numbers
    as plain strings breaks once the sequence outgrows its padding: with
    ``INV-2025-10000`` on file, ``INV-2025-9999`` still sorts highest, so every
    later create would regenerate 10000 and collide forever.

    Args:
        db: Active database session.
        owner_id: ID of the owning user.

    Returns:
        The next invoice number string for this owner.
    """
    year = date.today().year
    prefix = f"INV-{year}-"

    result = await db.execute(
        select(Invoice.invoice_number)
        .where(Invoice.owner_id == owner_id, Invoice.invoice_number.like(f"{prefix}%"))
        .order_by(func.length(Invoice.invoice_number).desc(), Invoice.invoice_number.desc())
        .limit(1)
    )
    last_number: str | None = result.scalar_one_or_none()

    next_seq = 1
    if last_number:
        suffix = last_number[len(prefix):]
        if suffix.isdigit():
            next_seq = int(suffix) + 1

    return f"{prefix}{next_seq:04d}"


def parse_status(value: str) -> InvoiceStatus:
    """Resolves a ``?status=`` filter value, case-insensitively.

    Handing an unknown string straight to the query makes SQLAlchemy raise a
    ``LookupError`` while binding the parameter, which surfaces as a 500; a
    filter the caller mistyped is a bad request, not a server fault.

    Raises:
        BadRequestError: When the value is not an invoice status.
    """
    try:
        return InvoiceStatus(value.strip().lower())
    except ValueError as exc:
        allowed = ", ".join(s.value for s in InvoiceStatus)
        raise BadRequestError(f"'{value}' is not a valid status. Use one of: {allowed}.") from exc


def _normalise_source_reference(value: str | None) -> str | None:
    """Trims and upper-cases a source document number; blanks become None."""
    if value is None:
        return None
    cleaned = " ".join(value.split()).upper()
    return cleaned or None


async def _ensure_source_reference_unused(
    db: AsyncSession, owner_id: int, source_reference: str, exclude_invoice_id: int | None = None
) -> None:
    """Raises ConflictError when this owner already imported ``source_reference``.

    Duplicate detection is per owner: two different sellers may legitimately
    hold documents with the same number.
    """
    query = select(Invoice.id, Invoice.invoice_number).where(
        Invoice.owner_id == owner_id, Invoice.source_reference == source_reference
    )
    if exclude_invoice_id is not None:
        query = query.where(Invoice.id != exclude_invoice_id)
    existing = (await db.execute(query.limit(1))).first()
    if existing is not None:
        raise ConflictError(
            f"Document '{source_reference}' was already imported as invoice "
            f"'{existing.invoice_number}' (id {existing.id})."
        )


async def _get_owned_client(db: AsyncSession, client_id: int, owner_id: int) -> Client:
    """Fetches a client and verifies it belongs to the given owner.

    Raises:
        NotFoundError: When no such client exists.
        PermissionDeniedError: When the client belongs to another user.
    """
    result = await db.execute(select(Client).where(Client.id == client_id))
    client: Client | None = result.scalar_one_or_none()

    if client is None:
        raise NotFoundError("Client", client_id)
    if client.owner_id != owner_id:
        raise PermissionDeniedError("You do not have access to this client.")

    return client


async def _get_user(db: AsyncSession, user_id: int) -> User:
    """Fetches a user by primary key."""
    result = await db.execute(select(User).where(User.id == user_id))
    user: User | None = result.scalar_one_or_none()
    if user is None:
        raise NotFoundError("User", user_id)
    return user


async def get_owned_invoice(
    db: AsyncSession, invoice_id: int, owner_id: int
) -> Invoice:
    """Fetches an invoice with line items, owner, and client, and verifies ownership.

    Raises:
        NotFoundError: When the invoice does not exist.
        PermissionDeniedError: When the invoice belongs to another user.
    """
    result = await db.execute(
        select(Invoice)
        .options(
            selectinload(Invoice.line_items),
            selectinload(Invoice.owner),
            selectinload(Invoice.client),
        )
        .where(Invoice.id == invoice_id)
    )
    invoice: Invoice | None = result.scalar_one_or_none()

    if invoice is None:
        raise NotFoundError("Invoice", invoice_id)
    if invoice.owner_id != owner_id:
        raise PermissionDeniedError("You do not have access to this invoice.")

    return invoice


async def reload_invoice(db: AsyncSession, invoice_id: int) -> Invoice:
    """Re-reads an invoice with its line items after a flush."""
    result = await db.execute(
        select(Invoice)
        .options(selectinload(Invoice.line_items))
        .where(Invoice.id == invoice_id)
    )
    return result.scalar_one()


_overdue_swept: dict[int, str] = {}
"""owner id → the date its overdue sweep last ran (see :func:`refresh_overdue`)."""


def reset_overdue_cache() -> None:
    """Forgets which owners have been swept today (tests reuse owner ids)."""
    _overdue_swept.clear()


def _cache_committed_sweeps(session: Any) -> None:
    if not session.in_nested_transaction():
        _overdue_swept.update(session.info.pop("overdue_sweeps", {}))


def _discard_rolled_back_sweeps(session: Any) -> None:
    if not session.in_nested_transaction():
        session.info.pop("overdue_sweeps", None)


def _schedule_sweep_cache(db: AsyncSession, owner_id: int, today: str) -> None:
    # The UPDATE and its audit can still roll back later in the request. Only
    # publish the daily cache entry after the enclosing transaction commits.
    session = db.sync_session
    if not session.info.get("overdue_cache_hooks"):
        event.listen(session, "after_commit", _cache_committed_sweeps)
        event.listen(session, "after_rollback", _discard_rolled_back_sweeps)
        session.info["overdue_cache_hooks"] = True
    session.info.setdefault("overdue_sweeps", {})[owner_id] = today


async def refresh_overdue(db: AsyncSession, owner_id: int, force: bool = False) -> int:
    """Marks ``sent`` invoices whose due date has passed as ``overdue``.

    Called before listing and before computing dashboard stats so both views
    reflect today's state without a scheduler.  The result can only change
    when the date does, so the sweep runs at most once per owner per day and
    every other read stays a pure read — a GET that writes on every call
    cannot be served from a replica and serialises concurrent readers.

    In-process state: with several workers each runs the sweep once a day,
    which is harmless because the UPDATE is idempotent.  A scheduled job is
    still the better answer for a large deployment.

    Args:
        db: Active database session.
        owner_id: Workspace whose invoices to sweep.
        force: Run even if this owner was already swept today.

    Returns:
        The number of invoices moved to ``overdue``.
    """
    today = date.today().isoformat()
    if not force and (
        _overdue_swept.get(owner_id) == today
        or db.info.get("overdue_sweeps", {}).get(owner_id) == today
    ):
        return 0
    result = await db.execute(
        update(Invoice)
        .where(Invoice.owner_id == owner_id, Invoice.status == InvoiceStatus.SENT, Invoice.due_date < today)
        .values(status=InvoiceStatus.OVERDUE)
        .execution_options(synchronize_session="fetch")
    )
    changed = result.rowcount or 0
    if changed:
        logger.info("Marked %d invoice(s) overdue for owner id=%d.", changed, owner_id)
        # A status change nobody asked for is exactly the kind a reader of the
        # trail cannot reconstruct later. One row per sweep, not per invoice:
        # the sweep runs at most once a day per workspace.
        await audit_service.record(
            db,
            action=AuditAction.INVOICE_UPDATED,
            entity_type="invoice",
            summary=f"{changed} sent invoice(s) passed their due date and were marked overdue.",
            workspace_id=owner_id,
            actor_email="system",
            changes=audit_service.context(count=changed, on=today),
        )
    _schedule_sweep_cache(db, owner_id, today)
    return changed


# ── Public API ─────────────────────────────────────────────────────────────


async def create_invoice(
    db: AsyncSession,
    payload: InvoiceCreateRequest,
    owner_id: int,
) -> InvoiceResponse:
    """Persists a new invoice with its line items and computed GST values.

    Args:
        db: Active database session.
        payload: Validated invoice creation data.
        owner_id: ID of the user creating the invoice.

    Returns:
        The created invoice as an :class:`~app.schemas.invoice.InvoiceResponse`.

    Raises:
        NotFoundError: When the client does not exist.
        PermissionDeniedError: When the client belongs to another user.
        ConflictError: When a concurrent request claimed the same invoice number.
    """
    logger.info("Creating invoice for user id=%d, client id=%d.", owner_id, payload.client_id)

    client = await _get_owned_client(db, payload.client_id, owner_id)
    seller = await _get_user(db, owner_id)
    source_reference = _normalise_source_reference(payload.source_reference)
    if source_reference:
        await _ensure_source_reference_unused(db, owner_id, source_reference)
    invoice_number = await _generate_invoice_number(db, owner_id)

    invoice = Invoice(
        invoice_number=invoice_number,
        owner_id=owner_id,
        client_id=client.id,
        document_type=payload.document_type,
        supply_type=payload.supply_type,
        reverse_charge=payload.reverse_charge,
        igst_on_intra=payload.igst_on_intra,
        place_of_supply=payload.place_of_supply,
        source_reference=source_reference,
        document_id=payload.document_id,
        issue_date=payload.issue_date,
        due_date=payload.due_date,
        preceding_invoice_number=payload.preceding_invoice_number,
        preceding_invoice_date=payload.preceding_invoice_date,
        dispatch_from=payload.dispatch_from.model_dump() if payload.dispatch_from else None,
        ship_to=payload.ship_to.model_dump() if payload.ship_to else None,
        tax_rate=payload.tax_rate,
        discount=payload.discount,
        notes=payload.notes,
        terms=payload.terms,
        line_items=[_build_line_item(item) for item in payload.line_items],
    )
    recompute_invoice(invoice, seller, client)
    db.add(invoice)

    try:
        await db.flush()
    except IntegrityError as exc:
        await db.rollback()
        if "source_ref" in str(exc.orig).lower():
            raise ConflictError(
                f"An invoice imported from document '{source_reference}' already exists."
            ) from exc
        logger.warning(
            "Invoice creation failed for user id=%d — number '%s' already taken.",
            owner_id,
            invoice_number,
        )
        raise ConflictError(
            f"Invoice number '{invoice_number}' was just taken by another request. Please retry."
        ) from exc

    if payload.document_id is not None:
        from app.services import document_service  # local import: avoids a cycle

        await document_service.link_invoice(db, payload.document_id, owner_id, invoice)

    fresh = await reload_invoice(db, invoice.id)
    logger.info("Invoice id=%d (%s) created.", fresh.id, fresh.invoice_number)
    return InvoiceResponse.model_validate(fresh)


async def list_invoices(
    db: AsyncSession,
    owner_id: int,
    page: int = 1,
    size: int = 10,
    status: str | None = None,
    search: str | None = None,
    client_id: int | None = None,
) -> PaginatedInvoicesResponse:
    """Returns a paginated, optionally filtered list of invoices.

    Args:
        db: Active database session.
        owner_id: ID of the requesting user.
        page: 1-based page number.
        size: Number of results per page (max 100).
        status: Optional status filter string.
        search: Optional search term matched against the invoice number.
        client_id: Optional filter to one client's invoices (client-wise view).

    Returns:
        A :class:`~app.schemas.invoice.PaginatedInvoicesResponse`.
    """
    await refresh_overdue(db, owner_id)

    query = select(Invoice).where(Invoice.owner_id == owner_id)

    if status:
        query = query.where(Invoice.status == parse_status(status))
    if client_id is not None:
        query = query.where(Invoice.client_id == client_id)
    if search:
        query = query.where(
            or_(Invoice.invoice_number.ilike(f"%{search}%"))
        )

    try:
        count_result = await db.execute(
            select(func.count()).select_from(query.subquery())
        )
        total = count_result.scalar_one()

        paginated = query.order_by(Invoice.created_at.desc()).offset((page - 1) * size).limit(size)
        items_result = await db.execute(paginated)
        items = items_result.scalars().all()
    except Exception:
        logger.exception("Failed to list invoices for user id=%d.", owner_id)
        raise

    pages = max(1, (total + size - 1) // size)
    return PaginatedInvoicesResponse(items=items, total=total, page=page, size=size, pages=pages)


async def get_invoice(
    db: AsyncSession, invoice_id: int, owner_id: int
) -> InvoiceResponse:
    """Returns a single invoice by ID including its line items.

    Raises:
        NotFoundError: When the invoice does not exist.
        PermissionDeniedError: When the invoice belongs to another user.
    """
    invoice = await get_owned_invoice(db, invoice_id, owner_id)
    return InvoiceResponse.model_validate(invoice)


async def update_invoice(
    db: AsyncSession,
    invoice_id: int,
    payload: InvoiceUpdateRequest,
    owner_id: int,
) -> InvoiceResponse:
    """Applies a partial update to an invoice and recomputes all totals.

    Updating ``line_items`` replaces the entire existing set.  Paid or
    cancelled invoices cannot be modified.  Once an IRN has been recorded
    only ``status``, ``notes`` and ``terms`` may change.

    Raises:
        NotFoundError: When the invoice does not exist.
        PermissionDeniedError: When the invoice belongs to another user.
        BusinessRuleError: When the invoice status or IRN prevents modification.
    """
    invoice = await get_owned_invoice(db, invoice_id, owner_id)

    if invoice.status in _IMMUTABLE_STATUSES:
        raise BusinessRuleError(
            f"Invoice '{invoice.invoice_number}' has status '{invoice.status.value}' "
            "and cannot be modified."
        )

    update_data: dict[str, Any] = payload.model_dump(exclude_unset=True)

    # NOT NULL columns — an explicit ``null`` in the payload is ignored.
    for required in (
        "status", "document_type", "supply_type", "reverse_charge",
        "igst_on_intra", "due_date", "tax_rate", "discount",
    ):
        if required in update_data and update_data[required] is None:
            del update_data[required]

    new_status = update_data.get("status")
    if new_status is not None and new_status != invoice.status:
        allowed = STATUS_TRANSITIONS.get(invoice.status, set())
        if new_status not in allowed:
            raise BusinessRuleError(
                f"Invoice '{invoice.invoice_number}' cannot move from '{invoice.status.value}' to "
                f"'{new_status.value}'. Allowed: {', '.join(sorted(s.value for s in allowed)) or 'none'}."
            )
        # Cancelling here would only change our ledger: the IRN stays live at the
        # portal, the document remains legally issued, and the GST return built
        # from this data would disagree with the IRP's. Cancellation of a
        # registered document is the portal's decision, not ours.
        if (
            new_status == InvoiceStatus.CANCELLED
            and invoice.irn
            and invoice.irn_cancelled_at is None
        ):
            raise BusinessRuleError(
                f"Invoice '{invoice.invoice_number}' is registered with IRN '{invoice.irn}'. "
                "Cancel it at the portal first (POST /invoices/{id}/einvoice/cancel, within 24 "
                "hours of registration); the status follows automatically."
            )

    if invoice.irn:
        locked = set(update_data) - _POST_IRN_EDITABLE_FIELDS
        if locked:
            raise BusinessRuleError(
                f"Invoice '{invoice.invoice_number}' is registered with IRN "
                f"'{invoice.irn}'. Fields {sorted(locked)} cannot be changed; "
                "cancel it and issue a new document instead."
            )

    if "source_reference" in update_data:
        new_ref = _normalise_source_reference(update_data["source_reference"])
        update_data["source_reference"] = new_ref
        if new_ref and new_ref != invoice.source_reference:
            await _ensure_source_reference_unused(db, owner_id, new_ref, exclude_invoice_id=invoice.id)

    # The create payload validates these together; an update sees one field at a
    # time, so the rules have to be re-checked against the merged document —
    # otherwise a PATCH can produce a state the create endpoint would refuse:
    # a credit note with nothing to amend, or a due date before the issue date.
    merged_type = update_data.get("document_type", invoice.document_type)
    merged_issue = update_data.get("issue_date", invoice.issue_date)
    merged_due = update_data.get("due_date", invoice.due_date)
    if merged_due and merged_issue and merged_due < merged_issue:
        raise BusinessRuleError("The due date must be on or after the issue date.")
    if merged_type in (DocumentType.CRN, DocumentType.DBN):
        merged_ref = update_data.get("preceding_invoice_number", invoice.preceding_invoice_number)
        merged_ref_date = update_data.get("preceding_invoice_date", invoice.preceding_invoice_date)
        if not (merged_ref and merged_ref_date):
            raise BusinessRuleError(
                f"A {merged_type.value} needs the number and date of the invoice it amends."
            )

    replace_items = update_data.pop("line_items", None)

    if replace_items is not None and payload.line_items is not None:
        for existing in list(invoice.line_items):
            await db.delete(existing)
        await db.flush()
        invoice.line_items = [_build_line_item(item) for item in payload.line_items]

    for field, value in update_data.items():
        setattr(invoice, field, value)

    # An IRN-locked invoice only accepts status/notes/terms, none of which feed
    # the totals — and recomputing would silently restate a document already
    # filed with the IRP if the client's state code has changed since.
    if not invoice.irn:
        recompute_invoice(invoice, invoice.owner, invoice.client)
    await db.flush()

    # A newly sent invoice or a changed due date may become overdue on a date
    # whose earlier read was already cached.
    _overdue_swept.pop(owner_id, None)
    db.info.get("overdue_sweeps", {}).pop(owner_id, None)

    fresh = await reload_invoice(db, invoice.id)
    logger.info("Invoice id=%d updated by user id=%d.", invoice_id, owner_id)
    return InvoiceResponse.model_validate(fresh)


async def delete_invoice(
    db: AsyncSession, invoice_id: int, owner_id: int
) -> None:
    """Deletes an invoice and its line items.

    Paid invoices and IRP-registered invoices cannot be deleted; cancel them.

    Raises:
        NotFoundError: When the invoice does not exist.
        PermissionDeniedError: When the invoice belongs to another user.
        BusinessRuleError: When the invoice is paid or has an IRN.
    """
    invoice = await get_owned_invoice(db, invoice_id, owner_id)

    if invoice.status == InvoiceStatus.PAID:
        raise BusinessRuleError(
            "Paid invoices cannot be deleted. Cancel the invoice first."
        )
    if invoice.irn:
        raise BusinessRuleError(
            "Invoices registered with the IRP cannot be deleted. Cancel the invoice instead."
        )

    await db.delete(invoice)
    await db.flush()
    logger.info("Invoice id=%d deleted by user id=%d.", invoice_id, owner_id)


# ── GST e-invoice ──────────────────────────────────────────────────────────


async def check_einvoice_readiness(
    db: AsyncSession, invoice_id: int, owner_id: int
) -> EInvoiceReadinessResponse:
    """Reports whether an invoice has every mandatory field for IRP submission.

    Raises:
        NotFoundError: When the invoice does not exist.
        PermissionDeniedError: When the invoice belongs to another user.
    """
    invoice = await get_owned_invoice(db, invoice_id, owner_id)
    errors = einvoice_service.readiness_errors(invoice, invoice.owner, invoice.client)
    return EInvoiceReadinessResponse(ready=not errors, errors=errors)


async def get_einvoice_payload(
    db: AsyncSession, invoice_id: int, owner_id: int
) -> dict[str, Any]:
    """Builds the e-invoice schema v1.1 JSON for an invoice.

    Raises:
        NotFoundError: When the invoice does not exist.
        PermissionDeniedError: When the invoice belongs to another user.
        BusinessRuleError: When mandatory GST fields are missing.
    """
    invoice = await get_owned_invoice(db, invoice_id, owner_id)
    errors = einvoice_service.readiness_errors(invoice, invoice.owner, invoice.client)
    if errors:
        raise BusinessRuleError(
            "Invoice is not ready for e-invoice generation: " + " ".join(errors)
        )
    return einvoice_service.build_einvoice_payload(invoice, invoice.owner, invoice.client)


async def record_irn(
    db: AsyncSession,
    invoice_id: int,
    payload: IrnRecordRequest,
    owner_id: int,
) -> InvoiceResponse:
    """Stores the IRP's registration response (IRN, ack no/date, signed QR).

    Raises:
        NotFoundError: When the invoice does not exist.
        PermissionDeniedError: When the invoice belongs to another user.
        BusinessRuleError: When the invoice is not ready or already registered.
        ConflictError: When the IRN is already recorded on another invoice.
    """
    invoice = await get_owned_invoice(db, invoice_id, owner_id)

    errors = einvoice_service.readiness_errors(invoice, invoice.owner, invoice.client)
    if errors:
        raise BusinessRuleError("Cannot record IRN: " + " ".join(errors))

    # The IRN is a hash of the seller's GSTIN, the financial year, the document
    # type and its number, so it can be checked rather than trusted. Pasting the
    # one from the wrong browser tab would otherwise lock this invoice — no
    # edits, no deletion — under another document's identity.
    expected = gst.compute_irn(
        invoice.owner.gstin or "",
        gst.financial_year(invoice.issue_date),  # already an ISO string column
        invoice.document_type.value,
        invoice.invoice_number,
    )
    if payload.irn.lower() != expected.lower():
        raise BusinessRuleError(
            f"That IRN does not belong to invoice '{invoice.invoice_number}'. An IRN is derived from "
            "the seller GSTIN, financial year, document type and document number, and this one "
            "resolves to a different document. Check that you copied it from the right invoice."
        )

    invoice.irn = payload.irn
    invoice.ack_no = payload.ack_no
    invoice.ack_date = payload.ack_date
    invoice.signed_qr_code = payload.signed_qr_code
    # The document as it stood when the IRN was recorded — presumably what was
    # filed elsewhere. Frozen for the same reason the automatic path freezes it.
    invoice.irp_payload = einvoice_service.build_einvoice_payload(invoice, invoice.owner, invoice.client)
    invoice.irp_backend = invoice.irp_backend or "manual"
    if invoice.status == InvoiceStatus.DRAFT:
        invoice.status = InvoiceStatus.SENT

    try:
        await db.flush()
    except IntegrityError:
        await db.rollback()
        raise ConflictError(f"IRN '{payload.irn}' is already recorded on another invoice.")

    fresh = await reload_invoice(db, invoice.id)
    logger.info("Invoice id=%d registered with IRN %s.", invoice_id, payload.irn)
    return InvoiceResponse.model_validate(fresh)


async def get_dashboard_stats(
    db: AsyncSession, owner_id: int, client_id: int | None = None
) -> DashboardStatsResponse:
    """Returns aggregated invoice statistics for the dashboard.

    One grouped query gives the count and total per status; the response
    exposes both the legacy headline numbers and the full per-status
    breakdown so the dashboard can show pending / paid / overdue / cancelled
    counts that reconcile exactly with the invoice list.

    Args:
        db: Active database session.
        owner_id: ID of the requesting user (always applied — tenant boundary).
        client_id: Optional client filter for a client-wise dashboard.
    """
    await refresh_overdue(db, owner_id)

    query = (
        select(Invoice.status, func.count(Invoice.id), func.coalesce(func.sum(Invoice.total), _ZERO))
        .where(Invoice.owner_id == owner_id)
        .group_by(Invoice.status)
    )
    if client_id is not None:
        query = query.where(Invoice.client_id == client_id)

    try:
        rows = (await db.execute(query)).all()
    except Exception:
        logger.exception("Failed to compute dashboard stats for user id=%d.", owner_id)
        raise

    counts = {status.value: 0 for status in InvoiceStatus}
    totals = {status.value: 0.0 for status in InvoiceStatus}
    for status, count, amount in rows:
        key = status.value if isinstance(status, InvoiceStatus) else str(status).lower()
        counts[key] = int(count)
        totals[key] = round(float(amount), 2)

    return DashboardStatsResponse(
        total_invoices=sum(counts.values()),
        total_paid=totals["paid"],
        total_pending=totals["sent"],
        overdue_count=counts["overdue"],
        client_id=client_id,
        by_status=counts,
        amount_by_status=totals,
        total_amount=round(sum(totals.values()), 2),
    )
