"""Invoice management service — CRUD operations and financial calculations.

All monetary rounding is performed here so the database always stores
two-decimal-place values.
"""

from __future__ import annotations

import logging
from datetime import date

from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.exceptions import BusinessRuleError, NotFoundError, PermissionDeniedError
from app.models.invoice import Invoice, InvoiceStatus, LineItem
from app.schemas.invoice import (
    DashboardStatsResponse,
    InvoiceCreateRequest,
    InvoiceResponse,
    InvoiceUpdateRequest,
    PaginatedInvoicesResponse,
)

logger = logging.getLogger(__name__)

_IMMUTABLE_STATUSES = {InvoiceStatus.PAID, InvoiceStatus.CANCELLED}


# ── Private helpers ────────────────────────────────────────────────────────


def _compute_totals(
    items: list,
    tax_rate: float,
    discount: float,
) -> tuple[float, float, float]:
    """Calculates subtotal, tax amount, and final total.

    Args:
        items: A list of objects with ``quantity`` and ``unit_price`` attributes.
        tax_rate: Tax percentage (0–100).
        discount: Flat discount to deduct from gross.

    Returns:
        A tuple of (subtotal, tax_amount, total) all rounded to 2 decimal places.
    """
    subtotal = round(sum(i.quantity * i.unit_price for i in items), 2)
    tax_amount = round(subtotal * tax_rate / 100, 2)
    total = round(subtotal + tax_amount - discount, 2)
    return subtotal, tax_amount, total


async def _generate_invoice_number(db: AsyncSession, owner_id: int) -> str:
    """Generates a sequential, human-readable invoice number.

    Format: ``INV-{YEAR}-{COUNT:04d}``  e.g. ``INV-2025-0042``.

    Args:
        db: Active database session.
        owner_id: ID of the owning user (sequence is per-user).

    Returns:
        A unique invoice number string.
    """
    result = await db.execute(
        select(func.count(Invoice.id)).where(Invoice.owner_id == owner_id)
    )
    count = (result.scalar_one() or 0) + 1
    return f"INV-{date.today().year}-{count:04d}"


async def _get_owned_invoice(
    db: AsyncSession, invoice_id: int, owner_id: int
) -> Invoice:
    """Fetches an invoice with its line items and verifies ownership.

    Args:
        db: Active database session.
        invoice_id: Primary key of the invoice.
        owner_id: ID of the requesting user.

    Returns:
        The :class:`~app.models.invoice.Invoice` ORM instance with line_items loaded.

    Raises:
        NotFoundError: When the invoice does not exist.
        PermissionDeniedError: When the invoice belongs to another user.
    """
    result = await db.execute(
        select(Invoice)
        .options(selectinload(Invoice.line_items))
        .where(Invoice.id == invoice_id)
    )
    invoice: Invoice | None = result.scalar_one_or_none()

    if invoice is None:
        raise NotFoundError("Invoice", invoice_id)
    if invoice.owner_id != owner_id:
        raise PermissionDeniedError("You do not have access to this invoice.")

    return invoice


# ── Public API ─────────────────────────────────────────────────────────────


async def create_invoice(
    db: AsyncSession,
    payload: InvoiceCreateRequest,
    owner_id: int,
) -> InvoiceResponse:
    """Persists a new invoice with its line items.

    Args:
        db: Active database session.
        payload: Validated invoice creation data.
        owner_id: ID of the user creating the invoice.

    Returns:
        The created invoice as an :class:`~app.schemas.invoice.InvoiceResponse`.

    Raises:
        IntegrityError: When the client_id does not reference a valid client.
    """
    logger.info("Creating invoice for user id=%d, client id=%d.", owner_id, payload.client_id)

    subtotal, tax_amount, total = _compute_totals(
        payload.line_items, payload.tax_rate, payload.discount
    )
    invoice_number = await _generate_invoice_number(db, owner_id)

    invoice = Invoice(
        invoice_number=invoice_number,
        owner_id=owner_id,
        client_id=payload.client_id,
        issue_date=payload.issue_date,
        due_date=payload.due_date,
        tax_rate=payload.tax_rate,
        tax_amount=tax_amount,
        discount=payload.discount,
        subtotal=subtotal,
        total=total,
        notes=payload.notes,
        terms=payload.terms,
    )
    db.add(invoice)

    try:
        await db.flush()  # Obtain the invoice PK before inserting line items.
    except IntegrityError:
        await db.rollback()
        logger.warning("Invoice creation failed — invalid client id=%d.", payload.client_id)
        raise BusinessRuleError(
            f"Client with id '{payload.client_id}' does not exist or does not belong to you."
        )

    for item in payload.line_items:
        db.add(LineItem(
            invoice_id=invoice.id,
            description=item.description,
            quantity=item.quantity,
            unit_price=item.unit_price,
            amount=round(item.quantity * item.unit_price, 2),
        ))

    await db.flush()

    # Re-fetch with line_items eagerly loaded.
    result = await db.execute(
        select(Invoice)
        .options(selectinload(Invoice.line_items))
        .where(Invoice.id == invoice.id)
    )
    fresh = result.scalar_one()
    logger.info("Invoice id=%d (%s) created.", fresh.id, fresh.invoice_number)
    return InvoiceResponse.model_validate(fresh)


async def list_invoices(
    db: AsyncSession,
    owner_id: int,
    page: int = 1,
    size: int = 10,
    status: str | None = None,
    search: str | None = None,
) -> PaginatedInvoicesResponse:
    """Returns a paginated, optionally filtered list of invoices.

    Args:
        db: Active database session.
        owner_id: ID of the requesting user.
        page: 1-based page number.
        size: Number of results per page (max 100).
        status: Optional status filter string.
        search: Optional search term matched against the invoice number.

    Returns:
        A :class:`~app.schemas.invoice.PaginatedInvoicesResponse`.
    """
    query = select(Invoice).where(Invoice.owner_id == owner_id)

    if status:
        query = query.where(Invoice.status == status)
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

    Args:
        db: Active database session.
        invoice_id: Primary key to look up.
        owner_id: ID of the requesting user.

    Returns:
        The invoice as an :class:`~app.schemas.invoice.InvoiceResponse`.

    Raises:
        NotFoundError: When the invoice does not exist.
        PermissionDeniedError: When the invoice belongs to another user.
    """
    invoice = await _get_owned_invoice(db, invoice_id, owner_id)
    return InvoiceResponse.model_validate(invoice)


async def update_invoice(
    db: AsyncSession,
    invoice_id: int,
    payload: InvoiceUpdateRequest,
    owner_id: int,
) -> InvoiceResponse:
    """Applies a partial update to an invoice.

    Updating ``line_items`` replaces the entire existing set.
    Paid or cancelled invoices cannot be modified.

    Args:
        db: Active database session.
        invoice_id: Primary key of the invoice to update.
        payload: Fields to update.
        owner_id: ID of the requesting user.

    Returns:
        The updated invoice as an :class:`~app.schemas.invoice.InvoiceResponse`.

    Raises:
        NotFoundError: When the invoice does not exist.
        PermissionDeniedError: When the invoice belongs to another user.
        BusinessRuleError: When the invoice status prevents modification.
    """
    invoice = await _get_owned_invoice(db, invoice_id, owner_id)

    if invoice.status in _IMMUTABLE_STATUSES:
        raise BusinessRuleError(
            f"Invoice '{invoice.invoice_number}' has status '{invoice.status}' "
            "and cannot be modified."
        )

    update_data = payload.model_dump(exclude_unset=True)

    if "line_items" in update_data:
        for li in list(invoice.line_items):
            await db.delete(li)
        await db.flush()

        new_items = payload.line_items or []
        for item in new_items:
            db.add(LineItem(
                invoice_id=invoice.id,
                description=item.description,
                quantity=item.quantity,
                unit_price=item.unit_price,
                amount=round(item.quantity * item.unit_price, 2),
            ))

        tax_rate = update_data.get("tax_rate", invoice.tax_rate)
        discount = update_data.get("discount", invoice.discount)
        subtotal, tax_amount, total = _compute_totals(new_items, tax_rate, discount)
        invoice.subtotal = subtotal
        invoice.tax_amount = tax_amount
        invoice.total = total
        del update_data["line_items"]

    for field, value in update_data.items():
        setattr(invoice, field, value)

    await db.flush()

    result = await db.execute(
        select(Invoice)
        .options(selectinload(Invoice.line_items))
        .where(Invoice.id == invoice.id)
    )
    fresh = result.scalar_one()
    logger.info("Invoice id=%d updated by user id=%d.", invoice_id, owner_id)
    return InvoiceResponse.model_validate(fresh)


async def delete_invoice(
    db: AsyncSession, invoice_id: int, owner_id: int
) -> None:
    """Deletes an invoice and its line items.

    Paid invoices cannot be deleted; cancel them first.

    Args:
        db: Active database session.
        invoice_id: Primary key of the invoice to delete.
        owner_id: ID of the requesting user.

    Raises:
        NotFoundError: When the invoice does not exist.
        PermissionDeniedError: When the invoice belongs to another user.
        BusinessRuleError: When trying to delete a paid invoice.
    """
    invoice = await _get_owned_invoice(db, invoice_id, owner_id)

    if invoice.status == InvoiceStatus.PAID:
        raise BusinessRuleError(
            "Paid invoices cannot be deleted. Cancel the invoice first."
        )

    await db.delete(invoice)
    await db.flush()
    logger.info("Invoice id=%d deleted by user id=%d.", invoice_id, owner_id)


async def get_dashboard_stats(
    db: AsyncSession, owner_id: int
) -> DashboardStatsResponse:
    """Returns aggregated invoice statistics for the dashboard.

    Args:
        db: Active database session.
        owner_id: ID of the requesting user.

    Returns:
        A :class:`~app.schemas.invoice.DashboardStatsResponse`.
    """
    try:
        total_q = await db.execute(
            select(func.count(Invoice.id)).where(Invoice.owner_id == owner_id)
        )
        paid_q = await db.execute(
            select(func.coalesce(func.sum(Invoice.total), 0.0)).where(
                Invoice.owner_id == owner_id, Invoice.status == InvoiceStatus.PAID
            )
        )
        pending_q = await db.execute(
            select(func.coalesce(func.sum(Invoice.total), 0.0)).where(
                Invoice.owner_id == owner_id, Invoice.status == InvoiceStatus.SENT
            )
        )
        overdue_q = await db.execute(
            select(func.count(Invoice.id)).where(
                Invoice.owner_id == owner_id, Invoice.status == InvoiceStatus.OVERDUE
            )
        )
    except Exception:
        logger.exception("Failed to compute dashboard stats for user id=%d.", owner_id)
        raise

    return DashboardStatsResponse(
        total_invoices=total_q.scalar_one(),
        total_paid=round(paid_q.scalar_one(), 2),
        total_pending=round(pending_q.scalar_one(), 2),
        overdue_count=overdue_q.scalar_one(),
    )
