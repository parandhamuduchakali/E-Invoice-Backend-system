"""Invoice CRUD and dashboard endpoints.

Routes
------
GET    /api/v1/invoices/stats    Dashboard statistics.
GET    /api/v1/invoices/         Paginated invoice list.
POST   /api/v1/invoices/         Create an invoice.
GET    /api/v1/invoices/{id}     Retrieve an invoice.
PATCH  /api/v1/invoices/{id}     Update an invoice.
DELETE /api/v1/invoices/{id}     Delete an invoice.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Query, status
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_user
from app.database import get_db
from app.models.user import User
from app.schemas.invoice import (
    DashboardStatsResponse,
    InvoiceCreateRequest,
    InvoiceResponse,
    InvoiceUpdateRequest,
    PaginatedInvoicesResponse,
)
from app.services import invoice_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/invoices", tags=["Invoices"])


@router.get(
    "/stats",
    response_model=DashboardStatsResponse,
    summary="Get dashboard statistics",
)
async def get_stats(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> DashboardStatsResponse:
    """Return aggregated invoice stats for the authenticated user.

    Args:
        current_user: The authenticated user.
        db: Injected database session.

    Returns:
        Total, paid, pending, and overdue invoice summaries.
    """
    return await invoice_service.get_dashboard_stats(db, current_user.id)


@router.get(
    "/",
    response_model=PaginatedInvoicesResponse,
    summary="List invoices (paginated)",
)
async def list_invoices(
    page: int = Query(default=1, ge=1, description="1-based page number"),
    size: int = Query(default=10, ge=1, le=100, description="Results per page"),
    status: str | None = Query(default=None, description="Filter by status"),
    search: str | None = Query(default=None, description="Search by invoice number"),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> PaginatedInvoicesResponse:
    """Return a paginated, filterable list of invoices.

    Args:
        page: Page number (starting at 1).
        size: Number of results per page.
        status: Optional status filter (draft, sent, paid, overdue, cancelled).
        search: Optional text search applied to the invoice number.
        current_user: The authenticated user.
        db: Injected database session.

    Returns:
        Paginated invoice summaries.
    """
    return await invoice_service.list_invoices(
        db, current_user.id, page=page, size=size, status=status, search=search
    )


@router.post(
    "/",
    response_model=InvoiceResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new invoice",
)
async def create_invoice(
    payload: InvoiceCreateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> InvoiceResponse:
    """Create a new invoice with line items.

    Args:
        payload: Invoice creation data.
        current_user: The authenticated user.
        db: Injected database session.

    Returns:
        The created invoice with calculated totals.

    Raises:
        422 Unprocessable Entity: When the client_id is invalid.
    """
    return await invoice_service.create_invoice(db, payload, current_user.id)


@router.get(
    "/{invoice_id}",
    response_model=InvoiceResponse,
    summary="Get an invoice by ID",
)
async def get_invoice(
    invoice_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> InvoiceResponse:
    """Retrieve a single invoice including all line items.

    Args:
        invoice_id: The invoice's database ID.
        current_user: The authenticated user.
        db: Injected database session.

    Returns:
        The full invoice.

    Raises:
        404 Not Found: When the invoice does not exist.
        403 Forbidden: When the invoice belongs to another user.
    """
    return await invoice_service.get_invoice(db, invoice_id, current_user.id)


@router.patch(
    "/{invoice_id}",
    response_model=InvoiceResponse,
    summary="Update an invoice",
)
async def update_invoice(
    invoice_id: int,
    payload: InvoiceUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> InvoiceResponse:
    """Partially update an invoice.

    Providing ``line_items`` replaces the entire existing item set.
    Paid and cancelled invoices are immutable.

    Args:
        invoice_id: The invoice's database ID.
        payload: Fields to update (all optional).
        current_user: The authenticated user.
        db: Injected database session.

    Returns:
        The updated invoice.

    Raises:
        404 Not Found: When the invoice does not exist.
        403 Forbidden: When the invoice belongs to another user.
        422 Unprocessable Entity: When the invoice status prevents editing.
    """
    return await invoice_service.update_invoice(db, invoice_id, payload, current_user.id)


@router.delete(
    "/{invoice_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_model=None,
    response_class=Response,
    summary="Delete an invoice",
)
async def delete_invoice(
    invoice_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    """Delete an invoice.

    Paid invoices cannot be deleted — cancel them first.

    Args:
        invoice_id: The invoice's database ID.
        current_user: The authenticated user.
        db: Injected database session.

    Raises:
        404 Not Found: When the invoice does not exist.
        403 Forbidden: When the invoice belongs to another user.
        422 Unprocessable Entity: When the invoice is paid.
    """
    await invoice_service.delete_invoice(db, invoice_id, current_user.id)
