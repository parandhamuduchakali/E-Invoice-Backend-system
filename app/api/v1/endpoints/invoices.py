"""Invoice CRUD, dashboard, and GST e-invoice endpoints (workspace-scoped, role-checked).

Routes
------
GET    /api/v1/invoices/stats                     Dashboard statistics        (dashboard:view)
GET    /api/v1/invoices/                          Paginated invoice list      (invoices:read)
POST   /api/v1/invoices/                          Create an invoice           (invoices:write)
GET    /api/v1/invoices/{id}                      Retrieve an invoice         (invoices:read)
PATCH  /api/v1/invoices/{id}                      Update an invoice           (invoices:write)
DELETE /api/v1/invoices/{id}                      Delete an invoice           (invoices:delete)
GET    /api/v1/invoices/{id}/einvoice/readiness   Check GST e-invoice readiness (einvoice:generate)
GET    /api/v1/invoices/{id}/einvoice             Build the IRP JSON payload  (einvoice:generate)
POST   /api/v1/invoices/{id}/irn                  Record the IRP response     (irn:record)

``client`` users are pinned to their own client: every read is filtered to it.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, Query, status
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.permissions import Permission, require, resolve_workspace_id, scoped_client_id
from app.database import get_db
from app.exceptions import PermissionDeniedError
from app.models.user import User
from app.schemas.gst import EInvoiceReadinessResponse, IrnRecordRequest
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


def _effective_client_filter(current_user: User, requested: int | None) -> int | None:
    """Client users are forced onto their own client; others may filter freely."""
    only = scoped_client_id(current_user)
    if only is None:
        return requested
    if requested is not None and requested != only:
        raise PermissionDeniedError("You do not have access to this client's invoices.")
    return only


@router.get("/stats", response_model=DashboardStatsResponse, summary="Get dashboard statistics")
async def get_stats(
    client_id: int | None = Query(default=None, ge=1, description="Only this client's invoices"),
    current_user: User = Depends(require(Permission.DASHBOARD_VIEW)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> DashboardStatsResponse:
    """Return aggregated invoice stats for the caller's workspace (optionally one client)."""
    return await invoice_service.get_dashboard_stats(
        db, ws, client_id=_effective_client_filter(current_user, client_id)
    )


@router.get("/", response_model=PaginatedInvoicesResponse, summary="List invoices (paginated)")
async def list_invoices(
    page: int = Query(default=1, ge=1, description="1-based page number"),
    size: int = Query(default=10, ge=1, le=100, description="Results per page"),
    status: str | None = Query(default=None, description="Filter by status"),
    search: str | None = Query(default=None, description="Search by invoice number"),
    client_id: int | None = Query(default=None, ge=1, description="Only invoices for this client"),
    current_user: User = Depends(require(Permission.INVOICES_READ)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> PaginatedInvoicesResponse:
    """Return a paginated, filterable list of the workspace's invoices."""
    return await invoice_service.list_invoices(
        db,
        ws,
        page=page,
        size=size,
        status=status,
        search=search,
        client_id=_effective_client_filter(current_user, client_id),
    )


@router.post("/", response_model=InvoiceResponse, status_code=status.HTTP_201_CREATED, summary="Create a new invoice")
async def create_invoice(
    payload: InvoiceCreateRequest,
    current_user: User = Depends(require(Permission.INVOICES_WRITE)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> InvoiceResponse:
    """Create an invoice with line items and computed GST values.

    Raises:
        403 Forbidden: Role without ``invoices:write``, or client in another workspace.
        404 Not Found: When the client does not exist.
        409 Conflict: Duplicate ``source_reference`` (same scanned document imported twice).
    """
    return await invoice_service.create_invoice(db, payload, ws)


@router.get("/{invoice_id}", response_model=InvoiceResponse, summary="Get an invoice by ID")
async def get_invoice(
    invoice_id: int,
    current_user: User = Depends(require(Permission.INVOICES_READ)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> InvoiceResponse:
    """Retrieve a single invoice including all line items.

    Raises:
        404 Not Found: When the invoice does not exist.
        403 Forbidden: Invoice in another workspace, or not addressed to the client user's client.
    """
    invoice = await invoice_service.get_invoice(db, invoice_id, ws)
    only = scoped_client_id(current_user)
    if only is not None and invoice.client_id != only:
        raise PermissionDeniedError("You do not have access to this invoice.")
    return invoice


@router.patch("/{invoice_id}", response_model=InvoiceResponse, summary="Update an invoice")
async def update_invoice(
    invoice_id: int,
    payload: InvoiceUpdateRequest,
    current_user: User = Depends(require(Permission.INVOICES_WRITE)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> InvoiceResponse:
    """Partially update an invoice; totals are recomputed.

    Raises:
        404 Not Found: When the invoice does not exist.
        403 Forbidden: Invoice in another workspace or role without ``invoices:write``.
        422 Unprocessable Entity: When the invoice status or IRN prevents editing.
    """
    return await invoice_service.update_invoice(db, invoice_id, payload, ws)


@router.delete(
    "/{invoice_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_model=None,
    response_class=Response,
    summary="Delete an invoice",
)
async def delete_invoice(
    invoice_id: int,
    current_user: User = Depends(require(Permission.INVOICES_DELETE)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> None:
    """Delete an invoice (manager / admin only). Paid or IRP-registered invoices cannot be deleted."""
    await invoice_service.delete_invoice(db, invoice_id, ws)


# ── GST e-invoice ──────────────────────────────────────────────────────────


@router.get(
    "/{invoice_id}/einvoice/readiness",
    response_model=EInvoiceReadinessResponse,
    summary="Check whether an invoice is ready for IRP submission",
)
async def einvoice_readiness(
    invoice_id: int,
    current_user: User = Depends(require(Permission.EINVOICE_GENERATE)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> EInvoiceReadinessResponse:
    """List missing or invalid mandatory GST fields for an invoice."""
    return await invoice_service.check_einvoice_readiness(db, invoice_id, ws)


@router.get(
    "/{invoice_id}/einvoice",
    response_model=dict[str, Any],
    summary="Generate the GST e-invoice (INV-01 v1.1) JSON",
)
async def einvoice_payload(
    invoice_id: int,
    current_user: User = Depends(require(Permission.EINVOICE_GENERATE)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Build the JSON document to submit to the Invoice Registration Portal.

    Raises:
        422 Unprocessable Entity: When mandatory GST fields are missing.
    """
    return await invoice_service.get_einvoice_payload(db, invoice_id, ws)


@router.post(
    "/{invoice_id}/irn",
    response_model=InvoiceResponse,
    summary="Record the IRP registration result (IRN, ack, signed QR)",
)
async def record_irn(
    invoice_id: int,
    payload: IrnRecordRequest,
    current_user: User = Depends(require(Permission.IRN_RECORD)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> InvoiceResponse:
    """Store the IRN and acknowledgement returned by the IRP (manager / admin only).

    After this call the invoice's financial fields are locked.

    Raises:
        409 Conflict: When the IRN already exists on another invoice.
        422 Unprocessable Entity: When the invoice is not ready or already registered.
    """
    return await invoice_service.record_irn(db, invoice_id, payload, ws)
