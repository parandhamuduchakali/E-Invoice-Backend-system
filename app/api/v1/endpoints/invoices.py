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
POST   /api/v1/invoices/{id}/einvoice/submit      File it with the IRP          (irn:record)
POST   /api/v1/invoices/{id}/einvoice/cancel      Cancel the IRN at the IRP     (irn:record)
POST   /api/v1/invoices/{id}/irn                  Record an IRP response by hand (irn:record)
GET    /api/v1/invoices/{id}/einvoice/filed       The INV-01 exactly as filed   (einvoice:generate)
GET    /api/v1/invoices/irp/status                Which IRP backend is in use   (einvoice:generate)
GET    /api/v1/invoices/irp/credentials           This workspace's own IRP login (seller_profile:write)
PUT    /api/v1/invoices/irp/credentials           Set it                        (seller_profile:write)
DELETE /api/v1/invoices/irp/credentials           Remove it                     (seller_profile:write)

``client`` users are pinned to their own client: every read is filtered to it.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, Query, status
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core import irp
from app.core.permissions import Permission, require, resolve_workspace_id, scoped_client_id
from app.database import get_db
from app.exceptions import NotFoundError, PermissionDeniedError
from app.models.audit import AuditAction
from app.models.user import User
from app.schemas.gst import (
    EInvoiceReadinessResponse,
    IrnCancelRequest,
    IrnRecordRequest,
    IrpCredentialsRequest,
    IrpCredentialsResponse,
    IrpStatusResponse,
)
from app.schemas.invoice import (
    DashboardStatsResponse,
    InvoiceCreateRequest,
    InvoiceResponse,
    InvoiceUpdateRequest,
    IrpSubmissionResponse,
    PaginatedInvoicesResponse,
)
from app.services import audit_service, invoice_service, irp_credential_service, irp_service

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
    invoice = await invoice_service.create_invoice(db, payload, ws)
    await audit_service.record(
        db,
        action=AuditAction.INVOICE_CREATED,
        entity_type="invoice",
        entity_id=invoice.id,
        summary=f"Created invoice {invoice.invoice_number} for client {invoice.client_id} ({invoice.total}).",
        actor=current_user,
        workspace_id=ws,
        changes=audit_service.context(
            invoice_number=invoice.invoice_number,
            client_id=invoice.client_id,
            total=str(invoice.total),
            status=invoice.status.value,
        ),
    )
    return invoice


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
    # Read the current state first: an audit trail that cannot say what the
    # value *was* answers half the question a reviewer is asking.
    before = await invoice_service.get_invoice(db, invoice_id, ws)
    after = await invoice_service.update_invoice(db, invoice_id, payload, ws)
    changes = audit_service.diff(before, after)
    if changes:
        await audit_service.record(
            db,
            action=AuditAction.INVOICE_UPDATED,
            entity_type="invoice",
            entity_id=invoice_id,
            summary=f"Updated invoice {after.invoice_number} ({', '.join(sorted(changes))}).",
            actor=current_user,
            workspace_id=ws,
            changes=changes,
        )
    return after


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
    doomed = await invoice_service.get_invoice(db, invoice_id, ws)
    await invoice_service.delete_invoice(db, invoice_id, ws)
    await audit_service.record(
        db,
        action=AuditAction.INVOICE_DELETED,
        entity_type="invoice",
        entity_id=invoice_id,
        summary=f"Deleted invoice {doomed.invoice_number} ({doomed.total}).",
        actor=current_user,
        workspace_id=ws,
        changes=audit_service.context(
            invoice_number=doomed.invoice_number,
            client_id=doomed.client_id,
            status=doomed.status.value,
            total=str(doomed.total),
        ),
    )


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
    payload = await invoice_service.get_einvoice_payload(db, invoice_id, ws)
    # Recorded because this is the point the invoice's data leaves the system
    # for the IRP: a later dispute over what was filed starts here.
    await audit_service.record(
        db,
        action=AuditAction.EINVOICE_GENERATED,
        entity_type="invoice",
        entity_id=invoice_id,
        summary=f"Generated the IRP payload for invoice {invoice_id}.",
        actor=current_user,
        workspace_id=ws,
        changes=audit_service.context(
            document_number=payload.get("DocDtls", {}).get("No"),
            buyer_gstin=payload.get("BuyerDtls", {}).get("Gstin"),
            total_invoice_value=payload.get("ValDtls", {}).get("TotInvVal"),
        ),
    )
    return payload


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
    invoice = await invoice_service.record_irn(db, invoice_id, payload, ws)
    await audit_service.record(
        db,
        action=AuditAction.IRN_RECORDED,
        entity_type="invoice",
        entity_id=invoice_id,
        summary=f"Recorded IRN for invoice {invoice.invoice_number} (ack {payload.ack_no}).",
        actor=current_user,
        workspace_id=ws,
        # The signed QR is a multi-kilobyte JWT and is already stored on the
        # invoice; the trail keeps the identifiers a reviewer searches by.
        changes=audit_service.context(
            irn=payload.irn,
            ack_no=payload.ack_no,
            ack_date=payload.ack_date,
            status=invoice.status.value,
        ),
    )
    return invoice


@router.get(
    "/irp/status",
    response_model=IrpStatusResponse,
    summary="Which Invoice Registration Portal this deployment files with",
)
async def irp_status(
    _: User = Depends(require(Permission.EINVOICE_GENERATE)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> IrpStatusResponse:
    """Report the IRP backend this workspace files through, so the UI can be honest.

    ``live: false`` means submissions are simulated in-process and nothing
    reaches the government — the UI is expected to say so rather than show a
    user an IRN that does not exist outside this database. A workspace with its
    own credentials is always live, through those.
    """
    settings = get_settings()
    own = await irp_credential_service.get(db, ws)
    if own is not None:
        return IrpStatusResponse(
            backend="nic",
            live=True,
            base_url=own.base_url,
            gstin=own.gstin,
            workspace_credentials=True,
            cancel_window_hours=irp.CANCEL_WINDOW_HOURS,
            cancel_reasons=irp.CANCEL_REASONS,
        )
    return IrpStatusResponse(
        backend=settings.irp_backend,
        live=settings.irp_is_live,
        base_url=settings.irp_base_url if settings.irp_is_live else "",
        gstin=settings.irp_gstin if settings.irp_is_live else "",
        cancel_window_hours=irp.CANCEL_WINDOW_HOURS,
        cancel_reasons=irp.CANCEL_REASONS,
    )


@router.get(
    "/irp/credentials",
    response_model=IrpCredentialsResponse,
    summary="This workspace's own IRP credentials (secrets masked)",
)
async def irp_credentials(
    _: User = Depends(require(Permission.SELLER_PROFILE_WRITE)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> IrpCredentialsResponse:
    """What is stored for this workspace; ``configured: false`` means it files
    through the deployment's ``IRP_*`` settings."""
    return irp_credential_service.to_response(await irp_credential_service.get(db, ws))


@router.put(
    "/irp/credentials",
    response_model=IrpCredentialsResponse,
    summary="Set this workspace's own IRP credentials",
)
async def set_irp_credentials(
    payload: IrpCredentialsRequest,
    current_user: User = Depends(require(Permission.SELLER_PROFILE_WRITE)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> IrpCredentialsResponse:
    """Store a portal login for this workspace, encrypted at rest.

    From here on this workspace files under its own GSTIN through these,
    regardless of the deployment's settings. The public key is parsed before
    anything is saved.

    Raises:
        422 Unprocessable Entity: Invalid GSTIN or unreadable public key.
    """
    row = await irp_credential_service.upsert(db, ws, payload, actor_id=current_user.id)
    await audit_service.record(
        db,
        action=AuditAction.IRP_CREDENTIALS_UPDATED,
        entity_type="irp",
        entity_id=ws,
        summary=f"Set the workspace's own IRP credentials for GSTIN {row.gstin} at {row.base_url}.",
        actor=current_user,
        workspace_id=ws,
        # The secrets themselves never reach the trail; context() strips them.
        changes=audit_service.context(base_url=row.base_url, client_id=row.client_id, username=row.username, gstin=row.gstin),
    )
    return irp_credential_service.to_response(row)


@router.delete(
    "/irp/credentials",
    status_code=status.HTTP_204_NO_CONTENT,
    response_model=None,
    response_class=Response,
    summary="Remove this workspace's own IRP credentials",
)
async def delete_irp_credentials(
    current_user: User = Depends(require(Permission.SELLER_PROFILE_WRITE)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Fall back to the deployment's ``IRP_*`` settings.

    Raises:
        404 Not Found: Nothing was configured for this workspace.
    """
    await irp_credential_service.remove(db, ws)
    await audit_service.record(
        db,
        action=AuditAction.IRP_CREDENTIALS_REMOVED,
        entity_type="irp",
        entity_id=ws,
        summary="Removed the workspace's own IRP credentials; it files through the deployment's settings.",
        actor=current_user,
        workspace_id=ws,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/{invoice_id}/einvoice/filed",
    response_model=dict[str, Any],
    summary="The INV-01 exactly as it was filed with the IRP",
)
async def filed_einvoice(
    invoice_id: int,
    current_user: User = Depends(require(Permission.EINVOICE_GENERATE)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """The frozen document, unlike ``/einvoice`` which rebuilds from live data.

    The invoice's fields are locked after registration, but the client and the
    seller profile it was built from are not; this is what actually left.

    Raises:
        404 Not Found: No such invoice, or it has not been registered.
    """
    invoice = await invoice_service.get_owned_invoice(db, invoice_id, ws)
    if not invoice.irp_payload:
        raise NotFoundError("Filed e-invoice for invoice", invoice_id)
    return invoice.irp_payload


@router.post(
    "/{invoice_id}/einvoice/submit",
    response_model=IrpSubmissionResponse,
    summary="File the invoice with the IRP and store the IRN it returns",
)
async def submit_einvoice(
    invoice_id: int,
    current_user: User = Depends(require(Permission.IRN_RECORD)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> IrpSubmissionResponse:
    """Build the INV-01, send it to the portal, and record the registration.

    The invoice is checked for readiness first, so a missing GSTIN comes back
    as a field list rather than a portal error code. On success the IRN,
    acknowledgement and signed QR are stored and the invoice's financial fields
    are locked; a draft becomes ``sent``.

    ``duplicate: true`` means the portal already held this document — the same
    invoice number, financial year and seller GSTIN produce the same IRN — and
    the existing registration was adopted. That is a success: the document is
    registered, and refusing it here would leave an invoice that is filed with
    the government and unrecordable in this system.

    Raises:
        403 Forbidden: Role without ``irn:record``.
        404 Not Found: No such invoice in this workspace.
        409 Conflict: The portal's IRN is already on another invoice.
        422 Unprocessable Entity: Not ready, already registered, or the portal
            refused the document (``IRP_REJECTED`` carries the portal's code).
        503 Service Unavailable: The portal could not be reached, or this
            deployment has no IRP credentials.
    """
    client, own_credentials = await irp.get_irp_client_for_workspace(db, ws)
    settings = get_settings()
    live = own_credentials or settings.irp_is_live

    try:
        invoice, duplicate = await irp_service.submit(db, invoice_id, ws, client)
    except irp.IrpError as exc:
        # The submission failed at the portal, so the request is about to roll
        # back — the failure has to be written through its own session or the
        # trail would show only the attempts that worked.
        await audit_service.record_detached(
            action=AuditAction.IRP_SUBMISSION_FAILED,
            entity_type="invoice",
            entity_id=invoice_id,
            summary=f"IRP submission failed for invoice {invoice_id}: {exc.message}",
            actor=current_user,
            workspace_id=ws,
            changes=audit_service.context(irp_backend=client.name, irp_code=exc.code),
        )
        raise

    await audit_service.record(
        db,
        action=AuditAction.IRP_SUBMITTED,
        entity_type="invoice",
        entity_id=invoice_id,
        summary=(
            f"Filed invoice {invoice.invoice_number} with the IRP ({client.name}); "
            f"IRN {invoice.irn}"
            + (" was already registered." if duplicate else ".")
        ),
        actor=current_user,
        workspace_id=ws,
        changes=audit_service.context(
            irn=invoice.irn,
            ack_no=invoice.ack_no,
            ack_date=invoice.ack_date,
            irp_backend=client.name,
            live=live,
            duplicate=duplicate,
            status=invoice.status.value,
        ),
    )
    return IrpSubmissionResponse(invoice=invoice, duplicate=duplicate, backend=client.name, live=live)


@router.post(
    "/{invoice_id}/einvoice/cancel",
    response_model=InvoiceResponse,
    summary="Cancel the invoice's IRN at the IRP",
)
async def cancel_einvoice(
    invoice_id: int,
    payload: IrnCancelRequest,
    current_user: User = Depends(require(Permission.IRN_RECORD)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> InvoiceResponse:
    """Cancel a registration at the portal and mark the invoice cancelled.

    The portal only allows this within 24 hours of registration; after that the
    correct instrument is a credit note, and this endpoint says so instead of
    forwarding a request it knows will be refused.

    Raises:
        403 Forbidden: Role without ``irn:record``.
        404 Not Found: No such invoice in this workspace.
        422 Unprocessable Entity: No IRN, already cancelled, past the window,
            or the portal refused the cancellation.
        503 Service Unavailable: The portal could not be reached.
    """
    client, _own = await irp.get_irp_client_for_workspace(db, ws)
    try:
        invoice = await irp_service.cancel(
            db, invoice_id, ws, client, reason_code=payload.reason_code, remarks=payload.remarks
        )
    except irp.IrpError as exc:
        await audit_service.record_detached(
            action=AuditAction.IRN_CANCELLATION_FAILED,
            entity_type="invoice",
            entity_id=invoice_id,
            summary=f"IRN cancellation failed for invoice {invoice_id}: {exc.message}",
            actor=current_user,
            workspace_id=ws,
            changes=audit_service.context(irp_backend=client.name, irp_code=exc.code),
        )
        raise

    await audit_service.record(
        db,
        action=AuditAction.IRN_CANCELLED,
        entity_type="invoice",
        entity_id=invoice_id,
        summary=(
            f"Cancelled IRN {invoice.irn} for invoice {invoice.invoice_number} "
            f"({irp.CANCEL_REASONS[payload.reason_code]})."
        ),
        actor=current_user,
        workspace_id=ws,
        changes=audit_service.context(
            irn=invoice.irn,
            reason=irp.CANCEL_REASONS[payload.reason_code],
            remarks=payload.remarks,
            irp_backend=client.name,
            status=invoice.status.value,
        ),
    )
    return invoice
