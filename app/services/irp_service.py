"""Submitting invoices to the IRP and cancelling what was registered.

This is the layer between the HTTP endpoints and whichever
:class:`~app.core.irp.base.IrpClient` the deployment runs. It owns the rules
that are ours rather than the portal's:

* an invoice is checked for readiness *before* anything is sent, so an
  avoidable rejection costs no round trip and reads as a field list rather than
  a portal error code;
* the registration is persisted in one transaction, and a portal failure leaves
  the invoice exactly as it was;
* a document the portal already knows (``duplicate=True``) is recorded as a
  success, because it is one — the alternative is an invoice that is registered
  with the government and un-recordable here forever;
* cancellation is refused past the portal's 24-hour window before it is sent,
  with the answer a user needs (issue a credit note) rather than code ``2270``.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.irp import CANCEL_REASONS, CANCEL_WINDOW_HOURS, IrpClient, IrpRegistration
from app.exceptions import BusinessRuleError, ConflictError
from app.models.invoice import Invoice, InvoiceStatus
from app.schemas.invoice import InvoiceResponse
from app.services import einvoice_service, invoice_service

logger = logging.getLogger(__name__)

# The portal's acknowledgement timestamp format, e.g. "2026-09-07 10:15:00".
ACK_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _acknowledged_at(invoice: Invoice) -> datetime | None:
    """When the portal acknowledged this invoice, as an aware UTC datetime.

    Prefers our own ``irp_submitted_at`` and falls back to parsing the portal's
    ``ack_date`` — an invoice whose IRN was recorded manually through
    ``POST /invoices/{id}/irn`` has the latter and not the former.

    Returns:
        The timestamp, or None when neither is usable.
    """
    if invoice.irp_submitted_at is not None:
        stamp = invoice.irp_submitted_at
        return stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)
    if not invoice.ack_date:
        return None
    try:
        return datetime.strptime(invoice.ack_date.strip()[:19], ACK_DATE_FORMAT).replace(tzinfo=UTC)
    except ValueError:
        logger.warning("Invoice id=%d has an unparseable ack_date %r.", invoice.id, invoice.ack_date)
        return None


def _apply(invoice: Invoice, registration: IrpRegistration, backend: str) -> None:
    """Writes a registration onto the invoice."""
    invoice.irn = registration.irn
    invoice.ack_no = registration.ack_no
    invoice.ack_date = registration.ack_date
    invoice.signed_qr_code = registration.signed_qr_code
    invoice.signed_invoice = registration.signed_invoice
    invoice.irp_backend = backend
    invoice.irp_submitted_at = datetime.now(UTC)
    # A registered document has left the building: it is no longer a draft.
    if invoice.status == InvoiceStatus.DRAFT:
        invoice.status = InvoiceStatus.SENT


async def submit(
    db: AsyncSession, invoice_id: int, owner_id: int, client: IrpClient
) -> tuple[InvoiceResponse, bool]:
    """Builds the INV-01, files it with the IRP, and stores what came back.

    Args:
        db: Active database session.
        invoice_id: The invoice to register.
        owner_id: Workspace the invoice must belong to.
        client: The IRP client to file through.

    Returns:
        ``(invoice, duplicate)`` — ``duplicate`` is True when the portal already
        held this document and the existing registration was adopted.

    Raises:
        NotFoundError: No such invoice.
        PermissionDeniedError: The invoice belongs to another workspace.
        BusinessRuleError: Mandatory GST fields are missing, or the invoice is
            already registered or cancelled.
        IrpRejectedError: The portal refused the document (``422``).
        IrpUnavailableError: The portal could not be reached (``503``).
    """
    invoice = await invoice_service.get_owned_invoice(db, invoice_id, owner_id)

    if invoice.irn:
        raise BusinessRuleError(
            f"Invoice {invoice.invoice_number} is already registered as IRN {invoice.irn}."
        )
    if invoice.status == InvoiceStatus.CANCELLED:
        raise BusinessRuleError("A cancelled invoice cannot be registered with the IRP.")

    errors = einvoice_service.readiness_errors(invoice, invoice.owner, invoice.client)
    if errors:
        raise BusinessRuleError("Invoice is not ready for the IRP: " + " ".join(errors))

    payload = einvoice_service.build_einvoice_payload(invoice, invoice.owner, invoice.client)
    seller_gstin = invoice.owner.gstin or ""

    logger.info("Submitting invoice id=%d to the IRP (%s).", invoice_id, client.name)
    registration = await client.register(payload, seller_gstin=seller_gstin)

    _apply(invoice, registration, client.name)
    # Frozen now: the invoice's own fields are locked from here on, but the
    # client or seller profile it was built from can still change later.
    invoice.irp_payload = payload
    try:
        await db.flush()
    except IntegrityError:
        await db.rollback()
        # The IRN is unique across the table: the portal handed back an IRN some
        # other invoice already carries, which means two of our rows describe the
        # same document.
        raise ConflictError(
            f"The IRP returned IRN {registration.irn}, which is already recorded on another "
            "invoice. The same document appears to exist twice."
        )

    fresh = await invoice_service.reload_invoice(db, invoice.id)
    logger.info(
        "Invoice id=%d registered as IRN %s%s.",
        invoice_id,
        registration.irn,
        " (already registered at the portal)" if registration.duplicate else "",
    )
    return InvoiceResponse.model_validate(fresh), registration.duplicate


async def cancel(
    db: AsyncSession,
    invoice_id: int,
    owner_id: int,
    client: IrpClient,
    *,
    reason_code: str,
    remarks: str,
) -> InvoiceResponse:
    """Cancels a registered IRN at the portal and records the cancellation.

    Args:
        db: Active database session.
        invoice_id: The registered invoice.
        owner_id: Workspace the invoice must belong to.
        client: The IRP client that holds the registration.
        reason_code: One of :data:`app.core.irp.base.CANCEL_REASONS`.
        remarks: Free-text remark sent to the portal.

    Returns:
        The cancelled invoice.

    Raises:
        BusinessRuleError: Not registered, already cancelled, or past the
            portal's 24-hour window.
        IrpRejectedError / IrpUnavailableError: As :func:`submit`.
    """
    invoice = await invoice_service.get_owned_invoice(db, invoice_id, owner_id)

    if not invoice.irn:
        raise BusinessRuleError(
            f"Invoice {invoice.invoice_number} has no IRN, so there is nothing to cancel."
        )
    if invoice.irn_cancelled_at is not None:
        raise BusinessRuleError(f"IRN {invoice.irn} was already cancelled.")
    if reason_code not in CANCEL_REASONS:
        raise BusinessRuleError(
            f"'{reason_code}' is not a cancellation reason the portal accepts "
            f"({', '.join(f'{k} = {v}' for k, v in CANCEL_REASONS.items())})."
        )

    acknowledged = _acknowledged_at(invoice)
    if acknowledged is not None and datetime.now(UTC) - acknowledged > timedelta(hours=CANCEL_WINDOW_HOURS):
        raise BusinessRuleError(
            f"IRN {invoice.irn} was registered more than {CANCEL_WINDOW_HOURS} hours ago and can "
            "no longer be cancelled at the portal. Issue a credit note (document type CRN) "
            "against it instead."
        )

    logger.info("Cancelling IRN %s for invoice id=%d.", invoice.irn, invoice_id)
    result = await client.cancel(
        invoice.irn,
        reason_code=reason_code,
        remarks=remarks,
        seller_gstin=invoice.owner.gstin or "",
    )

    invoice.irn_cancelled_at = datetime.now(UTC)
    invoice.irn_cancel_reason = reason_code
    invoice.irn_cancel_remarks = remarks[:100]
    invoice.status = InvoiceStatus.CANCELLED
    await db.flush()

    fresh = await invoice_service.reload_invoice(db, invoice.id)
    logger.info("IRN %s cancelled at %s.", result.irn, result.cancel_date)
    return InvoiceResponse.model_validate(fresh)
