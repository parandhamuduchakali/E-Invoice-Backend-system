"""An in-process stand-in for the Invoice Registration Portal.

This is the default backend, and it exists so that the whole submission path —
build the INV-01, send it, store the IRN and signed QR, cancel it, refuse to
edit a registered invoice — runs and is tested without a GSP account. It is a
simulator, not a stub: it applies the portal's own rules where they are
observable.

* the IRN it returns is the real one. The IRP does not invent an IRN; it is the
  SHA-256 of supplier GSTIN + financial year + document type + document number
  (:func:`app.core.gst.compute_irn`), so a document registered here carries the
  same IRN the live portal would give it;
* re-registering a document answers with the existing registration and
  ``duplicate=True``, the way the portal's ``2150`` does;
* cancelling outside the 24-hour window is refused;
* the mandatory-field checks that the portal performs are refused as
  :class:`~app.core.irp.base.IrpRejectedError`, so error handling upstream is
  exercised rather than assumed.

What it cannot do is sign anything. ``signed_invoice`` and ``signed_qr_code``
are clearly-marked unsigned stand-ins: they carry the right fields in the right
shape, but no NIC signature, and printing one on a real invoice would be
worthless. Nothing here is a substitute for testing against the sandbox before
going live.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from app.core import gst
from app.core.irp.base import (
    CANCEL_REASONS,
    CANCEL_WINDOW_HOURS,
    IrpCancellation,
    IrpRegistration,
    IrpRejectedError,
)

logger = logging.getLogger(__name__)

ACK_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


class MockIrpClient:
    """A local IRP that registers, looks up and cancels documents in memory.

    State lives in the process, so a restart forgets every registration. That
    is deliberate — the durable record is the ``invoices`` table, and a mock
    that pretended to be durable would hide the fact that it is not the portal.
    """

    name = "mock"

    def __init__(self) -> None:
        self._registrations: dict[str, dict[str, Any]] = {}
        self._lock = asyncio.Lock()
        self._sequence = 0

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _require(payload: dict[str, Any], path: str) -> Any:
        """Reads a mandatory field, refusing the document the way the IRP would."""
        current: Any = payload
        for part in path.split("."):
            if not isinstance(current, dict) or current.get(part) in (None, ""):
                raise IrpRejectedError(f"Mandatory field '{path}' is missing.", code="2172")
            current = current[part]
        return current

    def _next_ack_no(self) -> str:
        """Acknowledgement numbers are sequential at the portal; mimic that."""
        self._sequence += 1
        return f"11201{self._sequence:07d}"

    @staticmethod
    def _fake_signature(kind: str, body: dict[str, Any]) -> str:
        """A base64 blob shaped like the portal's, and labelled as unsigned.

        Anything reading this must be able to tell it apart from a real NIC
        signature, so the marker is inside the payload rather than only in a
        comment here.
        """
        envelope = {"unsigned_mock": True, "kind": kind, **body}
        return base64.b64encode(json.dumps(envelope, separators=(",", ":")).encode("utf-8")).decode("ascii")

    # -- IrpClient ----------------------------------------------------------

    async def register(self, payload: dict[str, Any], *, seller_gstin: str) -> IrpRegistration:
        """Registers a document and returns the IRN the real portal would give it."""
        supplier = self._require(payload, "SellerDtls.Gstin")
        doc_no = self._require(payload, "DocDtls.No")
        doc_type = self._require(payload, "DocDtls.Typ")
        doc_date = self._require(payload, "DocDtls.Dt")
        self._require(payload, "BuyerDtls.Gstin")
        self._require(payload, "ValDtls.TotInvVal")

        if supplier != seller_gstin:
            raise IrpRejectedError(
                f"The document's supplier GSTIN ({supplier}) is not the GSTIN the "
                f"credentials belong to ({seller_gstin}).",
                code="2148",
            )

        # DocDtls.Dt is DD/MM/YYYY on the wire; the financial year needs ISO.
        day, month, year = doc_date.split("/")
        fin_year = gst.financial_year(f"{year}-{month}-{day}")
        irn = gst.compute_irn(supplier, fin_year, doc_type, doc_no)

        async with self._lock:
            existing = self._registrations.get(irn)
            if existing is not None:
                if existing["cancelled_at"] is not None:
                    raise IrpRejectedError(
                        f"IRN {irn} was cancelled and cannot be registered again. "
                        "Issue the document under a new number.",
                        code="2270",
                    )
                logger.info("Mock IRP: document %s is already registered as %s.", doc_no, irn)
                return self._as_registration(existing, duplicate=True)

            now = datetime.now(UTC)
            record = {
                "irn": irn,
                "ack_no": self._next_ack_no(),
                "ack_date": now.strftime(ACK_DATE_FORMAT),
                "acknowledged_at": now,
                "cancelled_at": None,
                "signed_invoice": self._fake_signature("invoice", {"irn": irn, "doc": doc_no}),
                "signed_qr_code": self._fake_signature(
                    "qr",
                    {
                        "SellerGstin": supplier,
                        "BuyerGstin": payload["BuyerDtls"]["Gstin"],
                        "DocNo": doc_no,
                        "DocTyp": doc_type,
                        "DocDt": doc_date,
                        "TotInvVal": payload["ValDtls"]["TotInvVal"],
                        "Irn": irn,
                    },
                ),
            }
            self._registrations[irn] = record

        logger.info("Mock IRP: registered document %s as IRN %s.", doc_no, irn)
        return self._as_registration(record)

    async def cancel(
        self, irn: str, *, reason_code: str, remarks: str, seller_gstin: str
    ) -> IrpCancellation:
        """Cancels a registration, enforcing the portal's 24-hour window."""
        if reason_code not in CANCEL_REASONS:
            raise IrpRejectedError(
                f"'{reason_code}' is not a cancellation reason the portal accepts.", code="2286"
            )

        async with self._lock:
            record = self._registrations.get(irn)
            if record is None:
                raise IrpRejectedError(f"IRN {irn} is not registered.", code="2265")
            if record["cancelled_at"] is not None:
                raise IrpRejectedError(f"IRN {irn} is already cancelled.", code="2272")
            if datetime.now(UTC) - record["acknowledged_at"] > timedelta(hours=CANCEL_WINDOW_HOURS):
                raise IrpRejectedError(
                    f"IRN {irn} is more than {CANCEL_WINDOW_HOURS} hours old and can no longer "
                    "be cancelled at the portal. Issue a credit note instead.",
                    code="2270",
                )
            cancelled_at = datetime.now(UTC)
            record["cancelled_at"] = cancelled_at

        logger.info("Mock IRP: cancelled IRN %s (%s).", irn, CANCEL_REASONS[reason_code])
        return IrpCancellation(irn=irn, cancel_date=cancelled_at.strftime(ACK_DATE_FORMAT))

    async def fetch(self, irn: str, *, seller_gstin: str) -> IrpRegistration | None:
        """Returns the stored registration, or None when there is none."""
        async with self._lock:
            record = self._registrations.get(irn)
        return None if record is None else self._as_registration(record)

    async def aclose(self) -> None:
        """Nothing to release."""

    # -- internals ----------------------------------------------------------

    @staticmethod
    def _as_registration(record: dict[str, Any], *, duplicate: bool = False) -> IrpRegistration:
        return IrpRegistration(
            irn=record["irn"],
            ack_no=record["ack_no"],
            ack_date=record["ack_date"],
            signed_invoice=record["signed_invoice"],
            signed_qr_code=record["signed_qr_code"],
            status="CNL" if record["cancelled_at"] else "ACT",
            duplicate=duplicate,
        )
