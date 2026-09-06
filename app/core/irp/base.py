"""The IRP client contract: what a client returns, and how it fails.

Everything above this layer — :mod:`app.services.irp_service`, the endpoints,
the audit trail — speaks only in these types, so the mock and the real NIC
client are interchangeable and the tests never need a sandbox account.

Failure is modelled in three kinds because they need three different answers:

* :class:`IrpRejectedError` — the portal understood the document and refused it
  (bad GSTIN, arithmetic mismatch, duplicate). Retrying byte-for-byte will fail
  again; the user has to change something. Surfaced as ``422``.
* :class:`IrpUnavailableError` — the portal could not be reached or answered
  ``5xx``/timed out. The same request may well succeed shortly. Surfaced as
  ``503`` after the client has exhausted its own retries.
* :class:`IrpConfigurationError` — this deployment is not set up to submit at
  all (no credentials, missing key). Surfaced as ``503`` too, but nothing about
  retrying will help until someone changes the configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from app.exceptions import AppError

# Cancellation reasons the IRP accepts, by code. Anything else is rejected by
# the portal, so the API validates against this map rather than passing it on.
CANCEL_REASONS: dict[str, str] = {
    "1": "Duplicate",
    "2": "Data entry mistake",
    "3": "Order cancelled",
    "4": "Others",
}

# An IRN can only be cancelled within 24 hours of registration.
CANCEL_WINDOW_HOURS = 24

# The portal's code for "this document is already registered". It is not a
# failure in any meaningful sense — the document *is* registered — so clients
# resolve the existing IRN and report success with ``duplicate=True``.
DUPLICATE_IRN_CODE = "2150"


@dataclass(frozen=True, slots=True)
class IrpRegistration:
    """A successfully registered document, as the IRP describes it.

    Attributes:
        irn: The 64-character Invoice Reference Number.
        ack_no: Acknowledgement number.
        ack_date: Acknowledgement timestamp, in the portal's own format
            (``YYYY-MM-DD HH:MM:SS``) and stored verbatim.
        signed_invoice: The signed invoice JWT, when the portal returned one.
        signed_qr_code: The signed QR payload printed on the invoice.
        status: The portal's status string, ``ACT`` for an active registration.
        duplicate: True when this document was already registered and the
            result was resolved rather than newly created.
    """

    irn: str
    ack_no: str
    ack_date: str
    signed_invoice: str | None = None
    signed_qr_code: str | None = None
    status: str = "ACT"
    duplicate: bool = False


@dataclass(frozen=True, slots=True)
class IrpCancellation:
    """A cancelled registration.

    Attributes:
        irn: The IRN that was cancelled.
        cancel_date: Cancellation timestamp as returned by the portal.
    """

    irn: str
    cancel_date: str


class IrpError(AppError):
    """Base class for every IRP failure.

    Attributes:
        code: The portal's error code when it gave one (e.g. ``2150``).
    """

    status_code = 502
    error_code = "IRP_ERROR"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code

    def to_dict(self) -> dict[str, str]:
        """Includes the portal's own code so a caller can act on it."""
        body = super().to_dict()
        if self.code:
            body["irp_code"] = self.code
        return body


class IrpRejectedError(IrpError):
    """The portal read the document and refused it. Fix the data and resubmit."""

    status_code = 422
    error_code = "IRP_REJECTED"


class IrpUnavailableError(IrpError):
    """The portal could not be reached, or failed in a way worth retrying."""

    status_code = 503
    error_code = "IRP_UNAVAILABLE"


class IrpConfigurationError(IrpError):
    """This deployment cannot submit: credentials or keys are missing."""

    status_code = 503
    error_code = "IRP_NOT_CONFIGURED"


@runtime_checkable
class IrpClient(Protocol):
    """What the service layer needs from an Invoice Registration Portal.

    Implementations are async and must be safe to share across requests: one
    instance is built per process and reused, so any session state (the NIC
    client's auth token) has to be guarded internally.
    """

    #: Short name for logs, the audit trail and ``GET /invoices/irp/status``.
    name: str

    async def register(self, payload: dict[str, Any], *, seller_gstin: str) -> IrpRegistration:
        """Registers an INV-01 document and returns the IRN it was given.

        Raises:
            IrpRejectedError: The portal refused the document.
            IrpUnavailableError: The portal could not be reached.
        """
        ...

    async def cancel(
        self, irn: str, *, reason_code: str, remarks: str, seller_gstin: str
    ) -> IrpCancellation:
        """Cancels a registered IRN within the portal's 24-hour window.

        Raises:
            IrpRejectedError: Outside the window, unknown IRN, or bad reason.
            IrpUnavailableError: The portal could not be reached.
        """
        ...

    async def fetch(self, irn: str, *, seller_gstin: str) -> IrpRegistration | None:
        """Looks up an existing registration, or None when the portal has none."""
        ...

    async def aclose(self) -> None:
        """Releases any held connections. Called on application shutdown."""
        ...
