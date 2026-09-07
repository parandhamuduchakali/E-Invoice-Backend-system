"""Pydantic schemas and reusable validators for GST e-invoice fields."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.core import gst

# ── Reusable validators ────────────────────────────────────────────────────


def optional_gstin(value: str | None) -> str | None:
    """Validates an optional GSTIN, returning it normalised or None."""
    if value is None or value.strip() == "":
        return None
    return gst.validate_gstin(value)


def optional_state_code(value: str | None) -> str | None:
    """Validates an optional 2-digit GST state code."""
    if value is None or value.strip() == "":
        return None
    return gst.validate_state_code(value)


def optional_pincode(value: str | None) -> str | None:
    """Validates an optional 6-digit pincode."""
    if value is None or value.strip() == "":
        return None
    return gst.validate_pincode(value)


def check_gstin_matches_state(gstin: str | None, state_code: str | None) -> None:
    """Raises ValueError when a GSTIN's embedded state code differs from ``state_code``."""
    if gstin and state_code and gst.gstin_state_code(gstin) != state_code:
        raise ValueError(
            f"GSTIN state code '{gst.gstin_state_code(gstin)}' does not match "
            f"state_code '{state_code}'."
        )


# ── Party blocks ───────────────────────────────────────────────────────────


class DispatchDetails(BaseModel):
    """``DispDtls`` — where goods are dispatched from, when not the seller address.

    Attributes:
        name: Dispatching entity name (``Nm``).
        address1: Building / street (``Addr1``).
        address2: Additional address line (``Addr2``).
        location: City or place (``Loc``).
        pincode: 6-digit pincode (``Pin``).
        state_code: 2-digit GST state code (``Stcd``).
    """

    name: str = Field(min_length=3, max_length=gst.MAX_LEGAL_NAME_LENGTH)
    address1: str = Field(min_length=1, max_length=gst.MAX_ADDRESS_LENGTH)
    address2: str | None = Field(default=None, max_length=gst.MAX_ADDRESS_LENGTH)
    location: str = Field(min_length=1, max_length=gst.MAX_LOCATION_LENGTH)
    pincode: str
    state_code: str

    @field_validator("pincode")
    @classmethod
    def _pincode(cls, v: str) -> str:
        return gst.validate_pincode(v)

    @field_validator("state_code")
    @classmethod
    def _state(cls, v: str) -> str:
        return gst.validate_state_code(v)


class ShipToDetails(BaseModel):
    """``ShipDtls`` — where goods are shipped to, when not the buyer address.

    Attributes:
        gstin: Consignee GSTIN (optional).
        legal_name: Consignee legal name (``LglNm``).
        trade_name: Consignee trade name (``TrdNm``).
        address1: Building / street (``Addr1``).
        address2: Additional address line (``Addr2``).
        location: City or place (``Loc``).
        pincode: 6-digit pincode (``Pin``).
        state_code: 2-digit GST state code (``Stcd``).
    """

    gstin: str | None = None
    legal_name: str = Field(min_length=3, max_length=gst.MAX_LEGAL_NAME_LENGTH)
    trade_name: str | None = Field(default=None, max_length=gst.MAX_LEGAL_NAME_LENGTH)
    address1: str = Field(min_length=1, max_length=gst.MAX_ADDRESS_LENGTH)
    address2: str | None = Field(default=None, max_length=gst.MAX_ADDRESS_LENGTH)
    location: str = Field(min_length=1, max_length=gst.MAX_LOCATION_LENGTH)
    pincode: str
    state_code: str

    @field_validator("gstin")
    @classmethod
    def _gstin(cls, v: str | None) -> str | None:
        return optional_gstin(v)

    @field_validator("pincode")
    @classmethod
    def _pincode(cls, v: str) -> str:
        return gst.validate_pincode(v)

    @field_validator("state_code")
    @classmethod
    def _state(cls, v: str) -> str:
        return gst.validate_state_code(v)

    @model_validator(mode="after")
    def _gstin_matches_state(self) -> ShipToDetails:
        check_gstin_matches_state(self.gstin, self.state_code)
        return self


# ── IRP interaction ────────────────────────────────────────────────────────


class IrnRecordRequest(BaseModel):
    """Payload for recording the IRP's response after e-invoice registration.

    Attributes:
        irn: 64-character Invoice Reference Number.
        ack_no: Acknowledgement number issued by the IRP.
        ack_date: Acknowledgement timestamp as returned by the IRP.
        signed_qr_code: Signed QR code string (JWT) returned by the IRP.
    """

    irn: str = Field(min_length=gst.IRN_LENGTH, max_length=gst.IRN_LENGTH)
    ack_no: str = Field(min_length=1, max_length=50)
    ack_date: str = Field(min_length=1, max_length=30)
    signed_qr_code: str | None = None

    @field_validator("irn")
    @classmethod
    def _irn_hex(cls, v: str) -> str:
        value = v.strip().lower()
        if any(c not in "0123456789abcdef" for c in value):
            raise ValueError("IRN must be a 64-character hexadecimal string.")
        return value


class EInvoiceReadinessResponse(BaseModel):
    """Result of checking whether an invoice can be submitted to the IRP.

    Attributes:
        ready: True when no mandatory field is missing or invalid.
        errors: Human-readable list of problems to fix (empty when ready).
    """

    ready: bool
    errors: list[str]


class GstStateCodeResponse(BaseModel):
    """A single entry from the GST state code list."""

    code: str
    name: str


class IrnCancelRequest(BaseModel):
    """Payload for POST /api/v1/invoices/{id}/einvoice/cancel.

    Attributes:
        reason_code: The portal's cancellation reason — ``1`` duplicate,
            ``2`` data entry mistake, ``3`` order cancelled, ``4`` others.
        remarks: Free text the portal stores with the cancellation. Required,
            because "cancelled, reason: others" answers nothing six months later
            when someone is reconciling the return.
    """

    reason_code: Literal["1", "2", "3", "4"]
    remarks: str = Field(min_length=3, max_length=100)


class IrpStatusResponse(BaseModel):
    """What ``GET /api/v1/invoices/irp/status`` reports about this deployment.

    Attributes:
        backend: ``nic`` or ``mock``.
        live: True when submissions reach the government portal.
        base_url: The portal root in use (empty for the mock).
        gstin: The GSTIN the credentials act for (empty for the mock).
        cancel_window_hours: How long after registration an IRN may be cancelled.
        cancel_reasons: Reason code to label, for the cancellation form.
    """

    backend: str
    live: bool
    base_url: str
    gstin: str
    #: True when this workspace has its own credentials (see /irp/credentials).
    workspace_credentials: bool = False
    cancel_window_hours: int
    cancel_reasons: dict[str, str]


class IrpCredentialsRequest(BaseModel):
    """Payload for PUT /api/v1/invoices/irp/credentials.

    A workspace's own portal login, overriding the deployment's ``IRP_*``
    settings for that workspace. Secrets are encrypted before they are stored.

    Attributes:
        base_url: Portal root — the NIC sandbox or production, or a GSP proxy.
        client_id / client_secret: GSP or API credentials.
        username / password: Portal API user for the taxpayer.
        gstin: The GSTIN these credentials act for; must be the seller's.
        public_key_pem: NIC's public key or certificate, PEM text.
    """

    base_url: str = Field(min_length=8, max_length=255, pattern=r"^https://")
    client_id: str = Field(min_length=1, max_length=255)
    client_secret: str = Field(min_length=1, max_length=1024)
    username: str = Field(min_length=1, max_length=255)
    password: str = Field(min_length=1, max_length=1024)
    gstin: str = Field(min_length=15, max_length=15)
    public_key_pem: str = Field(min_length=64, max_length=20_000)


class IrpCredentialsResponse(BaseModel):
    """What is stored for the workspace, secrets masked.

    Attributes:
        configured: False when the workspace uses the deployment's settings.
        decryptable: False when ``SECRET_KEY`` was rotated since these were
            saved and they have to be entered again.
        client_secret_masked / password_masked: The last characters only.
    """

    configured: bool
    decryptable: bool = True
    base_url: str | None = None
    client_id: str | None = None
    client_secret_masked: str | None = None
    username: str | None = None
    password_masked: str | None = None
    gstin: str | None = None
    public_key_present: bool = False
    updated_at: datetime | None = None
