"""Pydantic schemas for client CRUD operations.

Clients are the GST *buyer* (``BuyerDtls``).  Existing address fields map to
the schema as follows: ``address`` → ``Addr1``, ``city`` → ``Loc``,
``zip_code`` → ``Pin``, ``phone`` → ``Ph``, ``email`` → ``Em``.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator

from app.core import gst
from app.schemas.gst import check_gstin_matches_state, optional_gstin, optional_state_code


class _ClientGstMixin(BaseModel):
    """Shared GST validators for client create/update payloads."""

    gstin: str | None = None
    legal_name: str | None = Field(default=None, min_length=3, max_length=gst.MAX_LEGAL_NAME_LENGTH)
    trade_name: str | None = Field(default=None, max_length=gst.MAX_LEGAL_NAME_LENGTH)
    state_code: str | None = None
    place_of_supply: str | None = None

    @field_validator("gstin")
    @classmethod
    def _gstin(cls, v: str | None) -> str | None:
        return optional_gstin(v)

    @field_validator("state_code", "place_of_supply")
    @classmethod
    def _state(cls, v: str | None) -> str | None:
        return optional_state_code(v)

    @model_validator(mode="after")
    def _gstin_matches_state(self) -> _ClientGstMixin:
        check_gstin_matches_state(self.gstin, self.state_code)
        return self


class ClientCreateRequest(_ClientGstMixin):
    """Payload for creating a new client.

    Attributes:
        name: Required company or person name.
        email: Required contact email.
        phone: Optional phone number.
        address: Optional street address (``Addr1``).
        city: Optional city (``Loc``).
        state: Optional state or province name (display only).
        zip_code: Optional postal code (``Pin`` — must be 6 digits for GST).
        country: Optional country name.
        tax_id: Optional non-GST tax identifier.
        gstin: Recipient GSTIN — required for B2B GST e-invoices.
        legal_name: Legal name per PAN; defaults to ``name`` in the e-invoice.
        trade_name: Trade name.
        state_code: 2-digit GST state code (``Stcd``).
        place_of_supply: 2-digit state code (``Pos``); defaults to ``state_code``.
    """

    name: str = Field(min_length=1, max_length=255)
    email: EmailStr
    phone: str | None = Field(default=None, max_length=50)
    address: str | None = Field(default=None, max_length=500)
    city: str | None = Field(default=None, max_length=100)
    state: str | None = Field(default=None, max_length=100)
    zip_code: str | None = Field(default=None, max_length=20)
    country: str | None = Field(default=None, max_length=100)
    tax_id: str | None = Field(default=None, max_length=100)


class ClientUpdateRequest(_ClientGstMixin):
    """Payload for partially updating a client — all fields optional."""

    name: str | None = Field(default=None, min_length=1, max_length=255)
    email: EmailStr | None = None
    phone: str | None = Field(default=None, max_length=50)
    address: str | None = Field(default=None, max_length=500)
    city: str | None = Field(default=None, max_length=100)
    state: str | None = Field(default=None, max_length=100)
    zip_code: str | None = Field(default=None, max_length=20)
    country: str | None = Field(default=None, max_length=100)
    tax_id: str | None = Field(default=None, max_length=100)


class ClientResponse(BaseModel):
    """Public representation of a client record.

    Attributes:
        id: Unique integer identifier.
        owner_id: ID of the user who owns this client.
        name: Client name.
        email: Contact email.
        phone: Phone number (may be null).
        address: Street address (may be null).
        city: City (may be null).
        state: State (may be null).
        zip_code: Postal code (may be null).
        country: Country (may be null).
        tax_id: Tax identifier (may be null).
        gstin: Recipient GSTIN (may be null).
        legal_name: Legal name (may be null).
        trade_name: Trade name (may be null).
        state_code: GST state code (may be null).
        place_of_supply: GST place-of-supply state code (may be null).
        created_at: UTC creation timestamp.
    """

    model_config = {"from_attributes": True}

    id: int
    owner_id: int
    name: str
    email: str
    phone: str | None
    address: str | None
    city: str | None
    state: str | None
    zip_code: str | None
    country: str | None
    tax_id: str | None
    gstin: str | None = None
    legal_name: str | None = None
    trade_name: str | None = None
    state_code: str | None = None
    place_of_supply: str | None = None
    created_at: datetime
