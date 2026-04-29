"""Pydantic schemas for client CRUD operations."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, EmailStr, Field


class ClientCreateRequest(BaseModel):
    """Payload for creating a new client.

    Attributes:
        name: Required company or person name.
        email: Required contact email.
        phone: Optional phone number.
        address: Optional street address.
        city: Optional city.
        state: Optional state or province.
        zip_code: Optional postal code.
        country: Optional country name.
        tax_id: Optional VAT / tax identifier.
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


class ClientUpdateRequest(BaseModel):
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
    created_at: datetime
