"""Pydantic schemas for user registration, login, and profile responses."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, EmailStr, Field, field_validator


class UserRegisterRequest(BaseModel):
    """Payload for POST /api/v1/auth/register.

    Attributes:
        email: Must be a valid RFC-5322 email address.
        full_name: Display name; stripped of leading/trailing whitespace.
        password: Raw password — must be at least 8 characters.
    """

    email: EmailStr
    full_name: str = Field(min_length=1, max_length=255)
    password: str = Field(min_length=8, max_length=128)

    @field_validator("full_name")
    @classmethod
    def strip_whitespace(cls, value: str) -> str:
        """Removes accidental leading/trailing spaces from the name."""
        return value.strip()


class UserLoginRequest(BaseModel):
    """Payload for POST /api/v1/auth/login (JSON body variant).

    Attributes:
        email: Registered email address.
        password: Raw password to verify against the stored hash.
    """

    email: EmailStr
    password: str = Field(min_length=1)


class UserUpdateRequest(BaseModel):
    """Payload for PATCH /api/v1/users/me.

    All fields are optional — only provided fields are updated.

    Attributes:
        full_name: New display name.
        email: New email address.
    """

    full_name: str | None = Field(default=None, min_length=1, max_length=255)
    email: EmailStr | None = None


class TokenResponse(BaseModel):
    """Returned by the login endpoint.

    Attributes:
        access_token: Short-lived JWT bearer token.
        token_type: Always ``"bearer"``.
        expires_in: Seconds until the token expires.
    """

    access_token: str
    token_type: str = "bearer"
    expires_in: int


class UserResponse(BaseModel):
    """Public representation of a user account.

    Attributes:
        id: Unique integer identifier.
        email: Email address.
        full_name: Display name.
        is_active: Whether the account is active.
        is_admin: Whether the user has admin privileges.
        created_at: UTC datetime of account creation.
    """

    model_config = {"from_attributes": True}

    id: int
    email: str
    full_name: str
    is_active: bool
    is_admin: bool
    created_at: datetime
