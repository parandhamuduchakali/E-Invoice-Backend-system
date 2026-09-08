"""Pydantic schemas for user registration, login, profiles and member management."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from pydantic import (
    AfterValidator,
    BaseModel,
    EmailStr,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from app.core import gst
from app.core.passwords import MAX_LENGTH as PASSWORD_MAX_LENGTH
from app.core.passwords import validate_password
from app.models.user import UserRole
from app.schemas.gst import (
    check_gstin_matches_state,
    optional_gstin,
    optional_pincode,
    optional_state_code,
)


def normalise_email(value: str) -> str:
    """Lower-cases and trims an address so it identifies exactly one account.

    ``EmailStr`` only normalises the *domain*; it leaves the local part as the
    user typed it.  Without this, ``Priya@example.com`` and
    ``priya@example.com`` register as two different accounts, login has to
    match the stored casing exactly, and the forgot-password lookup (which
    lower-cases) silently never finds the account.
    """
    return value.strip().lower()


NormalisedEmail = Annotated[EmailStr, AfterValidator(normalise_email)]
"""An email address normalised to lower case — use for every login identity."""


SELLER_PROFILE_FIELDS = frozenset({
    "legal_name", "trade_name", "gstin", "address1", "address2", "location", "pincode", "state_code", "phone",
})
"""Fields of ``PATCH /users/me`` that require the seller-profile permission."""


class _PasswordPolicy:
    """Shared validators: the policy in :mod:`app.core.passwords`, with the
    account's email as context where the model has one."""

    @field_validator("password", "new_password", check_fields=False)
    @classmethod
    def _password_policy(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is None:
            return None
        try:
            validate_password(value, email=info.data.get("email"))
        except ValueError as exc:
            raise ValueError(str(exc)) from None
        return value


class UserRegisterRequest(_PasswordPolicy, BaseModel):
    """Payload for POST /api/v1/auth/register.

    Self-registration creates a workspace owner (``manager``); the very first
    account on an empty system becomes ``admin``.  Engineers and client users
    are created by a manager/admin through ``POST /api/v1/users/``.

    Attributes:
        email: Must be a valid RFC-5322 email address.
        full_name: Display name; stripped of leading/trailing whitespace.
        password: Raw password — must be at least 8 characters.
    """

    email: NormalisedEmail
    full_name: str = Field(min_length=1, max_length=255)
    password: str = Field(min_length=1, max_length=PASSWORD_MAX_LENGTH)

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

    email: NormalisedEmail
    password: str = Field(min_length=1)


class UserUpdateRequest(BaseModel):
    """Payload for PATCH /api/v1/users/me.

    All fields are optional — only provided fields are updated.  The GST
    seller profile fields map to ``SellerDtls`` in the e-invoice schema and
    may only be changed by a workspace owner (manager/admin).

    Attributes:
        full_name: New display name.
        email: New email address.
        legal_name: Legal name per PAN (``LglNm``).
        trade_name: Trade name (``TrdNm``).
        gstin: Supplier GSTIN — validated for format and check character.
        address1: Building / street (``Addr1``).
        address2: Additional address line (``Addr2``).
        location: City or place (``Loc``).
        pincode: 6-digit pincode (``Pin``).
        state_code: 2-digit GST state code (``Stcd``).
        phone: Contact number (``Ph``), 6–12 digits.
    """

    full_name: str | None = Field(default=None, min_length=1, max_length=255)
    email: NormalisedEmail | None = None

    legal_name: str | None = Field(default=None, min_length=3, max_length=gst.MAX_LEGAL_NAME_LENGTH)
    trade_name: str | None = Field(default=None, max_length=gst.MAX_LEGAL_NAME_LENGTH)
    gstin: str | None = None
    address1: str | None = Field(default=None, min_length=1, max_length=gst.MAX_ADDRESS_LENGTH)
    address2: str | None = Field(default=None, max_length=gst.MAX_ADDRESS_LENGTH)
    location: str | None = Field(default=None, min_length=1, max_length=gst.MAX_LOCATION_LENGTH)
    pincode: str | None = None
    state_code: str | None = None
    phone: str | None = Field(default=None, pattern=r"^\d{6,12}$")

    @field_validator("gstin")
    @classmethod
    def _gstin(cls, v: str | None) -> str | None:
        return optional_gstin(v)

    @field_validator("pincode")
    @classmethod
    def _pincode(cls, v: str | None) -> str | None:
        return optional_pincode(v)

    @field_validator("state_code")
    @classmethod
    def _state(cls, v: str | None) -> str | None:
        return optional_state_code(v)

    @model_validator(mode="after")
    def _gstin_matches_state(self) -> UserUpdateRequest:
        check_gstin_matches_state(self.gstin, self.state_code)
        return self


class UserCreateRequest(_PasswordPolicy, BaseModel):
    """Payload for POST /api/v1/users/ — a manager/admin adds a member.

    Attributes:
        email: Login email for the new member.
        full_name: Display name.
        password: Initial password (share it out-of-band; at least 8 chars).
        role: ``manager``, ``engineer`` or ``client`` (``admin`` only by admins).
        client_id: Required when ``role`` is ``client``: the client record in
            this workspace the user represents. Must be null otherwise.
    """

    email: NormalisedEmail
    full_name: str = Field(min_length=1, max_length=255)
    password: str = Field(min_length=1, max_length=PASSWORD_MAX_LENGTH)
    role: UserRole = UserRole.ENGINEER
    client_id: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _client_role_needs_client(self) -> UserCreateRequest:
        if self.role == UserRole.CLIENT and self.client_id is None:
            raise ValueError("client_id is required for users with the 'client' role.")
        if self.role != UserRole.CLIENT and self.client_id is not None:
            raise ValueError("client_id may only be set for users with the 'client' role.")
        return self


class UserAdminUpdateRequest(_PasswordPolicy, BaseModel):
    """Payload for PATCH /api/v1/users/{id} — change a member's role, client, status or password.

    Attributes:
        role: New role (subject to the caller's assignable roles).
        client_id: New client record for ``client`` users.
        is_active: False disables login without deleting history.
        full_name: Display name.
        password: Reset the member's password (share it out-of-band).
    """

    role: UserRole | None = None
    client_id: int | None = Field(default=None, gt=0)
    is_active: bool | None = None
    full_name: str | None = Field(default=None, min_length=1, max_length=255)
    password: str | None = Field(default=None, min_length=1, max_length=PASSWORD_MAX_LENGTH)


class PasswordChangeRequest(_PasswordPolicy, BaseModel):
    """Payload for POST /api/v1/users/me/password.

    Attributes:
        current_password: The password in use now (re-verified).
        new_password: Replacement password, at least 8 characters.
    """

    current_password: str = Field(min_length=1)
    new_password: str = Field(min_length=1, max_length=PASSWORD_MAX_LENGTH)

    @model_validator(mode="after")
    def _must_differ(self) -> PasswordChangeRequest:
        if self.current_password == self.new_password:
            raise ValueError("The new password must differ from the current one.")
        return self


class TokenResponse(BaseModel):
    """Returned by the login and refresh endpoints.

    Attributes:
        access_token: Short-lived JWT bearer token, held in the SPA's memory.
        token_type: Always ``"bearer"``.
        expires_in: Seconds until the access token expires.
        refresh_token: Long-lived token for ``POST /auth/refresh``.  Null in
            the default configuration, where it is delivered only as an
            HttpOnly cookie and so is never readable by page scripts; set
            ``REFRESH_TOKEN_IN_BODY=true`` for non-browser clients that need it
            here (see :mod:`app.core.auth_cookies`).
        refresh_expires_in: Seconds until the refresh token expires — the SPA
            uses it to schedule a renewal, so it is returned either way.
    """

    access_token: str
    token_type: str = "bearer"
    expires_in: int
    refresh_token: str | None = None
    refresh_expires_in: int


class RefreshRequest(BaseModel):
    """Optional payload for POST /api/v1/auth/refresh.

    Browsers send nothing: the refresh token travels in the HttpOnly cookie.
    The field remains for API clients running with ``REFRESH_TOKEN_IN_BODY``.
    """

    refresh_token: str | None = Field(default=None, min_length=1)


class ForgotPasswordRequest(BaseModel):
    """Payload for POST /api/v1/auth/forgot-password."""

    email: NormalisedEmail


class ResetPasswordRequest(_PasswordPolicy, BaseModel):
    """Payload for POST /api/v1/auth/reset-password.

    Attributes:
        token: The value from the emailed link's ``?token=`` parameter.
        new_password: Replacement password, at least 8 characters.
    """

    token: str = Field(min_length=16, max_length=256)
    new_password: str = Field(min_length=1, max_length=PASSWORD_MAX_LENGTH)


class UserResponse(BaseModel):
    """Public representation of a user account including role and GST seller profile.

    Attributes:
        id: Unique integer identifier.
        email: Email address.
        full_name: Display name.
        is_active: Whether the account is active.
        is_admin: True when ``role`` is ``admin`` (kept for compatibility).
        role: ``admin`` / ``manager`` / ``engineer`` / ``client``.
        organization_id: Workspace owner id for members; null for owners.
        client_id: Client record for ``client`` users; null otherwise.
        created_at: UTC datetime of account creation.
        mfa_enabled: Whether sign-in requires a second factor.
        legal_name, trade_name, gstin, address1, address2, location, pincode,
        state_code, phone: GST seller profile (null until configured).
    """

    model_config = {"from_attributes": True}

    id: int
    email: str
    full_name: str
    is_active: bool
    is_admin: bool
    role: UserRole
    organization_id: int | None = None
    client_id: int | None = None
    created_at: datetime
    mfa_enabled: bool = False

    legal_name: str | None = None
    trade_name: str | None = None
    gstin: str | None = None
    address1: str | None = None
    address2: str | None = None
    location: str | None = None
    pincode: str | None = None
    state_code: str | None = None
    phone: str | None = None


# ── Second factor ──────────────────────────────────────────────────────────


class MfaChallengeResponse(BaseModel):
    """What ``POST /auth/login`` returns for an account with a second factor.

    Attributes:
        mfa_required: Always true; lets a client tell this apart from a
            :class:`TokenResponse` without inspecting field names.
        mfa_token: Short-lived proof that the password step passed. Opens
            nothing but ``POST /auth/mfa/verify``.
        expires_in: Seconds the client has to complete the second step.
    """

    mfa_required: bool = True
    mfa_token: str
    expires_in: int


class MfaVerifyRequest(BaseModel):
    """Payload for POST /api/v1/auth/mfa/verify."""

    mfa_token: str = Field(min_length=1)
    code: str = Field(min_length=6, max_length=32, description="A TOTP code or a recovery code")


class MfaCodeRequest(BaseModel):
    """A single code, for enabling or disabling the second factor."""

    code: str = Field(min_length=6, max_length=32)


class MfaSetupResponse(BaseModel):
    """Enrolment material for an authenticator app.

    Attributes:
        secret: The base32 seed, for manual entry.
        otpauth_url: The same, as the URL authenticator apps scan from a QR code.
    """

    secret: str
    otpauth_url: str


class MfaEnabledResponse(BaseModel):
    """Returned once, when the second factor is turned on.

    Attributes:
        recovery_codes: One-time codes for when the device is lost. Stored only
            as hashes, so this is the only time they can be shown.
        access_token: A replacement access token. Turning the second factor on
            revokes every session opened before it — otherwise a session someone
            else already had would keep working without ever meeting the new
            factor — so the caller is handed a fresh pair rather than being
            signed out in the middle of enrolment. The refresh half arrives as
            the usual cookie. Clients must adopt this token.
        token_type: Always ``bearer``.
        expires_in: Access-token lifetime in seconds.
    """

    recovery_codes: list[str]
    access_token: str
    token_type: str = "bearer"  # nosec B105
    expires_in: int
