"""ORM model for application users."""

from __future__ import annotations

import enum
from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, Enum, ForeignKey, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class UserRole(str, enum.Enum):
    """Access level of a user (see :mod:`app.core.permissions` for the matrix).

    Attributes:
        ADMIN: Platform administrator — full rights in their own workspace,
            user management across every workspace, and (by sending
            ``X-Workspace-Id``) the ability to read and manage another
            workspace's clients and invoices. See
            :func:`app.core.permissions.resolve_workspace_id`.
        MANAGER: Owns a workspace; full control of its clients, invoices,
            seller profile and members.
        ENGINEER: Operates a workspace: creates/edits clients and invoices,
            runs OCR, generates e-invoice JSON; cannot delete or record IRNs.
        CLIENT: Read-only portal user pinned to one client record; sees only
            invoices addressed to that client.
    """

    ADMIN = "admin"
    MANAGER = "manager"
    ENGINEER = "engineer"
    CLIENT = "client"


class User(Base):
    """Represents an authenticated user of the E-Invoice platform.

    Attributes:
        id: Auto-incremented primary key.
        email: Unique email address used for login.
        full_name: Display name shown in the UI.
        hashed_password: bcrypt hash — the plaintext password is never stored.
        is_active: False means the account is soft-disabled.
        token_version: Increments on password reset; JWTs carry it as ``ver``.
        is_admin: Mirror of ``role == ADMIN`` kept for backwards compatibility.
        role: Access level (admin / manager / engineer / client).
        organization_id: For members (engineer, client): the id of the
            manager/admin whose workspace they belong to. NULL for workspace
            owners.  Clients and invoices are stored against that owner's id.
        client_id: For ``client`` users: the client record they represent.
            Plain integer (validated in the service) to avoid a users↔clients
            foreign-key cycle.
        created_at: UTC timestamp of account creation.
        updated_at: UTC timestamp of last update (nullable until first update).

    GST seller profile (only meaningful on workspace owners):
        legal_name: Legal name as registered with the PAN (``LglNm``).
        trade_name: Trade name (``TrdNm``).
        gstin: 15-character GSTIN of the supplier.
        address1: Building / street (``Addr1``).
        address2: Additional address line (``Addr2``).
        location: City or place (``Loc``).
        pincode: 6-digit postal code (``Pin``).
        state_code: 2-digit GST state code (``Stcd``).
        phone: Contact number (``Ph``).

    Second factor:
        totp_secret_enc: Encrypted TOTP seed; provisional until ``mfa_enabled``.
        mfa_enabled: Whether sign-in requires a TOTP code.
        mfa_recovery_hashes: Hashes of unused one-time recovery codes.
        mfa_last_step: Last accepted TOTP step (replay guard).
    """

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    # Embedded in every JWT as ``ver``; bumping it signs out all existing sessions
    # (done on password reset and on a manager/admin password reset).
    token_version: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    role: Mapped[UserRole] = mapped_column(
        Enum(UserRole), default=UserRole.MANAGER, nullable=False, index=True
    )
    organization_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    client_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), onupdate=func.now(), nullable=True
    )

    # ── GST seller profile ─────────────────────────────────────────────
    legal_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    trade_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    gstin: Mapped[str | None] = mapped_column(String(15), nullable=True, index=True)
    address1: Mapped[str | None] = mapped_column(String(100), nullable=True)
    address2: Mapped[str | None] = mapped_column(String(100), nullable=True)
    location: Mapped[str | None] = mapped_column(String(50), nullable=True)
    pincode: Mapped[str | None] = mapped_column(String(6), nullable=True)
    state_code: Mapped[str | None] = mapped_column(String(2), nullable=True)
    phone: Mapped[str | None] = mapped_column(String(12), nullable=True)

    # ── Second factor (TOTP) ─────────────────────────────────────────────
    # The seed is encrypted at rest (app.core.crypto_at_rest): whoever copies
    # the database must not be able to generate the user's codes. Until
    # ``mfa_enabled`` is set the seed is provisional — enrolment in progress.
    totp_secret_enc: Mapped[str | None] = mapped_column(String(255), nullable=True)
    mfa_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    # SHA-256 of each unused recovery code; a used one is removed.
    mfa_recovery_hashes: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    # The last TOTP step accepted, so the same code cannot be replayed within
    # its thirty-second window.
    mfa_last_step: Mapped[int | None] = mapped_column(Integer, nullable=True)

    invoices: Mapped[list[Invoice]] = relationship(  # type: ignore[name-defined]  # noqa: F821
        "Invoice", back_populates="owner", cascade="all, delete-orphan"
    )
    clients: Mapped[list[Client]] = relationship(  # type: ignore[name-defined]  # noqa: F821
        "Client", back_populates="owner", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<User id={self.id} email={self.email!r} role={self.role.value}>"
