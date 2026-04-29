"""ORM model for application users."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class User(Base):
    """Represents an authenticated user of the E-Invoice platform.

    Attributes:
        id: Auto-incremented primary key.
        email: Unique email address used for login.
        full_name: Display name shown in the UI.
        hashed_password: bcrypt hash — the plaintext password is never stored.
        is_active: False means the account is soft-disabled.
        is_admin: Grants elevated privileges.
        created_at: UTC timestamp of account creation.
        updated_at: UTC timestamp of last update (nullable until first update).
    """

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), onupdate=func.now(), nullable=True
    )

    invoices: Mapped[list[Invoice]] = relationship(  # type: ignore[name-defined]  # noqa: F821
        "Invoice", back_populates="owner", cascade="all, delete-orphan"
    )
    clients: Mapped[list[Client]] = relationship(  # type: ignore[name-defined]  # noqa: F821
        "Client", back_populates="owner", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<User id={self.id} email={self.email!r}>"
