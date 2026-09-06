"""ORM model for single-use password reset tokens."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class PasswordResetToken(Base):
    """A pending "forgot password" request.

    Only the SHA-256 hash of the token is stored, so a database leak does not
    hand out working reset links.  A token is valid until ``expires_at`` and
    only while ``used_at`` is NULL; requesting a new reset invalidates the
    user's earlier tokens.

    Attributes:
        id: Auto-incremented primary key.
        user_id: Account the token belongs to.
        token_hash: SHA-256 hex digest of the URL-safe token sent by email.
        expires_at: UTC expiry.
        used_at: When the token was redeemed (NULL while unused).
        created_at: When the reset was requested.
    """

    __tablename__ = "password_reset_tokens"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    token_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    def __repr__(self) -> str:
        return f"<PasswordResetToken user_id={self.user_id} used={self.used_at is not None}>"
