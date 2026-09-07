"""ORM model for refresh tokens that must not be accepted again."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class RevokedRefreshToken(Base):
    """A refresh token that has been spent or revoked.

    Refresh tokens rotate: every ``POST /auth/refresh`` issues a new one and
    records the old one's ``jti`` here, so a token can be exchanged exactly
    once. Logging out records the presented token too. A refresh token stolen
    from a device is therefore useful only until the legitimate device next
    refreshes (or the user signs out), rather than for its full seven days.

    Rows are kept only until the token would have expired anyway — after
    ``expires_at`` a token is rejected by its own ``exp`` claim, so the row
    is pruned at startup.

    Attributes:
        jti: The token's unique id claim; the primary key, so two concurrent
            attempts to spend the same token cannot both succeed.
        user_id: Who the token belonged to.
        expires_at: When the token expires on its own and the row can go.
        reason: ``rotated`` or ``logout``, for the audit trail's benefit.
        revoked_at: When the row was written.
    """

    __tablename__ = "revoked_refresh_tokens"

    jti: Mapped[str] = mapped_column(String(32), primary_key=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    reason: Mapped[str] = mapped_column(String(16), nullable=False)
    revoked_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    def __repr__(self) -> str:
        return f"<RevokedRefreshToken jti={self.jti} user_id={self.user_id} reason={self.reason}>"
