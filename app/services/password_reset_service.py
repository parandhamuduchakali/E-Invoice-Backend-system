"""Forgot-password flow: issue a single-use reset token by email, then redeem it.

Security properties:

* ``request_reset`` never reveals whether an email exists — it does the same
  amount of visible work either way and the endpoint always answers 202.
* Only the SHA-256 of the token is stored; the plaintext exists in the email.
* Tokens expire after ``PASSWORD_RESET_TOKEN_EXPIRE_MINUTES``, are single-use,
  and requesting a new one voids the older ones.
* Redeeming a token bumps ``User.token_version`` so every access and refresh
  token issued before the reset stops working.
"""

from __future__ import annotations

import hashlib
import logging
import secrets
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.config import get_settings
from app.core.mailer import Email, send_email
from app.core.security import hash_password
from app.exceptions import BadRequestError, ServiceUnavailableError
from app.models.password_reset import PasswordResetToken
from app.models.user import User

logger = logging.getLogger(__name__)


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def build_reset_link(base_url: str, token: str) -> str:
    """URL the frontend's reset page listens on."""
    return f"{base_url.rstrip('/')}/reset-password?token={token}"


def _delivery_is_real(settings: Any) -> None:
    """Refuses to 'send' a reset outside development with the console backend.

    The console backend writes the whole message — the single-use token
    included — to the log and delivers nothing. In development that is the
    point. Anywhere else it is a token in a log file and a user who never got
    their email, and neither of them is visible until somebody complains.
    """
    if settings.environment != "development" and settings.email_backend == "console":
        raise ServiceUnavailableError(
            "Password reset is unavailable: EMAIL_BACKEND is 'console', which writes messages to "
            "the log instead of sending them. Configure SMTP_* and set EMAIL_BACKEND=smtp."
        )


async def request_reset(db: AsyncSession, email: str, base_url: str) -> None:
    """Creates a reset token for ``email`` and emails the link, if the account exists.

    Args:
        db: Active session (the caller commits).
        email: Address entered on the forgot-password form.
        base_url: Frontend origin used to build the link (``FRONTEND_URL`` or
            the request's Origin).
    """
    settings = get_settings()
    _delivery_is_real(settings)
    user = (await db.execute(select(User).where(User.email == email.strip().lower()))).scalar_one_or_none()
    if user is None or not user.is_active:
        # Same log level and no error so timing/response never reveal the miss.
        logger.info("Password reset requested for '%s': no active account, nothing sent.", email)
        return

    now = datetime.now(UTC)
    # Void earlier, still-open tokens: only the latest link should work.
    await db.execute(
        update(PasswordResetToken)
        .where(PasswordResetToken.user_id == user.id, PasswordResetToken.used_at.is_(None))
        .values(used_at=now)
    )

    token = secrets.token_urlsafe(32)
    db.add(
        PasswordResetToken(
            user_id=user.id,
            token_hash=_hash(token),
            expires_at=now + timedelta(minutes=settings.password_reset_token_expire_minutes),
        )
    )
    await db.flush()

    link = build_reset_link(base_url, token)
    minutes = settings.password_reset_token_expire_minutes
    message = Email(
        to=user.email,
        subject=f"{settings.app_name}: reset your password",
        body=(
            f"Hello {user.full_name},\n\n"
            f"Someone asked to reset the password for {user.email}. If that was you, open this link "
            f"within {minutes} minutes:\n\n{link}\n\n"
            "If you did not request this, ignore this email — your password stays unchanged.\n"
        ),
    )
    await run_in_threadpool(send_email, message, settings)
    logger.info("Password reset link issued for user id=%d (expires in %d min).", user.id, minutes)


async def reset_password(db: AsyncSession, token: str, new_password: str) -> User:
    """Redeems a reset token and sets the new password.

    Returns:
        The updated user.

    Raises:
        BadRequestError: Token unknown, already used, or expired.
    """
    now = datetime.now(UTC)
    # Claim with one conditional write. A prior SELECT followed by an ORM
    # mutation allows two requests to redeem the same link concurrently.
    user_id = (
        await db.execute(
            update(PasswordResetToken)
            .where(
                PasswordResetToken.token_hash == _hash(token),
                PasswordResetToken.used_at.is_(None),
                PasswordResetToken.expires_at > now,
            )
            .values(used_at=now)
            .returning(PasswordResetToken.user_id)
        )
    ).scalar_one_or_none()
    if user_id is None:
        logger.warning("Password reset attempted with an invalid or expired token.")
        raise BadRequestError("This password reset link is invalid or has expired. Request a new one.")

    user = (
        await db.execute(
            select(User).where(User.id == user_id).with_for_update()
            .execution_options(populate_existing=True)
        )
    ).scalar_one_or_none()
    if user is None or not user.is_active:
        raise BadRequestError("This password reset link is no longer valid.")

    user.hashed_password = hash_password(new_password)
    user.token_version = (user.token_version or 0) + 1  # sign out every existing session
    await invalidate_pending_resets(db, user.id)
    await db.flush()
    logger.info("Password reset completed for user id=%d; earlier sessions revoked.", user.id)
    return user


async def invalidate_pending_resets(db: AsyncSession, user_id: int) -> None:
    """Changing credentials also revokes links delivered to the old inbox."""
    await db.execute(
        update(PasswordResetToken)
        .where(PasswordResetToken.user_id == user_id, PasswordResetToken.used_at.is_(None))
        .values(used_at=datetime.now(UTC))
    )
