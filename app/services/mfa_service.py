"""Enrolling, verifying and disabling the second sign-in factor.

Flow
----
1. ``begin_enrolment`` — a provisional seed is generated and stored encrypted;
   the user is shown it as a QR code. Nothing changes about their sign-in yet.
2. ``confirm_enrolment`` — the user types the code their app shows. If it
   verifies, MFA is on and eight one-time recovery codes are returned **once**.
3. Sign-in — :func:`app.services.auth_service.login_user` finds ``mfa_enabled``
   and hands back a short-lived challenge token instead of a session;
   ``complete_challenge`` trades challenge + code for the session.
4. ``disable`` — needs a current code or a recovery code, so a stolen session
   alone cannot turn the second factor off.

Replays: a TOTP code is valid for its thirty-second step (plus one either side
for clock drift). Accepting the same step twice would let a shoulder-surfer
reuse a code within that window, so the last accepted step is stored and a
code from a step at or before it is refused.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core import crypto_at_rest, totp
from app.core.security import create_access_token, decode_token
from app.exceptions import AuthenticationError, BusinessRuleError
from app.models.user import User

logger = logging.getLogger(__name__)

#: How long a login has to complete its second step.
CHALLENGE_SECONDS = 300


async def lock_user(db: AsyncSession, user: User) -> None:
    """Serialize factor mutations and reload replay state inside that lock.

    A no-op UPDATE takes a row lock on PostgreSQL and a write lock on SQLite,
    where SELECT FOR UPDATE has no effect. The lock lasts until the request
    commits or rolls back, so two requests cannot consume the same code.
    """
    await db.execute(
        update(User).where(User.id == user.id)
        .values(mfa_last_step=User.mfa_last_step)
        .execution_options(autoflush=False, synchronize_session=False)
    )
    await db.refresh(user)


def begin_enrolment(user: User) -> tuple[str, str]:
    """Generates a provisional seed for the user and returns it for display.

    Returns:
        ``(secret, otpauth_url)`` — the base32 seed for manual entry and the
        URL to render as a QR code.

    Raises:
        BusinessRuleError: MFA is already on; disable it first to re-enrol.
    """
    if user.mfa_enabled:
        raise BusinessRuleError("Two-factor authentication is already enabled. Disable it to enrol a new device.")
    secret = totp.new_secret()
    user.totp_secret_enc = crypto_at_rest.encrypt(secret)
    user.mfa_last_step = None
    url = totp.otpauth_url(secret, account=user.email, issuer=get_settings().mfa_issuer)
    return secret, url


def _secret_of(user: User) -> str:
    if not user.totp_secret_enc:
        raise BusinessRuleError("Two-factor authentication has not been set up for this account.")
    return crypto_at_rest.decrypt(user.totp_secret_enc)


def _accept_code(user: User, code: str) -> None:
    """Verifies a TOTP code against the user's seed, refusing replays.

    Raises:
        AuthenticationError: Wrong code, or one already used in this window.
    """
    step = totp.verify(_secret_of(user), code)
    if step is None:
        raise AuthenticationError("That code is not valid. Check the time on your device and try again.")
    if user.mfa_last_step is not None and step <= user.mfa_last_step:
        raise AuthenticationError("That code has already been used. Wait for the next one.")
    user.mfa_last_step = step


def confirm_enrolment(user: User, code: str) -> list[str]:
    """Turns MFA on after the user proves their app is producing valid codes.

    Returns:
        The recovery codes, in clear, for the user to store. They are kept
        only as hashes, so this is the one time they can be shown.
    """
    if user.mfa_enabled:
        raise BusinessRuleError("Two-factor authentication is already enabled.")
    _accept_code(user, code)
    codes = totp.new_recovery_codes()
    user.mfa_recovery_hashes = [totp.hash_recovery_code(c) for c in codes]
    user.mfa_enabled = True
    # People turn this on *because* they think someone else is in the account.
    # Tokens are stateless, so sessions opened before now would otherwise keep
    # minting access tokens for a week without ever meeting the new factor.
    # The caller is handed a fresh pair by the endpoint, so only other sessions
    # are affected.
    user.token_version = (user.token_version or 0) + 1
    logger.info("User id=%d enabled two-factor authentication; earlier sessions revoked.", user.id)
    return codes


def _consume_recovery_code(user: User, code: str) -> bool:
    """Spends a recovery code if it is one of the user's unused ones."""
    hashes = list(user.mfa_recovery_hashes or [])
    digest = totp.hash_recovery_code(code)
    if digest not in hashes:
        return False
    hashes.remove(digest)
    user.mfa_recovery_hashes = hashes
    logger.info("User id=%d used a recovery code (%d left).", user.id, len(hashes))
    return True


def verify_second_factor(user: User, code: str) -> str:
    """Accepts either a TOTP code or a recovery code.

    Returns:
        ``"totp"`` or ``"recovery"`` — which kind was used, for the audit trail.

    Raises:
        AuthenticationError: Neither matched.
    """
    cleaned = code.strip()
    if cleaned.isdigit() and len(cleaned) == totp.DIGITS:
        _accept_code(user, cleaned)
        return "totp"
    if _consume_recovery_code(user, cleaned):
        return "recovery"
    raise AuthenticationError("That code is not valid.")


def disable(user: User, code: str) -> None:
    """Turns MFA off. Requires a valid current code or recovery code."""
    if not user.mfa_enabled:
        raise BusinessRuleError("Two-factor authentication is not enabled.")
    verify_second_factor(user, code)
    user.mfa_enabled = False
    user.totp_secret_enc = None
    user.mfa_recovery_hashes = None
    user.mfa_last_step = None
    logger.info("User id=%d disabled two-factor authentication.", user.id)


# -- the sign-in challenge --------------------------------------------------


def issue_challenge(user: User) -> tuple[str, int]:
    """A short-lived token proving the password step passed.

    It is a JWT of ``type: "mfa"`` so :func:`app.core.security.decode_access_token`
    rejects it as a bearer credential — it opens nothing but the second step.
    """
    settings = get_settings()
    from datetime import UTC, datetime, timedelta

    import jwt

    payload: dict[str, Any] = {
        "sub": user.email,
        "exp": datetime.now(UTC) + timedelta(seconds=CHALLENGE_SECONDS),
        "iat": datetime.now(UTC),
        "type": "mfa",
        "ver": user.token_version or 0,
        "uid": user.id,
    }
    return jwt.encode(payload, settings.secret_key, algorithm=settings.algorithm), CHALLENGE_SECONDS


def email_from_challenge(token: str) -> str:
    """The account a challenge token belongs to.

    Raises:
        InvalidTokenError: Not an ``mfa`` token, or expired.
    """
    payload = decode_challenge(token)
    email = payload.get("sub")
    if not email:
        raise AuthenticationError("Challenge token is missing the account.")
    return str(email)


def decode_challenge(token: str) -> dict[str, Any]:
    """Validate the challenge while retaining the account and session binding."""
    return decode_token(token, "mfa")


async def complete_challenge(db: AsyncSession, user: User, code: str) -> str:
    """Second step of sign-in: verifies the code and returns which kind matched."""
    kind = verify_second_factor(user, code)
    await db.flush()
    return kind


__all__ = [
    "CHALLENGE_SECONDS",
    "begin_enrolment",
    "complete_challenge",
    "confirm_enrolment",
    "create_access_token",
    "disable",
    "email_from_challenge",
    "issue_challenge",
    "verify_second_factor",
]
