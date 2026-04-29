"""JWT creation/verification and password hashing utilities.

Never import raw secrets here — always use :func:`app.config.get_settings`.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import bcrypt
from jose import JWTError, jwt

from app.config import get_settings
from app.exceptions import InvalidTokenError

logger = logging.getLogger(__name__)


# ── Password helpers ───────────────────────────────────────────────────────


def hash_password(plaintext: str) -> str:
    """Returns a bcrypt hash of the plaintext password."""
    return bcrypt.hashpw(plaintext.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plaintext: str, hashed: str) -> bool:
    """Returns True if plaintext matches the stored bcrypt hash."""
    return bcrypt.checkpw(plaintext.encode("utf-8"), hashed.encode("utf-8"))


# ── JWT helpers ────────────────────────────────────────────────────────────


def create_access_token(
    subject: str,
    extra_claims: dict[str, Any] | None = None,
) -> tuple[str, int]:
    """Creates a signed JWT access token.

    Args:
        subject: The ``sub`` claim — typically the user's email address.
        extra_claims: Additional claims to embed in the token payload.

    Returns:
        A tuple of (``encoded_token``, ``expires_in_seconds``).
    """
    settings = get_settings()
    expire_seconds = settings.access_token_expire_minutes * 60
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=expire_seconds)

    payload: dict[str, Any] = {
        "sub": subject,
        "exp": expires_at,
        "iat": datetime.now(timezone.utc),
        "type": "access",
    }
    if extra_claims:
        payload.update(extra_claims)

    token = jwt.encode(payload, settings.secret_key, algorithm=settings.algorithm)
    logger.debug("Access token created for subject '%s', expires in %ds.", subject, expire_seconds)
    return token, expire_seconds


def decode_access_token(token: str) -> dict[str, Any]:
    """Decodes and validates a JWT access token.

    Args:
        token: The raw JWT string from the ``Authorization: Bearer`` header.

    Returns:
        The decoded payload dictionary.

    Raises:
        InvalidTokenError: When the token is malformed, expired, or its
            ``type`` claim is not ``"access"``.
    """
    settings = get_settings()
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms=[settings.algorithm])
    except JWTError as exc:
        logger.warning("JWT decode failed: %s", exc)
        raise InvalidTokenError("Token is invalid or has expired.") from exc

    if payload.get("type") != "access":
        raise InvalidTokenError("Token type is not 'access'.")

    return payload
