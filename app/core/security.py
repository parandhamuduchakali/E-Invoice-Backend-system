"""JWT creation/verification and password hashing utilities.

Never import raw secrets here — always use :func:`app.config.get_settings`.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import bcrypt
import jwt
from jwt.exceptions import InvalidTokenError as JWTError

from app.config import get_settings
from app.exceptions import InvalidTokenError

logger = logging.getLogger(__name__)


# ── Password helpers ───────────────────────────────────────────────────────


def hash_password(plaintext: str) -> str:
    """Returns a bcrypt hash of the plaintext password."""
    return bcrypt.hashpw(plaintext.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plaintext: str, hashed: str) -> bool:
    """Returns True if plaintext matches the stored bcrypt hash."""
    try:
        return bcrypt.checkpw(plaintext.encode("utf-8"), hashed.encode("utf-8"))
    except ValueError:
        # bcrypt rejects overlong input and malformed hashes. Neither is a
        # server error or a reason to accept a truncated password.
        return False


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
    expires_at = datetime.now(UTC) + timedelta(seconds=expire_seconds)

    payload: dict[str, Any] = {
        "sub": subject,
        "exp": expires_at,
        "iat": datetime.now(UTC),
        "type": "access",
    }
    if extra_claims:
        payload.update(extra_claims)

    token = jwt.encode(payload, settings.secret_key, algorithm=settings.algorithm)
    logger.debug("Access token created for subject '%s', expires in %ds.", subject, expire_seconds)
    return token, expire_seconds


def create_refresh_token(subject: str, extra_claims: dict[str, Any] | None = None) -> tuple[str, int]:
    """Creates a long-lived JWT used only to obtain new access tokens.

    Refresh tokens carry ``type: "refresh"`` and are rejected by
    :func:`decode_access_token`, so a stolen refresh token cannot be used
    directly as a bearer credential.

    Returns:
        A tuple of (``encoded_token``, ``expires_in_seconds``).
    """
    settings = get_settings()
    expire_seconds = settings.refresh_token_expire_days * 24 * 3600
    now = datetime.now(UTC)
    payload: dict[str, Any] = {
        "sub": subject,
        "exp": now + timedelta(seconds=expire_seconds),
        "iat": now,
        "type": "refresh",
        # Unique per token, so a spent or revoked one can be named. Rotation
        # (app.services.auth_service.refresh_tokens) records it on use.
        "jti": uuid.uuid4().hex,
    }
    if extra_claims:
        payload.update(extra_claims)
    return jwt.encode(payload, settings.secret_key, algorithm=settings.algorithm), expire_seconds


def decode_token(token: str, expected_type: str) -> dict[str, Any]:
    """Decodes a JWT and checks its ``type`` claim.

    Raises:
        InvalidTokenError: Malformed, expired, or wrong-type token.
    """
    settings = get_settings()
    try:
        payload = jwt.decode(
            token, settings.secret_key, algorithms=[settings.algorithm],
            options={"require": ["exp", "iat", "sub"]},
        )
    except JWTError as exc:
        logger.warning("JWT decode failed: %s", exc)
        raise InvalidTokenError("Token is invalid or has expired.") from exc

    if payload.get("type") != expected_type:
        raise InvalidTokenError(f"Token type is not '{expected_type}'.")
    return payload


def token_user_id(payload: dict[str, Any]) -> int:
    """Immutable account binding; email-only legacy sessions must sign in again."""
    user_id = payload.get("uid")
    if type(user_id) is not int or user_id < 1:
        raise InvalidTokenError("Token predates account identity binding. Please sign in again.")
    return user_id


def decode_access_token(token: str) -> dict[str, Any]:
    """Decodes and validates a JWT access token (``type: "access"``)."""
    return decode_token(token, "access")


def decode_refresh_token(token: str) -> dict[str, Any]:
    """Decodes and validates a JWT refresh token (``type: "refresh"``)."""
    return decode_token(token, "refresh")
