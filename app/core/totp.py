"""Time-based one-time passwords (RFC 6238) for the second login factor.

Implemented directly rather than pulling in a library: the algorithm is
thirty lines of HMAC, and every authenticator app — Google Authenticator,
Authy, 1Password, Aegis — implements exactly this, with SHA-1, six digits and a
thirty-second step. Anything more configurable would just be more to get wrong.

Verification accepts the previous and next step as well as the current one,
so a phone whose clock is up to thirty seconds off still works. Replays are
prevented one level up: :mod:`app.services.mfa_service` refuses a code whose
step has already been accepted for that user.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import struct
import time
from urllib.parse import quote

DIGITS = 6
STEP_SECONDS = 30
#: Steps either side of "now" that are accepted.
WINDOW = 1
#: Recovery codes: how many are issued, and their length in characters.
RECOVERY_CODE_COUNT = 8
RECOVERY_CODE_LENGTH = 10
_RECOVERY_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"  # no 0/o/1/l/i — read aloud safely


def new_secret() -> str:
    """A fresh 160-bit seed, base32 encoded the way authenticator apps expect."""
    return base64.b32encode(secrets.token_bytes(20)).decode("ascii").rstrip("=")


def _code_at(secret: str, step: int) -> str:
    key = base64.b32decode(secret + "=" * (-len(secret) % 8), casefold=True)
    digest = hmac.new(key, struct.pack(">Q", step), hashlib.sha1).digest()  # noqa: S324  # nosec B324
    offset = digest[-1] & 0x0F
    number = struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF
    return str(number % 10**DIGITS).zfill(DIGITS)


def current_step(now: float | None = None) -> int:
    """The 30-second step a timestamp falls in."""
    return int((time.time() if now is None else now) // STEP_SECONDS)


def code(secret: str, now: float | None = None) -> str:
    """The code an authenticator shows right now. Used by tests and enrolment."""
    return _code_at(secret, current_step(now))


def verify(secret: str, candidate: str, now: float | None = None) -> int | None:
    """Checks a submitted code against the current step and its neighbours.

    Returns:
        The step the code matched, so the caller can refuse a replay of the
        same step — or None when it matched nothing.
    """
    cleaned = "".join(ch for ch in candidate if ch.isdigit())
    if len(cleaned) != DIGITS:
        return None
    centre = current_step(now)
    for step in range(centre - WINDOW, centre + WINDOW + 1):
        if hmac.compare_digest(_code_at(secret, step), cleaned):
            return step
    return None


def otpauth_url(secret: str, *, account: str, issuer: str) -> str:
    """The URL an authenticator app enrols from (usually shown as a QR code)."""
    label = quote(f"{issuer}:{account}", safe="")
    return (
        f"otpauth://totp/{label}?secret={secret}&issuer={quote(issuer, safe='')}"
        f"&algorithm=SHA1&digits={DIGITS}&period={STEP_SECONDS}"
    )


def new_recovery_codes() -> list[str]:
    """One-time codes for when the phone is lost. Shown once, stored hashed."""
    return [
        "".join(secrets.choice(_RECOVERY_ALPHABET) for _ in range(RECOVERY_CODE_LENGTH))
        for _ in range(RECOVERY_CODE_COUNT)
    ]


def hash_recovery_code(code_text: str) -> str:
    """Recovery codes are stored like passwords: only their hash."""
    normalised = code_text.strip().lower().replace("-", "").replace(" ", "")
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()
