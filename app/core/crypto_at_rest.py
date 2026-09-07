"""Symmetric encryption for secrets that have to live in the database.

Two things need it: a user's TOTP seed, and a workspace's IRP portal password
and client secret. Neither can be hashed — both have to be read back — and
neither should be readable by whoever gets a copy of the database.

The key is derived from ``SECRET_KEY``, which the deployment already has to
protect. That is a deliberate choice over a second secret: one more value to
rotate and lose is not more security, and a leaked ``SECRET_KEY`` already lets
an attacker mint any session they like. Rotating ``SECRET_KEY`` therefore
invalidates every stored ciphertext as well as every token; :func:`decrypt`
raises :class:`CipherError` and the owner re-enters the value.

Fernet (AES-128-CBC + HMAC-SHA256, versioned, with a timestamp) is used
because it is the boring, authenticated, hard-to-misuse primitive in the
``cryptography`` package this project already depends on.
"""

from __future__ import annotations

import base64
import hashlib

from cryptography.fernet import Fernet, InvalidToken

from app.config import get_settings

# Distinguishes this key from anything else derived from SECRET_KEY, so the
# same master secret can never yield the same key for two purposes.
_PURPOSE = b"einvoice.at-rest.v1"


class CipherError(ValueError):
    """The ciphertext could not be decrypted — wrong key, or tampered."""


def _fernet() -> Fernet:
    material = hashlib.sha256(_PURPOSE + get_settings().secret_key.encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(material))


def encrypt(plaintext: str) -> str:
    """Encrypts a string for storage. The result is URL-safe base64 text."""
    return _fernet().encrypt(plaintext.encode("utf-8")).decode("ascii")


def decrypt(ciphertext: str) -> str:
    """Reverses :func:`encrypt`.

    Raises:
        CipherError: When the value was encrypted under a different
            ``SECRET_KEY`` or has been altered.
    """
    try:
        return _fernet().decrypt(ciphertext.encode("ascii")).decode("utf-8")
    except (InvalidToken, ValueError) as exc:
        raise CipherError(
            "Stored secret could not be decrypted. If SECRET_KEY was rotated, the value has "
            "to be entered again."
        ) from exc


def mask(secret: str | None, *, keep: int = 4) -> str | None:
    """Shows the tail of a secret so a user can recognise it without seeing it."""
    if not secret:
        return None
    if len(secret) <= keep:
        return "•" * len(secret)
    return "•" * 8 + secret[-keep:]
