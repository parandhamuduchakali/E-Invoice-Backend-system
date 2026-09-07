"""The encryption the NIC e-invoice API requires on every call.

The portal does not accept plaintext JSON.  Two layers are involved:

1. **Authentication.** The client invents a random 32-byte *app key*, puts it
   in the login payload, and encrypts that payload with the government's RSA
   public key (``RSA/ECB/PKCS1Padding``).  The portal answers with a session
   encryption key (``Sek``) encrypted under the app key with AES-256-ECB, so
   only the holder of the app key can read it.

2. **Every subsequent call.** The request body is AES-256-ECB encrypted under
   the ``Sek``, base64-encoded, and sent as ``{"Data": "..."}``.  The response
   ``Data`` comes back the same way.

ECB and PKCS#1 v1.5 are both weak choices, and neither is ours: the portal
specifies them, and a client that uses anything else is simply not understood.
The transport is HTTPS, which is what actually protects the exchange. The
padding is PKCS#7 in all cases.
"""

from __future__ import annotations

import base64
import json
import os
from typing import Any

from cryptography.hazmat.primitives import padding as sym_padding
from cryptography.hazmat.primitives.asymmetric import padding as asym_padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.serialization import load_der_public_key, load_pem_public_key
from cryptography.x509 import load_der_x509_certificate, load_pem_x509_certificate

APP_KEY_BYTES = 32  # AES-256


def new_app_key() -> bytes:
    """A fresh random app key for one authentication exchange."""
    return os.urandom(APP_KEY_BYTES)


def load_public_key(material: bytes) -> Any:
    """Reads the portal's public key from whatever form NIC published it in.

    NIC distributes the key as a ``.pem`` certificate in some places and as a
    bare DER/PEM public key in others, so all four combinations are tried
    before giving up.

    Args:
        material: The file's raw bytes.

    Returns:
        A public key object usable with :func:`rsa_encrypt`.

    Raises:
        ValueError: When the bytes are not any recognised key or certificate.
    """
    for loader in (load_pem_public_key, load_der_public_key):
        try:
            return loader(material)
        except Exception:  # noqa: BLE001  # nosec B112
            continue  # each loader reads one format; try the next
    for loader in (load_pem_x509_certificate, load_der_x509_certificate):
        try:
            return loader(material).public_key()
        except Exception:  # noqa: BLE001  # nosec B112
            continue
    raise ValueError("Not a readable public key or certificate (tried PEM/DER, key and certificate).")


def rsa_encrypt(public_key: Any, plaintext: bytes) -> str:
    """RSA/ECB/PKCS1Padding, base64-encoded — the portal's login envelope."""
    return base64.b64encode(public_key.encrypt(plaintext, asym_padding.PKCS1v15())).decode("ascii")


def aes_encrypt(key: bytes, plaintext: bytes) -> str:
    """AES-256-ECB with PKCS#7 padding, base64-encoded."""
    padder = sym_padding.PKCS7(algorithms.AES.block_size).padder()
    padded = padder.update(plaintext) + padder.finalize()
    # ECB is the portal's requirement, not ours (see the module docstring).
    encryptor = Cipher(algorithms.AES(key), modes.ECB()).encryptor()  # noqa: S305  # nosec B305
    return base64.b64encode(encryptor.update(padded) + encryptor.finalize()).decode("ascii")


def aes_decrypt(key: bytes, ciphertext_b64: str) -> bytes:
    """Reverses :func:`aes_encrypt`.

    Raises:
        ValueError: When the input is not valid base64, not a whole number of
            AES blocks, or the padding does not check out — all of which mean
            the key is wrong or the response was truncated.
    """
    try:
        raw = base64.b64decode(ciphertext_b64)
    except Exception as exc:  # noqa: BLE001
        raise ValueError("Response payload is not valid base64.") from exc

    decryptor = Cipher(algorithms.AES(key), modes.ECB()).decryptor()  # noqa: S305  # nosec B305
    try:
        padded = decryptor.update(raw) + decryptor.finalize()
        unpadder = sym_padding.PKCS7(algorithms.AES.block_size).unpadder()
        return unpadder.update(padded) + unpadder.finalize()
    except Exception as exc:  # noqa: BLE001
        raise ValueError("Could not decrypt the response — wrong key or truncated payload.") from exc


def encrypt_json(key: bytes, payload: dict[str, Any]) -> str:
    """Serialises and encrypts a request body for the portal."""
    return aes_encrypt(key, json.dumps(payload, separators=(",", ":")).encode("utf-8"))


def decrypt_json(key: bytes, ciphertext_b64: str) -> Any:
    """Decrypts and parses a response body from the portal.

    Raises:
        ValueError: Undecryptable (see :func:`aes_decrypt`) or not JSON.
    """
    raw = aes_decrypt(key, ciphertext_b64)
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Decrypted response was not JSON.") from exc
