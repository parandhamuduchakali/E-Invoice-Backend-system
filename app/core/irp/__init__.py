"""Invoice Registration Portal clients and the factory that picks one.

``IRP_BACKEND`` decides which client the application runs with:

* ``mock`` (default) — :class:`~app.core.irp.mock.MockIrpClient`, an in-process
  simulator. The submission path is fully exercised, the IRN it returns is the
  real one for the document, and nothing leaves the machine. Its signatures are
  not signatures; see that module.
* ``nic`` — :class:`~app.core.irp.nic.NicIrpClient`, the real portal. Needs
  credentials and NIC's public key, and refuses to start without them.

One client is built per process and reused (the NIC client holds an auth token
and a connection pool), so :func:`get_irp_client` is a cached factory rather
than a per-request dependency.
"""

from __future__ import annotations

import logging

from app.config import get_settings
from app.core.irp.base import (
    CANCEL_REASONS,
    CANCEL_WINDOW_HOURS,
    IrpCancellation,
    IrpClient,
    IrpConfigurationError,
    IrpError,
    IrpRegistration,
    IrpRejectedError,
    IrpUnavailableError,
)
from app.core.irp.mock import MockIrpClient

logger = logging.getLogger(__name__)

__all__ = [
    "CANCEL_REASONS",
    "CANCEL_WINDOW_HOURS",
    "IrpCancellation",
    "IrpClient",
    "IrpConfigurationError",
    "IrpError",
    "IrpRegistration",
    "IrpRejectedError",
    "IrpUnavailableError",
    "MockIrpClient",
    "get_irp_client",
    "reset_irp_client",
]

_client: IrpClient | None = None


def get_irp_client() -> IrpClient:
    """The process-wide IRP client, built on first use.

    Returns:
        A client matching ``IRP_BACKEND``.

    Raises:
        IrpConfigurationError: ``IRP_BACKEND=nic`` with incomplete settings.
    """
    global _client
    if _client is not None:
        return _client

    settings = get_settings()
    if settings.irp_backend == "nic":
        from app.core.irp.nic import NicIrpClient  # imported lazily: needs httpx + a key file

        _client = NicIrpClient(
            base_url=settings.irp_base_url,
            client_id=settings.irp_client_id,
            client_secret=settings.irp_client_secret,
            username=settings.irp_username,
            password=settings.irp_password,
            gstin=settings.irp_gstin,
            public_key_path=settings.irp_public_key_path,
            timeout_seconds=settings.irp_timeout_seconds,
            max_attempts=settings.irp_max_attempts,
        )
        logger.info("IRP backend: NIC at %s for GSTIN %s.", settings.irp_base_url, settings.irp_gstin)
    else:
        _client = MockIrpClient()
        logger.warning(
            "IRP backend: mock. Submissions are simulated in-process and the signatures it "
            "returns are not NIC signatures. Set IRP_BACKEND=nic to file for real."
        )
    return _client


async def reset_irp_client() -> None:
    """Closes and forgets the cached client (shutdown, and between tests)."""
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None
