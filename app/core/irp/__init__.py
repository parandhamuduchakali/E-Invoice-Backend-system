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
from typing import Any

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
    "get_irp_client_for_workspace",
    "reset_irp_client",
]

_client: IrpClient | None = None
# Per-workspace clients, keyed by (workspace id, credentials version). A row's
# updated_at is the version: change the credentials and the old client falls
# out of use on the next call.
_workspace_clients: dict[tuple[int, str], IrpClient] = {}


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


async def get_irp_client_for_workspace(db: Any, workspace_id: int) -> tuple[IrpClient, bool]:
    """The client a workspace files through, and whether it is that workspace's own.

    A workspace with a row in ``irp_credentials`` gets a NIC client built from
    it — its own GSTIN, its own GSP login. Any other workspace uses the
    deployment-wide client from ``IRP_*``.

    Returns:
        ``(client, workspace_specific)``.
    """
    from app.core import crypto_at_rest
    from app.services import irp_credential_service

    row = await irp_credential_service.get(db, workspace_id)
    if row is None:
        return get_irp_client(), False

    version = (row.updated_at or row.created_at).isoformat()
    key = (workspace_id, version)
    client = _workspace_clients.get(key)
    if client is None:
        from app.core.irp.nic import NicIrpClient

        settings = get_settings()
        client = NicIrpClient(
            base_url=row.base_url,
            client_id=row.client_id,
            client_secret=crypto_at_rest.decrypt(row.client_secret_enc),
            username=row.username,
            password=crypto_at_rest.decrypt(row.password_enc),
            gstin=row.gstin,
            public_key_pem=row.public_key_pem,
            timeout_seconds=settings.irp_timeout_seconds,
            max_attempts=settings.irp_max_attempts,
        )
        # Drop any older version for this workspace so its pool is released.
        for stale in [k for k in _workspace_clients if k[0] == workspace_id]:
            old = _workspace_clients.pop(stale)
            await old.aclose()
        _workspace_clients[key] = client
        logger.info("IRP backend for workspace %d: NIC at %s for GSTIN %s.", workspace_id, row.base_url, row.gstin)
    return client, True


async def reset_irp_client() -> None:
    """Closes and forgets the cached clients (shutdown, and between tests)."""
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None
    for client in _workspace_clients.values():
        await client.aclose()
    _workspace_clients.clear()
