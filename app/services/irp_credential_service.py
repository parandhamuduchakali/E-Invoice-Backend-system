"""A workspace's own Invoice Registration Portal credentials.

The deployment-wide ``IRP_*`` settings serve one company. A row in
``irp_credentials`` lets a workspace file under its own GSTIN with its own GSP
login instead, which is what a multi-tenant deployment needs. Secrets are
encrypted at rest and never returned in clear — the read model shows the tail
of each so the owner can recognise what is stored.
"""

from __future__ import annotations

import logging
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import crypto_at_rest, gst
from app.core.irp import crypto as irp_crypto
from app.exceptions import BusinessRuleError, NotFoundError
from app.models.irp_credential import IrpCredential
from app.models.user import User
from app.schemas.gst import IrpCredentialsRequest, IrpCredentialsResponse

logger = logging.getLogger(__name__)


async def get(db: AsyncSession, workspace_id: int) -> IrpCredential | None:
    """The workspace's credentials row, or None when it uses the deployment's."""
    return (
        await db.execute(select(IrpCredential).where(IrpCredential.workspace_id == workspace_id))
    ).scalar_one_or_none()


def to_response(row: IrpCredential | None) -> IrpCredentialsResponse:
    """The read model: everything but the secrets, and the secrets masked."""
    if row is None:
        return IrpCredentialsResponse(configured=False)
    try:
        secret_tail = crypto_at_rest.mask(crypto_at_rest.decrypt(row.client_secret_enc))
        password_tail = crypto_at_rest.mask(crypto_at_rest.decrypt(row.password_enc))
        decryptable = True
    except crypto_at_rest.CipherError:
        # SECRET_KEY was rotated since these were stored. Say so rather than
        # pretend they still work.
        secret_tail = password_tail = None
        decryptable = False
    return IrpCredentialsResponse(
        configured=True,
        decryptable=decryptable,
        base_url=row.base_url,
        client_id=row.client_id,
        client_secret_masked=secret_tail,
        username=row.username,
        password_masked=password_tail,
        gstin=row.gstin,
        public_key_present=bool(row.public_key_pem),
        updated_at=row.updated_at or row.created_at,
    )


async def upsert(
    db: AsyncSession, workspace_id: int, payload: IrpCredentialsRequest, *, actor_id: int
) -> IrpCredential:
    """Creates or replaces the workspace's credentials.

    The public key is parsed before anything is stored, so a pasted file that
    is not a key fails here with a clear message rather than on the first
    submission.

    Raises:
        BusinessRuleError: Invalid GSTIN, or an unreadable public key.
    """
    try:
        gstin = gst.validate_gstin(payload.gstin)
    except ValueError as exc:
        raise BusinessRuleError(str(exc)) from exc

    # The portal issues an IRN under the GSTIN that signs in. Storing another
    # taxpayer's here means every submission comes back 2148 while the status
    # endpoint still reports the workspace as live — a failure that looks like
    # the portal's and is not. The workspace id is the owner's user id.
    owner_gstin = (
        await db.execute(select(User.gstin).where(User.id == workspace_id))
    ).scalar_one_or_none()
    if owner_gstin and gstin != owner_gstin.upper():
        raise BusinessRuleError(
            f"These credentials are for GSTIN {gstin}, but this workspace's seller profile is "
            f"{owner_gstin.upper()}. The portal only issues an IRN under the GSTIN that signs in."
        )
    try:
        irp_crypto.load_public_key(payload.public_key_pem.encode("utf-8"))
    except ValueError as exc:
        raise BusinessRuleError(f"The public key could not be read: {exc}") from exc

    row = await get(db, workspace_id)
    if row is None:
        row = IrpCredential(workspace_id=workspace_id)
        db.add(row)

    row.base_url = payload.base_url.rstrip("/")
    row.client_id = payload.client_id.strip()
    row.client_secret_enc = crypto_at_rest.encrypt(payload.client_secret)
    row.username = payload.username.strip()
    row.password_enc = crypto_at_rest.encrypt(payload.password)
    row.gstin = gstin
    row.public_key_pem = payload.public_key_pem.strip()
    row.updated_by_id = actor_id
    row.updated_at = datetime.now().astimezone()
    await db.flush()
    logger.info("Workspace %d set its own IRP credentials for GSTIN %s.", workspace_id, gstin)
    return row


async def remove(db: AsyncSession, workspace_id: int) -> None:
    """Deletes the workspace's credentials; it falls back to the deployment's.

    Raises:
        NotFoundError: Nothing was configured.
    """
    row = await get(db, workspace_id)
    if row is None:
        raise NotFoundError("IRP credentials for workspace", workspace_id)
    await db.delete(row)
    await db.flush()
    logger.info("Workspace %d removed its own IRP credentials.", workspace_id)
