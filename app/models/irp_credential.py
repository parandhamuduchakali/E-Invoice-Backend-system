"""ORM model for a workspace's own Invoice Registration Portal credentials."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class IrpCredential(Base):
    """Portal credentials belonging to one workspace.

    ``IRP_*`` settings configure the portal for the whole deployment, which is
    right for one company and wrong the moment the admin/manager workspace
    model is used to serve several: each seller files under its own GSTIN with
    its own GSP login. A row here overrides the deployment settings for that
    workspace; a workspace without one falls back to them.

    The password and client secret are stored encrypted with
    :mod:`app.core.crypto_at_rest`, never in clear. The public key is NIC's,
    not a secret, and is stored as the PEM text rather than a file path because
    a path means nothing across containers.

    Attributes:
        workspace_id: The owner (manager/admin) this belongs to; one per workspace.
        base_url: Portal root — sandbox or production.
        client_id: GSP / API client id.
        client_secret_enc: Client secret, encrypted at rest.
        username: Portal API user for the taxpayer.
        password_enc: Portal API password, encrypted at rest.
        gstin: The GSTIN these credentials act for; must match the seller's.
        public_key_pem: NIC's public key or certificate, PEM.
        updated_by_id: Who last set these.
        created_at / updated_at: Bookkeeping.
    """

    __tablename__ = "irp_credentials"

    id: Mapped[int] = mapped_column(primary_key=True)
    workspace_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, unique=True, index=True
    )
    base_url: Mapped[str] = mapped_column(String(255), nullable=False)
    client_id: Mapped[str] = mapped_column(String(255), nullable=False)
    client_secret_enc: Mapped[str] = mapped_column(Text, nullable=False)
    username: Mapped[str] = mapped_column(String(255), nullable=False)
    password_enc: Mapped[str] = mapped_column(Text, nullable=False)
    gstin: Mapped[str] = mapped_column(String(15), nullable=False)
    public_key_pem: Mapped[str] = mapped_column(Text, nullable=False)
    updated_by_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), onupdate=func.now(), nullable=True
    )

    def __repr__(self) -> str:
        return f"<IrpCredential workspace_id={self.workspace_id} gstin={self.gstin}>"
