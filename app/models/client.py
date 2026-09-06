"""ORM model for invoice clients (billing recipients)."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class Client(Base):
    """A billing contact that invoices are addressed to.

    Attributes:
        id: Auto-incremented primary key.
        owner_id: Foreign key linking this client to its owning user.
        name: Company or person name.
        email: Contact email address.
        phone: Optional phone number.
        address: Street address line.
        city: City name.
        state: State or province.
        zip_code: Postal / ZIP code.
        country: Country name.
        tax_id: VAT or tax identification number (non-GST use).
        created_at: UTC timestamp of record creation.

    GST buyer fields (mapped to ``BuyerDtls`` in the e-invoice schema):
        gstin: Recipient GSTIN — required for B2B supplies.
        legal_name: Legal name per PAN (``LglNm``); falls back to ``name``.
        trade_name: Trade name (``TrdNm``).
        state_code: 2-digit GST state code of the recipient (``Stcd``).
        place_of_supply: 2-digit state code where supply is made (``Pos``);
            defaults to ``state_code`` when not set.
        address / city / zip_code / phone / email map to
        ``Addr1`` / ``Loc`` / ``Pin`` / ``Ph`` / ``Em`` respectively.
    """

    __tablename__ = "clients"
    __table_args__ = (
        # A user may not register the same contact email twice; different
        # users may each have a client with the same email.
        UniqueConstraint("owner_id", "email", name="uq_clients_owner_email"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    owner_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    email: Mapped[str] = mapped_column(String(255), nullable=False)
    phone: Mapped[str | None] = mapped_column(String(50), nullable=True)
    address: Mapped[str | None] = mapped_column(String(500), nullable=True)
    city: Mapped[str | None] = mapped_column(String(100), nullable=True)
    state: Mapped[str | None] = mapped_column(String(100), nullable=True)
    zip_code: Mapped[str | None] = mapped_column(String(20), nullable=True)
    country: Mapped[str | None] = mapped_column(String(100), nullable=True)
    tax_id: Mapped[str | None] = mapped_column(String(100), nullable=True)

    # ── GST buyer details ───────────────────────────────────────────────
    gstin: Mapped[str | None] = mapped_column(String(15), nullable=True, index=True)
    legal_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    trade_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    state_code: Mapped[str | None] = mapped_column(String(2), nullable=True)
    place_of_supply: Mapped[str | None] = mapped_column(String(2), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    owner: Mapped[User] = relationship("User", back_populates="clients")  # type: ignore[name-defined]  # noqa: F821
    invoices: Mapped[list[Invoice]] = relationship(  # type: ignore[name-defined]  # noqa: F821
        "Invoice", back_populates="client"
    )

    def __repr__(self) -> str:
        return f"<Client id={self.id} name={self.name!r}>"
