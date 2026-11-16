"""ORM model for uploaded source documents (scanned invoices sent to OCR)."""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    Enum,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class DocumentStatus(str, enum.Enum):
    """Processing state of an uploaded document.

    Attributes:
        PENDING: Stored, OCR not yet run (or running).
        PROCESSED: OCR finished; text and extracted fields are available.
        FAILED: OCR raised; ``error`` holds the reason and the file is kept for retry.
    """

    PENDING = "pending"
    PROCESSED = "processed"
    FAILED = "failed"


class Document(Base):
    """A file uploaded for invoice intake, kept on disk and tracked here.

    Attributes:
        id: Auto-incremented primary key.
        owner_id: Workspace owner the document belongs to.
        uploaded_by_id: User who uploaded it (may be a member).
        filename: Original filename.
        content_type: MIME type as sent by the client.
        size_bytes: File size.
        sha256: Content hash — unique per owner so the same file is not stored twice.
        storage_path: Path relative to ``UPLOAD_DIR``.
        status: ``pending`` / ``processed`` / ``failed``.
        engine: OCR backend that produced the result.
        page_count: Pages recognised.
        full_text: Recognised text (all pages).
        extracted_fields: The GST field hints as returned by the OCR endpoint.
        error: Failure reason when ``status`` is ``failed``.
        invoice_id: The invoice created from this document, once linked.
        created_at: Upload time.
        processed_at: Time of the last successful or failed OCR run.
    """

    __tablename__ = "documents"
    __table_args__ = (UniqueConstraint("owner_id", "sha256", name="uq_documents_owner_sha256"),)

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    owner_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    uploaded_by_id: Mapped[int] = mapped_column(Integer, nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    content_type: Mapped[str | None] = mapped_column(String(100), nullable=True)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    storage_path: Mapped[str] = mapped_column(String(500), nullable=False)
    status: Mapped[DocumentStatus] = mapped_column(
        Enum(DocumentStatus), default=DocumentStatus.PENDING, nullable=False, index=True
    )
    engine: Mapped[str | None] = mapped_column(String(50), nullable=True)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    full_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    extracted_fields: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    retrieval_index: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    invoice_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("invoices.id", ondelete="SET NULL"), nullable=True, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def __repr__(self) -> str:
        return f"<Document id={self.id} file={self.filename!r} status={self.status.value}>"
