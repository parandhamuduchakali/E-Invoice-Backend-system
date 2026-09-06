"""Pydantic schemas for stored source documents."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel

from app.models.document import DocumentStatus


class DocumentSummary(BaseModel):
    """List-row representation of an uploaded document."""

    model_config = {"from_attributes": True}

    id: int
    filename: str
    content_type: str | None
    size_bytes: int
    status: DocumentStatus
    engine: str | None
    page_count: int
    error: str | None
    invoice_id: int | None
    uploaded_by_id: int
    created_at: datetime
    processed_at: datetime | None


class DocumentResponse(DocumentSummary):
    """Full document including recognised text and extracted GST fields.

    Attributes:
        sha256: Content hash (identifies duplicate uploads).
        full_text: Recognised text of all pages.
        extracted_fields: Field hints exactly as ``/ocr/extract`` returns them.
        duplicate: True when this upload matched an existing stored file and
            the existing record was returned instead of storing a second copy.
    """

    sha256: str
    full_text: str | None
    extracted_fields: dict[str, Any] | None
    duplicate: bool = False
