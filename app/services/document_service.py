"""Stored source documents: save uploads, run/retry OCR, link to invoices.

Files live under ``UPLOAD_DIR/<owner_id>/<uuid><ext>``; metadata, recognised
text and extracted fields live in the ``documents`` table so a scan can be
reviewed later, retried after a failure, or traced from the invoice it produced.
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.exceptions import AppError, ConflictError, NotFoundError, ServiceUnavailableError
from app.models.document import Document, DocumentStatus
from app.models.invoice import Invoice
from app.schemas.document import DocumentResponse, DocumentSummary
from app.services import ocr_service

logger = logging.getLogger(__name__)


def _upload_root() -> Path:
    root = Path(get_settings().upload_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _safe_suffix(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    return suffix if suffix and len(suffix) <= 8 and suffix[1:].isalnum() else ""


async def _get_owned(db: AsyncSession, document_id: int, owner_id: int) -> Document:
    document = (await db.execute(select(Document).where(Document.id == document_id))).scalar_one_or_none()
    if document is None or document.owner_id != owner_id:
        raise NotFoundError("Document", document_id)
    return document


def file_path(document: Document) -> Path:
    """Absolute path of the stored file."""
    return _upload_root() / document.storage_path


async def store_upload(
    db: AsyncSession,
    *,
    owner_id: int,
    uploaded_by_id: int,
    filename: str,
    content_type: str | None,
    data: bytes,
) -> tuple[Document, bool]:
    """Saves an upload to disk and records it.

    Returns:
        ``(document, is_duplicate)`` — when the same bytes were uploaded before
        by this workspace, the existing record is returned and nothing is written.
    """
    digest = hashlib.sha256(data).hexdigest()
    existing = (
        await db.execute(select(Document).where(Document.owner_id == owner_id, Document.sha256 == digest))
    ).scalar_one_or_none()
    if existing is not None:
        logger.info("Duplicate upload for owner %d matches document id=%d.", owner_id, existing.id)
        return existing, True

    relative = Path(str(owner_id)) / f"{uuid.uuid4().hex}{_safe_suffix(filename)}"
    target = _upload_root() / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)

    document = Document(
        owner_id=owner_id,
        uploaded_by_id=uploaded_by_id,
        filename=filename[:255],
        content_type=content_type,
        size_bytes=len(data),
        sha256=digest,
        storage_path=relative.as_posix(),
        status=DocumentStatus.PENDING,
    )
    db.add(document)
    await db.flush()
    logger.info("Stored document id=%d (%s, %d bytes) for owner %d.", document.id, filename, len(data), owner_id)
    return document, False


def run_ocr(document: Document, data: bytes, engine: Any, **options: Any) -> dict[str, Any]:
    """Runs the OCR pipeline on stored bytes and records the outcome on the document.

    Returns the response-shaped dict (pages, text, fields) so the endpoint can
    serve it directly.  Raises the pipeline's AppError after recording ``failed``.
    """
    try:
        result = ocr_service.extract_document(data, document.filename, engine, **options)
        fields = ocr_service.extract_invoice_fields(result.full_text)
    except AppError as exc:
        document.status = DocumentStatus.FAILED
        document.error = f"{exc.error_code}: {exc.message}"
        document.processed_at = datetime.now(UTC)
        raise
    except Exception as exc:  # engine crash — keep the file for a retry
        document.status = DocumentStatus.FAILED
        document.error = f"{type(exc).__name__}: {exc}"[:2000]
        document.processed_at = datetime.now(UTC)
        logger.exception("OCR engine failed on document id=%d.", document.id)
        raise ServiceUnavailableError(f"OCR engine failed: {exc}. The upload was kept; retry later.") from exc

    document.status = DocumentStatus.PROCESSED
    document.error = None
    document.engine = result.engine
    document.page_count = len(result.pages)
    document.full_text = result.full_text
    document.extracted_fields = asdict(fields)
    document.processed_at = datetime.now(UTC)
    return {"document": result, "fields": fields}


async def list_documents(db: AsyncSession, owner_id: int) -> list[DocumentSummary]:
    rows = (
        await db.execute(select(Document).where(Document.owner_id == owner_id).order_by(Document.created_at.desc()))
    ).scalars().all()
    return [DocumentSummary.model_validate(d) for d in rows]


async def get_document(db: AsyncSession, document_id: int, owner_id: int) -> DocumentResponse:
    return DocumentResponse.model_validate(await _get_owned(db, document_id, owner_id))


async def read_file(db: AsyncSession, document_id: int, owner_id: int) -> tuple[Document, bytes]:
    document = await _get_owned(db, document_id, owner_id)
    path = file_path(document)
    if not path.is_file():
        raise NotFoundError("Document file", document_id)
    return document, path.read_bytes()


async def delete_document(db: AsyncSession, document_id: int, owner_id: int) -> None:
    document = await _get_owned(db, document_id, owner_id)
    if document.invoice_id is not None:
        raise ConflictError(
            f"Document '{document.filename}' is linked to invoice id {document.invoice_id}; unlink it first."
        )
    path = file_path(document)
    await db.delete(document)
    await db.flush()
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not remove file %s for deleted document id=%d.", path, document_id)
    logger.info("Deleted document id=%d.", document_id)


async def link_invoice(db: AsyncSession, document_id: int, owner_id: int, invoice: Invoice) -> Document:
    """Associates a stored document with the invoice created from it.

    Raises:
        ConflictError: The document already produced a different invoice.
    """
    document = await _get_owned(db, document_id, owner_id)
    if document.invoice_id is not None and document.invoice_id != invoice.id:
        raise ConflictError(
            f"Document '{document.filename}' already produced invoice id {document.invoice_id}."
        )
    document.invoice_id = invoice.id
    invoice.document_id = document.id
    await db.flush()
    return document
