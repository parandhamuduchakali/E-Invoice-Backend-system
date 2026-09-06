"""Stored source documents: save uploads, run/retry OCR, link to invoices.

Files live under ``UPLOAD_DIR/<owner_id>/<uuid><ext>``; metadata, recognised
text and extracted fields live in the ``documents`` table so a scan can be
reviewed later, retried after a failure, or traced from the invoice it produced.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.config import get_settings
from app.core import metrics
from app.core.storage import get_storage
from app.database import AsyncSessionLocal
from app.exceptions import (
    AppError,
    BadRequestError,
    ConflictError,
    NotFoundError,
    ServiceUnavailableError,
)
from app.models.document import Document, DocumentStatus
from app.models.invoice import Invoice
from app.schemas.document import DocumentResponse, DocumentSummary
from app.services import ocr_service

logger = logging.getLogger(__name__)


def _safe_suffix(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    return suffix if suffix and len(suffix) <= 8 and suffix[1:].isalnum() else ""


async def _get_owned(db: AsyncSession, document_id: int, owner_id: int) -> Document:
    document = (await db.execute(select(Document).where(Document.id == document_id))).scalar_one_or_none()
    if document is None or document.owner_id != owner_id:
        raise NotFoundError("Document", document_id)
    return document


def storage_key(document: Document) -> str:
    """The key this document's bytes are stored under.

    Opaque on purpose: with ``STORAGE_BACKEND=s3`` there is no local path, so
    nothing outside :mod:`app.core.storage` may assume one.
    """
    return document.storage_path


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

    The stored content type comes from the file's own magic bytes, never from
    the browser-supplied ``Content-Type``: the download endpoint serves that
    value back, so trusting the client here would let someone store an HTML or
    SVG payload and have it rendered as active content later.

    Returns:
        ``(document, is_duplicate)`` — when the same bytes were uploaded before
        by this workspace, the existing record is returned and nothing is written.

    Raises:
        BadRequestError: When the bytes are not a PDF or a supported image.
    """
    sniffed = ocr_service.sniff_content_type(data)
    if sniffed is None:
        raise BadRequestError(
            "The uploaded file is not a PDF or a supported image "
            "(PNG, JPEG, TIFF, BMP, WebP)."
        )
    if content_type and content_type.split(";")[0].strip().lower() != sniffed:
        logger.info(
            "Upload declared content type %r but its bytes are %s; storing the sniffed type.",
            content_type, sniffed,
        )

    digest = hashlib.sha256(data).hexdigest()
    existing = (
        await db.execute(select(Document).where(Document.owner_id == owner_id, Document.sha256 == digest))
    ).scalar_one_or_none()
    if existing is not None:
        logger.info("Duplicate upload for owner %d matches document id=%d.", owner_id, existing.id)
        return existing, True

    key = (Path(str(owner_id)) / f"{uuid.uuid4().hex}{_safe_suffix(filename)}").as_posix()
    await get_storage().write(key, data)

    document = Document(
        owner_id=owner_id,
        uploaded_by_id=uploaded_by_id,
        filename=filename[:255],
        content_type=sniffed,
        size_bytes=len(data),
        sha256=digest,
        storage_path=key,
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
        fields = ocr_service.extract_invoice_fields(result.full_text, pages=result.pages)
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


# Error codes that mean the document will never parse, however many times it is
# tried: the bytes are not a readable PDF, the PDF is encrypted, the file is too
# large. Retrying those burns CPU on a scan that cannot improve. Anything else —
# an engine crash, a resource problem — is worth another attempt.
PERMANENT_ERROR_CODES = frozenset({"BAD_REQUEST", "PAYLOAD_TOO_LARGE"})


@dataclass(frozen=True)
class OcrOutcome:
    """How a background OCR attempt ended.

    Attributes:
        status: The document's terminal status — ``processed`` or ``failed``.
        retryable: True when another attempt could plausibly succeed. The
            worker uses this to decide whether to let arq retry; a permanent
            failure is left for a human to look at instead.
    """

    status: str
    retryable: bool


# OCR is CPU-bound and each job pins a worker thread for tens of seconds, so
# the number running at once is capped rather than left to grow with traffic.
_ocr_slots: asyncio.Semaphore | None = None


def _slots() -> asyncio.Semaphore:
    global _ocr_slots
    if _ocr_slots is None:
        _ocr_slots = asyncio.Semaphore(max(1, get_settings().ocr_max_concurrent_jobs))
    return _ocr_slots


async def process_document(document_id: int, owner_id: int, engine: Any, **options: Any) -> OcrOutcome:
    """Runs OCR for a stored document outside the request that uploaded it.

    Opens its own session, because the uploading request's session is closed
    long before this runs.  Never raises: the outcome — processed, or failed
    with a reason — is recorded on the document, which is the job record the
    client polls.

    Returns:
        An :class:`OcrOutcome`. The worker acts on ``retryable``; the
        single-process path ignores it, because there is nothing to retry with.
    """
    async with _slots():
        async with AsyncSessionLocal() as session:
            document = (
                await session.execute(select(Document).where(Document.id == document_id))
            ).scalar_one_or_none()
            if document is None or document.owner_id != owner_id:
                logger.warning("Background OCR: document id=%s vanished before it ran.", document_id)
                return OcrOutcome("missing", retryable=False)

            try:
                data = await get_storage().read(storage_key(document))
            except FileNotFoundError:
                document.status = DocumentStatus.FAILED
                document.error = "The stored file is missing."
                document.processed_at = datetime.now(UTC)
                await session.commit()
                # Nothing to re-read; retrying cannot conjure the bytes back.
                return OcrOutcome(DocumentStatus.FAILED.value, retryable=False)

            retryable = False
            metrics.ocr_started()
            started = time.perf_counter()
            try:
                await run_in_threadpool(run_ocr, document, data, engine, **options)
            except AppError as exc:
                # run_ocr already recorded FAILED and the reason on the document.
                retryable = exc.error_code not in PERMANENT_ERROR_CODES
                logger.info(
                    "Background OCR failed for document id=%d (%s, %s).",
                    document_id, exc.error_code, "retryable" if retryable else "permanent",
                )
            except Exception:
                retryable = True
                logger.exception("Background OCR crashed for document id=%d.", document_id)
            finally:
                await session.commit()
                metrics.ocr_finished()

            outcome = OcrOutcome(document.status.value, retryable)
            metrics.observe_ocr(outcome.status, time.perf_counter() - started)
            return outcome


async def status_of(document_id: int) -> str:
    """The document's current status, read in its own session.

    Used by the worker to report the outcome as the job result, after
    :func:`process_document` has committed and closed its session.
    """
    async with AsyncSessionLocal() as session:
        status = (
            await session.execute(select(Document.status).where(Document.id == document_id))
        ).scalar_one_or_none()
    return status.value if status is not None else "missing"


async def reset_orphaned_documents(db: AsyncSession) -> int:
    """Fails documents left ``pending`` by a process that died mid-run.

    Background OCR lives in the worker process, so a restart abandons whatever
    was in flight.  Without this those documents stay ``pending`` for ever and
    the UI polls them until the user gives up; marking them failed lets the
    retry button do its job.

    Returns:
        How many documents were released.
    """
    result = await db.execute(
        update(Document)
        .where(Document.status == DocumentStatus.PENDING)
        .values(
            status=DocumentStatus.FAILED,
            error="Processing was interrupted by a server restart. Retry the document.",
            processed_at=datetime.now(UTC),
        )
    )
    released = result.rowcount or 0
    if released:
        logger.warning("Released %d document(s) stuck in 'pending' after a restart.", released)
    return released


async def list_documents(db: AsyncSession, owner_id: int) -> list[DocumentSummary]:
    rows = (
        await db.execute(select(Document).where(Document.owner_id == owner_id).order_by(Document.created_at.desc()))
    ).scalars().all()
    return [DocumentSummary.model_validate(d) for d in rows]


async def get_document(db: AsyncSession, document_id: int, owner_id: int) -> DocumentResponse:
    return DocumentResponse.model_validate(await _get_owned(db, document_id, owner_id))


async def read_file(db: AsyncSession, document_id: int, owner_id: int) -> tuple[Document, bytes]:
    document = await _get_owned(db, document_id, owner_id)
    try:
        return document, await get_storage().read(storage_key(document))
    except FileNotFoundError:
        raise NotFoundError("Document file", document_id) from None


async def delete_document(db: AsyncSession, document_id: int, owner_id: int) -> None:
    document = await _get_owned(db, document_id, owner_id)
    if document.invoice_id is not None:
        raise ConflictError(
            f"Document '{document.filename}' is linked to invoice id {document.invoice_id}; unlink it first."
        )
    key = storage_key(document)
    await db.delete(document)
    await db.flush()
    # After the row is gone: an orphaned object costs storage, an orphaned row
    # pointing at nothing breaks every read of it.
    await get_storage().delete(key)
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
