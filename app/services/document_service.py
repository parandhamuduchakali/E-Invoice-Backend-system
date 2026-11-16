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
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi import UploadFile
from sqlalchemy import and_, delete, select, update
from sqlalchemy.exc import IntegrityError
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
    PayloadTooLargeError,
    ServiceUnavailableError,
)
from app.models.document import Document, DocumentStatus
from app.models.invoice import Invoice
from app.schemas.document import DocumentResponse, DocumentSummary
from app.schemas.ocr import normalise_extracted_fields
from app.services import ocr_service

logger = logging.getLogger(__name__)

#: Session factory for work that outlives the request that started it.
#:
#: Background OCR and the worker open their own sessions, so they cannot use the
#: caller's. Naming the factory here — rather than reaching for
#: ``AsyncSessionLocal`` directly — is what lets the test suite point this work
#: at the test database; without it, every background scan in a test run writes
#: to the development ``einvoice.db``. :mod:`app.services.audit_service` does
#: the same thing for the same reason.
session_factory = AsyncSessionLocal


def _safe_suffix(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    return suffix if suffix and len(suffix) <= 8 and suffix[1:].isalnum() else ""


async def _get_owned(db: AsyncSession, document_id: int, owner_id: int) -> Document:
    document = (await db.execute(select(Document).where(
        Document.id == document_id, Document.owner_id == owner_id
    ))).scalar_one_or_none()
    if document is None:
        raise NotFoundError("Document", document_id)
    return document


def storage_key(document: Document) -> str:
    """The key this document's bytes are stored under.

    Opaque on purpose: with ``STORAGE_BACKEND=s3`` there is no local path, so
    nothing outside :mod:`app.core.storage` may assume one.
    """
    key = document.storage_path
    # Object keys also carry their workspace. Root containment alone would let
    # a damaged row point into another workspace's upload directory or S3 prefix.
    if "\\" in key or not key.startswith(f"{document.owner_id}/") or any(
        part in ("", ".", "..") for part in key.split("/")
    ):
        raise ServiceUnavailableError("The stored document location is invalid.")
    return key


async def read_upload(file: UploadFile, max_mb: int) -> bytes:
    """Keep at most the configured limit plus one sentinel byte in memory."""
    limit = max_mb * 1024 * 1024
    try:
        if file.size is not None and file.size > limit:
            raise PayloadTooLargeError(f"File exceeds the {max_mb} MB limit.")
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise PayloadTooLargeError(f"File exceeds the {max_mb} MB limit.")
        if not data:
            raise BadRequestError("Uploaded file is empty.")
        return data
    finally:
        await file.close()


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
    ocr_service._check_size(data, get_settings().ocr_max_file_mb)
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
    try:
        async with db.begin_nested():
            db.add(document)
            await db.flush()
    except IntegrityError:
        # Concurrent equal uploads can both pass the initial lookup. The
        # unique owner/hash constraint decides the winner; discard our bytes.
        await remove_stored_file(key)
        existing = (await db.execute(select(Document).where(
            Document.owner_id == owner_id, Document.sha256 == digest
        ))).scalar_one_or_none()
        if existing is None:
            raise
        return existing, True
    logger.info("Stored document id=%d (%s, %d bytes) for owner %d.", document.id, filename, len(data), owner_id)
    return document, False


def _extract_fields(document: Document, result: ocr_service.OcrDocument, llm: Any) -> ocr_service.ExtractedInvoiceFields:
    """Rule-based extraction, or the AI pipeline with the rules as its safety net.

    A model that is down, rate limited or answering nonsense must not turn a
    readable document into a failed one: the rules run instead and the result
    says so in ``extraction_notes``. That covers unexpected exceptions too — a
    shape the mapper did not anticipate is a bug worth logging, but not a reason
    to fail a document the local extractor can read perfectly well.
    """
    if llm is None:
        return ocr_service.extract_invoice_fields(result.full_text, pages=result.pages)
    from app.services import llm_fields

    try:
        return llm_fields.extract(result, llm)
    except AppError:
        logger.warning("AI extraction failed for document id=%d; using the rules.", document.id)
    except Exception:
        logger.warning("AI extraction raised for document id=%d; using the rules.", document.id)
    fields = ocr_service.extract_invoice_fields(result.full_text, pages=result.pages)
    fields.extraction_notes.append(
        "The AI pipeline was requested but failed — this is the rule-based result instead."
    )
    return fields


def run_ocr(document: Document, data: bytes, engine: Any, *, llm: Any = None, **options: Any) -> dict[str, Any]:
    """Runs the OCR pipeline on stored bytes and records the outcome on the document.

    Args:
        engine: The OCR backend to read the pages with.
        llm: An Azure OpenAI extractor for the ``ai`` pipeline; None for the rules.
        options: Passed to :func:`ocr_service.extract_document`.

    Returns the response-shaped dict (pages, text, fields) so the endpoint can
    serve it directly.  Raises the pipeline's AppError after recording ``failed``.
    """
    try:
        result = ocr_service.extract_document(data, document.filename, engine, **options)
        fields = _extract_fields(document, result, llm)
        from app.services.document_qa import build_index

        retrieval_index = build_index(result, fields)
        retrieval_index["source_sha256"] = hashlib.sha256(data).hexdigest()
    except AppError as exc:
        if isinstance(exc, ServiceUnavailableError):
            exc = ServiceUnavailableError("OCR engine is unavailable. The upload was kept; retry later.")
        elif hasattr(engine, "parse_document") and isinstance(exc, BadRequestError):
            exc = BadRequestError("The OCR provider could not read this document.")
        document.status = DocumentStatus.FAILED
        document.error = f"{exc.error_code}: {exc.message}"
        document.processed_at = datetime.now(UTC)
        raise exc from None
    except Exception as exc:  # engine crash — keep the file for a retry
        document.status = DocumentStatus.FAILED
        document.error = "OCR engine failed. The upload was kept; retry later."
        document.processed_at = datetime.now(UTC)
        logger.error("OCR engine failed on document id=%d (%s).", document.id, type(exc).__name__)
        raise ServiceUnavailableError(document.error) from None

    document.status = DocumentStatus.PROCESSED
    document.error = None
    document.engine = result.engine
    document.page_count = len(result.pages)
    document.full_text = result.full_text
    document.extracted_fields = asdict(fields)
    document.retrieval_index = retrieval_index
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
        async with session_factory() as session:
            document = (
                await session.execute(select(Document).where(
                    Document.id == document_id, Document.owner_id == owner_id
                ))
            ).scalar_one_or_none()
            if document is None:
                logger.warning("Background OCR: document id=%s vanished before it ran.", document_id)
                return OcrOutcome("missing", retryable=False)

            try:
                _, data = await read_file(session, document_id, owner_id)
            except Exception as exc:
                document.status = DocumentStatus.FAILED
                document.error = (
                    "The stored file is missing."
                    if isinstance(exc, NotFoundError)
                    else "The stored file could not be read or verified. Retry later."
                )
                document.processed_at = datetime.now(UTC)
                await session.commit()
                # Nothing to re-read; retrying cannot conjure the bytes back.
                return OcrOutcome(DocumentStatus.FAILED.value, retryable=not isinstance(exc, NotFoundError))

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
    async with session_factory() as session:
        status = (
            await session.execute(select(Document.status).where(Document.id == document_id))
        ).scalar_one_or_none()
    return status.value if status is not None else "missing"


async def reset_orphaned_documents(db: AsyncSession, *, older_than_seconds: int | None = None) -> int:
    """Fails documents left ``pending`` by a process that died mid-run.

    Background OCR lives in the worker process, so a restart abandons whatever
    was in flight.  Without this those documents stay ``pending`` for ever and
    the UI polls them until the user gives up; marking them failed lets the
    retry button do its job.

    Args:
        older_than_seconds: Only release documents queued at least this long
            ago. Required in Redis mode: there the queue outlives the process
            and arq re-delivers a job whose worker died, so a row that is
            pending right after a restart is being handled by someone — failing
            it would break every document in the queue each time an API replica
            starts.

    Returns:
        How many documents were released.
    """
    condition = Document.status == DocumentStatus.PENDING
    if older_than_seconds is not None:
        cutoff = datetime.now(UTC) - timedelta(seconds=older_than_seconds)
        condition = and_(condition, Document.created_at < cutoff)
    result = await db.execute(
        update(Document)
        .where(condition)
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


async def fail_document(document_id: int, owner_id: int, reason: str) -> None:
    """Records a failure on a document from outside a request.

    The worker resolves its pipeline before ``process_document`` opens a
    session, so a failure there has no transaction to record itself in. Without
    this the row stays ``pending`` and the client polls a job nobody owns.
    """
    async with session_factory() as session:
        document = (
            await session.execute(select(Document).where(
                Document.id == document_id, Document.owner_id == owner_id
            ))
        ).scalar_one_or_none()
        if document is None:
            return
        document.status = DocumentStatus.FAILED
        document.error = reason[:2000]
        document.processed_at = datetime.now(UTC)
        await session.commit()
    logger.warning("Document id=%d marked failed: %s", document_id, reason)


async def list_documents(db: AsyncSession, owner_id: int) -> list[DocumentSummary]:
    rows = (
        await db.execute(select(Document).where(Document.owner_id == owner_id).order_by(Document.created_at.desc()))
    ).scalars().all()
    return [DocumentSummary.model_validate(d) for d in rows]


async def get_owned_document(db: AsyncSession, document_id: int, owner_id: int) -> Document:
    """The ORM row, checked against the workspace. For callers that mutate it."""
    return await _get_owned(db, document_id, owner_id)


async def mark_pending(db: AsyncSession, document: Document) -> None:
    """Claim a retry atomically, including across API worker processes."""
    claimed = await db.execute(
        update(Document)
        .where(Document.id == document.id, Document.owner_id == document.owner_id,
               Document.status != DocumentStatus.PENDING)
        .values(status=DocumentStatus.PENDING, error=None)
        .execution_options(synchronize_session=False)
    )
    if claimed.rowcount != 1:
        raise ConflictError(f"Document {document.id} is already being processed.")
    await db.refresh(document)


async def get_document(db: AsyncSession, document_id: int, owner_id: int) -> DocumentResponse:
    """The stored document, with older extraction results brought up to shape."""
    document = await _get_owned(db, document_id, owner_id)
    response = DocumentResponse.model_validate(document)
    return response.model_copy(
        update={"extracted_fields": normalise_extracted_fields(response.extracted_fields)}
    )


async def read_file(db: AsyncSession, document_id: int, owner_id: int) -> tuple[Document, bytes]:
    document = await _get_owned(db, document_id, owner_id)
    try:
        data = await get_storage().read(storage_key(document))
    except FileNotFoundError:
        raise NotFoundError("Document file", document_id) from None
    if len(data) != document.size_bytes or hashlib.sha256(data).hexdigest() != document.sha256:
        raise ServiceUnavailableError("The stored document failed its integrity check.")
    return document, data


async def delete_document(db: AsyncSession, document_id: int, owner_id: int) -> str:
    """Remove the row; return its object key for cleanup after a successful commit."""
    document = await _get_owned(db, document_id, owner_id)
    if document.invoice_id is not None:
        raise ConflictError(
            f"Document '{document.filename}' is linked to invoice id {document.invoice_id}; unlink it first."
        )
    key = storage_key(document)
    removed = await db.execute(delete(Document).where(
        Document.id == document_id, Document.owner_id == owner_id, Document.invoice_id.is_(None)
    ))
    if removed.rowcount != 1:
        raise ConflictError("The document changed while it was being deleted. Retry.")
    logger.info("Deleted document id=%d.", document_id)
    return key


async def remove_stored_file(key: str) -> None:
    """Best-effort object cleanup after commit; a storage outage must not undo it."""
    try:
        await get_storage().delete(key)
    except Exception:
        logger.warning("Could not clean up a stored document object.")


async def link_invoice(db: AsyncSession, document_id: int, owner_id: int, invoice: Invoice) -> Document:
    """Associates a stored document with the invoice created from it.

    Raises:
        ConflictError: The document already produced a different invoice.
    """
    if invoice.owner_id != owner_id:
        raise ConflictError("The invoice and document must belong to the same workspace.")
    document = await _get_owned(db, document_id, owner_id)
    linked = await db.execute(
        update(Document)
        .where(Document.id == document_id, Document.owner_id == owner_id,
               (Document.invoice_id.is_(None)) | (Document.invoice_id == invoice.id))
        .values(invoice_id=invoice.id)
        .execution_options(synchronize_session=False)
    )
    if linked.rowcount != 1:
        raise ConflictError(
            f"Document '{document.filename}' already produced invoice id {document.invoice_id}."
        )
    await db.refresh(document)
    invoice.document_id = document.id
    await db.flush()
    return document
