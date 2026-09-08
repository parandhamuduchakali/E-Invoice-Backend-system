"""Stored source documents (OCR intake).

Routes
------
POST   /api/v1/documents/            Upload; 202 + background OCR               (ocr:run)
GET    /api/v1/documents/            List the workspace's uploaded documents   (ocr:run)
GET    /api/v1/documents/{id}        Metadata, text and extracted fields        (ocr:run)
GET    /api/v1/documents/{id}/file   Download the original file                 (ocr:run)
POST   /api/v1/documents/{id}/retry  Re-run OCR on the stored file              (ocr:run)
DELETE /api/v1/documents/{id}        Remove file + record (not if linked)       (invoices:delete)

``POST /documents/`` is the production intake: it answers 202 immediately and
runs OCR in the background, so no client waits out a minutes-long parse.
``POST /ocr/extract`` does the same synchronously and returns the full result;
it is kept for small files, scripts and the API tests.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, BackgroundTasks, Depends, File, Query, Response, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core import pipelines, queue, rate_limit
from app.core.ocr_engine import OcrBackend, ocr_engine_factory
from app.core.permissions import Permission, require, resolve_workspace_id
from app.core.pipelines import PipelineName
from app.database import get_db
from app.exceptions import (
    BadRequestError,
    ConflictError,
    PayloadTooLargeError,
    ServiceUnavailableError,
)
from app.models.audit import AuditAction
from app.models.document import Document, DocumentStatus
from app.models.user import User
from app.schemas.document import DocumentResponse, DocumentSummary
from app.schemas.ocr import (
    ExtractedInvoiceFieldsResponse,
    OcrDocumentResponse,
    OcrLineResponse,
    OcrPageResponse,
    normalise_extracted_fields,
)
from app.services import audit_service, document_service, ocr_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])


def content_disposition(filename: str) -> str:
    """Builds a ``Content-Disposition`` value that a filename cannot break out of.

    Quotes and control characters are stripped from the ASCII ``filename``
    (which otherwise ends the quoted string and lets the rest of the name be
    read as further header parameters), and the real name is carried in the
    RFC 5987 ``filename*`` parameter so non-ASCII names survive intact.
    """
    ascii_name = "".join(
        ch for ch in filename if ch.isascii() and ch.isprintable() and ch not in '"\\'
    ).strip()
    return (
        f'attachment; filename="{ascii_name or "download"}"; '
        f"filename*=UTF-8''{quote(filename, safe='')}"
    )


def ocr_response(document_id: int, result: ocr_service.OcrDocument, fields: ocr_service.ExtractedInvoiceFields, duplicate: bool = False) -> OcrDocumentResponse:
    """Builds the OCR response shape (shared with ``/ocr/extract``)."""
    return OcrDocumentResponse(
        document_id=document_id,
        duplicate=duplicate,
        filename=result.filename,
        source_type=result.source_type,
        engine=result.engine,
        page_count=len(result.pages),
        pages=[
            OcrPageResponse(
                page_number=p.page_number, width=p.width, height=p.height, skew_degrees=p.skew_degrees,
                lines=[OcrLineResponse(**asdict(line)) for line in p.lines], text=p.text,
            )
            for p in result.pages
        ],
        full_text=result.full_text,
        extracted_fields=ExtractedInvoiceFieldsResponse(**asdict(fields)),
    )


@router.post(
    "/",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a document and process it in the background",
)
async def upload_document(
    background: BackgroundTasks,
    file: UploadFile = File(..., description="PDF, PNG, JPEG, TIFF, BMP or WebP"),
    preprocess: bool = Query(default=True, description="Apply OpenCV clean-up before OCR"),
    deskew: bool = Query(default=True, description="Correct small page rotations"),
    denoise: bool = Query(default=False, description="Median blur (helps noisy scans)"),
    binarize: bool = Query(default=False, description="Adaptive threshold (helps noisy scans)"),
    use_text_layer: bool = Query(default=False, description="For PDFs with selectable text, use it"),
    dpi: int | None = Query(default=None, ge=72, le=600, description="PDF render DPI"),
    pipeline: PipelineName | None = Query(
        default=None,
        description="Extraction pipeline: rules (OCR + rule-based) or ai (Azure Vision + Azure OpenAI). "
        "Default from EXTRACTION_PIPELINE; GET /ocr/status lists availability.",
    ),
    current_user: User = Depends(require(Permission.OCR_RUN)),
    ws: int = Depends(resolve_workspace_id),
    engine: Callable[[], OcrBackend] = Depends(ocr_engine_factory),
    db: AsyncSession = Depends(get_db),
) -> DocumentResponse:
    """Stores the upload, answers ``202`` at once, and runs OCR afterwards.

    ``POST /ocr/extract`` does the same work but holds the connection open
    until the engine finishes — measured at ~40 s for a single page and minutes
    for a long PDF, which no browser or proxy should be asked to wait through.
    Here the response comes back immediately with ``status: "pending"``; poll
    ``GET /documents/{id}`` until it turns ``processed`` or ``failed``.

    Re-uploading identical bytes returns the existing record without
    reprocessing it.

    Raises:
        400 Bad Request: Not a PDF or supported image.
        413 Payload Too Large: Over ``OCR_MAX_FILE_MB``.
    """
    # OCR is the costliest thing a user can ask for; a runaway client (or a
    # compromised account) must not be able to pin every worker thread.
    await rate_limit.check(f"user:{current_user.id}", kind="upload")
    settings = get_settings()
    # Refused before anything is stored: an AI request on a server without
    # Azure configured must not leave a pending document behind.
    resolved = pipelines.resolve(pipeline, engine, settings)
    data = await file.read()
    if not data:
        raise BadRequestError("Uploaded file is empty.")
    if len(data) > settings.ocr_max_file_mb * 1024 * 1024:
        raise PayloadTooLargeError(f"File exceeds the {settings.ocr_max_file_mb} MB limit.")

    document, duplicate = await document_service.store_upload(
        db, owner_id=ws, uploaded_by_id=current_user.id,
        filename=file.filename or "upload", content_type=file.content_type, data=data,
    )
    # Re-uploading the same bytes reuses the record, but "reuse" only makes
    # sense if the stored result answers the question being asked. A failed
    # scan, or one produced by the other pipeline, does not — and silently
    # returning it would make the pipeline chooser look broken.
    reprocess = not duplicate
    if duplicate:
        stored_method = (document.extracted_fields or {}).get("extraction_method", "rules")
        reprocess = document.status != DocumentStatus.PROCESSED or stored_method != resolved.name

    await audit_service.record(
        db,
        action=AuditAction.DOCUMENT_UPLOADED,
        entity_type="document",
        entity_id=document.id,
        summary=(
            f"Uploaded '{document.filename}'"
            + (
                f" for the {resolved.name} pipeline."
                if reprocess
                else " (already stored and scanned the same way; not reprocessed)."
            )
        ),
        actor=current_user,
        workspace_id=ws,
        changes=audit_service.context(
            filename=document.filename,
            content_type=document.content_type,
            size_bytes=len(data),
            duplicate=duplicate,
            pipeline=resolved.name if reprocess else None,
        ),
    )

    if not reprocess:
        logger.info("Upload matches stored document id=%d; not reprocessing.", document.id)
        await db.commit()
        return _as_response(document, duplicate=True)

    if duplicate:
        # Re-running: the row must not keep the previous attempt's verdict while
        # the new one is in flight.
        document.status = DocumentStatus.PENDING
        document.error = None

    # Committed here rather than at the end of the request: whoever picks the
    # job up — a background task or a worker on another machine — opens its own
    # session and must be able to find the row.
    await db.commit()

    job_options = _job_options(
        settings, dpi=dpi, use_text_layer=use_text_layer,
        preprocess=preprocess, deskew=deskew, denoise=denoise, binarize=binarize,
        pipeline=resolved.name,
    )
    await _dispatch(db, background, document, ws, job_options, resolved)
    return _as_response(document, duplicate=duplicate)


def _job_options(settings: Any, *, dpi: int | None, use_text_layer: bool, preprocess: bool,
                 deskew: bool, denoise: bool, binarize: bool, pipeline: str) -> dict[str, Any]:
    """Plain data only: these travel to another process through Redis."""
    return {
        "dpi": dpi or settings.ocr_dpi,
        "max_pages": settings.ocr_max_pages,
        "max_mb": settings.ocr_max_file_mb,
        "use_text_layer": use_text_layer,
        "pipeline": pipeline,
        "preprocess_options": {
            "enabled": preprocess, "deskew": deskew, "denoise": denoise, "binarize": binarize
        },
    }


def _as_response(document: Document, *, duplicate: bool) -> DocumentResponse:
    """The stored row, with the flag that says whether these bytes were new."""
    response = DocumentResponse.model_validate(document)
    return response.model_copy(update={
        "duplicate": duplicate,
        "extracted_fields": normalise_extracted_fields(response.extracted_fields),
    })


async def _dispatch(
    db: AsyncSession,
    background: BackgroundTasks,
    document: Document,
    ws: int,
    job_options: dict[str, Any],
    resolved: pipelines.ResolvedPipeline,
) -> None:
    """Hands the document to whoever runs OCR, and never leaves it unowned.

    Both the queue and the in-process fallback answer immediately; OCR takes
    tens of seconds per page, which no browser or proxy should be asked to wait
    through. The caller polls the document.
    """
    if get_settings().uses_redis:
        # Durable: survives an API restart and is picked up by any worker.
        try:
            await queue.enqueue_ocr(document.id, ws, job_options)
        except Exception as exc:
            # The row is committed as 'pending'. If the queue never took the
            # job, nothing owns it and the client would poll for ever. Fail it
            # here, and say so rather than answering 202.
            logger.exception("Could not queue document id=%d for OCR.", document.id)
            document.status = DocumentStatus.FAILED
            document.error = f"Could not be queued for processing: {exc}. Retry the document."
            document.processed_at = datetime.now(UTC)
            await db.commit()
            raise ServiceUnavailableError(
                "The processing queue is unavailable. The upload was kept; retry it shortly."
            ) from exc
    else:
        # Single-process fallback. Runs here, so an API restart abandons it —
        # startup releases anything left 'pending' as retryable.
        in_process = dict(job_options)
        in_process["options"] = ocr_service.PreprocessOptions(**in_process.pop("preprocess_options"))
        in_process.pop("pipeline")
        background.add_task(
            document_service.process_document, document.id, ws, resolved.engine, llm=resolved.llm, **in_process
        )

    logger.info(
        "Document id=%d queued for OCR (%s, %s pipeline).",
        document.id, "redis" if get_settings().uses_redis else "in-process", job_options["pipeline"],
    )


@router.get("/", response_model=list[DocumentSummary], summary="List uploaded documents")
async def list_documents(
    _: User = Depends(require(Permission.OCR_RUN)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> list[DocumentSummary]:
    """Newest first, with processing status and the linked invoice if any."""
    return await document_service.list_documents(db, ws)


@router.get("/{document_id}", response_model=DocumentResponse, summary="Get a document")
async def get_document(
    document_id: int,
    _: User = Depends(require(Permission.OCR_RUN)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> DocumentResponse:
    """Metadata plus the stored recognised text and extracted GST fields."""
    return await document_service.get_document(db, document_id, ws)


@router.get("/{document_id}/file", summary="Download the original file")
async def download(
    document_id: int,
    _: User = Depends(require(Permission.OCR_RUN)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Streams the stored upload back as a download.

    Served as ``attachment`` with ``X-Content-Type-Options: nosniff`` so the
    file is never rendered as active content in the caller's origin, and with
    a sanitised ``filename`` so a crafted name cannot inject header syntax.
    """
    document, data = await document_service.read_file(db, document_id, ws)
    return Response(
        content=data,
        media_type=document.content_type or "application/octet-stream",
        headers={
            "Content-Disposition": content_disposition(document.filename),
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post(
    "/{document_id}/retry",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Re-run OCR on a stored document",
)
async def retry(
    document_id: int,
    background: BackgroundTasks,
    pipeline: PipelineName | None = Query(
        default=None, description="Extraction pipeline: rules or ai. Default from EXTRACTION_PIPELINE."
    ),
    current_user: User = Depends(require(Permission.OCR_RUN)),
    ws: int = Depends(resolve_workspace_id),
    engine: Callable[[], OcrBackend] = Depends(ocr_engine_factory),
    db: AsyncSession = Depends(get_db),
) -> DocumentResponse:
    """Queue the stored file to be read again — after a failure, or with the other pipeline.

    Answers ``202`` and processes in the background, exactly as the upload does.
    Running it inside the request would hold a connection and a worker thread
    for the whole parse, and in the deployment that matters the API is not the
    machine with the OCR models on it. Poll ``GET /documents/{id}``.

    Raises:
        404 Not Found: Unknown document or missing file.
        400 Bad Request: A pipeline this server cannot run.
        409 Conflict: Already queued.
    """
    await rate_limit.check(f"user:{current_user.id}", kind="upload")
    settings = get_settings()
    resolved = pipelines.resolve(pipeline, engine, settings)
    document = await document_service.get_owned_document(db, document_id, ws)
    if document.status == DocumentStatus.PENDING:
        raise ConflictError(f"Document {document_id} is already being processed.")

    document.status = DocumentStatus.PENDING
    document.error = None
    await audit_service.record(
        db,
        action=AuditAction.DOCUMENT_OCR_RETRIED,
        entity_type="document",
        entity_id=document_id,
        summary=f"Queued '{document.filename}' to be read again ({resolved.name} pipeline).",
        actor=current_user,
        workspace_id=ws,
        changes=audit_service.context(pipeline=resolved.name),
    )
    await db.commit()

    job_options = _job_options(
        settings, dpi=None, use_text_layer=False,
        preprocess=True, deskew=True, denoise=False, binarize=False,
        pipeline=resolved.name,
    )
    await _dispatch(db, background, document, ws, job_options, resolved)
    return _as_response(document, duplicate=False)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT, response_model=None, response_class=Response, summary="Delete a document")
async def delete_document(
    document_id: int,
    current_user: User = Depends(require(Permission.INVOICES_DELETE)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> None:
    """Removes the stored file and its record. Documents linked to an invoice are protected (409)."""
    doomed = await document_service.get_document(db, document_id, ws)
    await document_service.delete_document(db, document_id, ws)
    await audit_service.record(
        db,
        action=AuditAction.DOCUMENT_DELETED,
        entity_type="document",
        entity_id=document_id,
        summary=f"Deleted document '{doomed.filename}'.",
        actor=current_user,
        workspace_id=ws,
        changes=audit_service.context(filename=doomed.filename, status=doomed.status.value),
    )
