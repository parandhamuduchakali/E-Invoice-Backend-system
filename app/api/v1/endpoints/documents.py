"""Stored source documents (OCR intake).

Routes
------
GET    /api/v1/documents/            List the workspace's uploaded documents   (ocr:run)
GET    /api/v1/documents/{id}        Metadata, text and extracted fields        (ocr:run)
GET    /api/v1/documents/{id}/file   Download the original file                 (ocr:run)
POST   /api/v1/documents/{id}/retry  Re-run OCR on the stored file              (ocr:run)
DELETE /api/v1/documents/{id}        Remove file + record (not if linked)       (invoices:delete)

Uploading happens through ``POST /api/v1/ocr/extract``, which stores the file
and returns ``document_id`` alongside the OCR result.
"""

from __future__ import annotations

import logging
from dataclasses import asdict

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.config import get_settings
from app.core.ocr_engine import OcrBackend, get_ocr_engine
from app.core.permissions import Permission, require, resolve_workspace_id
from app.database import get_db
from app.models.user import User
from app.schemas.document import DocumentResponse, DocumentSummary
from app.schemas.ocr import (
    ExtractedInvoiceFieldsResponse,
    OcrDocumentResponse,
    OcrLineResponse,
    OcrPageResponse,
)
from app.services import document_service, ocr_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])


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
    """Streams the stored upload back with its original content type."""
    document, data = await document_service.read_file(db, document_id, ws)
    return Response(
        content=data,
        media_type=document.content_type or "application/octet-stream",
        headers={"Content-Disposition": f'inline; filename="{document.filename}"'},
    )


@router.post("/{document_id}/retry", response_model=OcrDocumentResponse, summary="Re-run OCR on a stored document")
async def retry(
    document_id: int,
    _: User = Depends(require(Permission.OCR_RUN)),
    ws: int = Depends(resolve_workspace_id),
    engine: OcrBackend = Depends(get_ocr_engine),
    db: AsyncSession = Depends(get_db),
) -> OcrDocumentResponse:
    """Runs the OCR pipeline again on the stored file (e.g. after a failure or an engine change).

    Raises:
        404 Not Found: Unknown document or missing file.
        4xx/503: The pipeline's own errors; the document is marked ``failed`` with the reason.
    """
    settings = get_settings()
    document, data = await document_service.read_file(db, document_id, ws)
    try:
        outcome = await run_in_threadpool(
            document_service.run_ocr, document, data, engine,
            dpi=settings.ocr_dpi, max_pages=settings.ocr_max_pages, max_mb=settings.ocr_max_file_mb,
        )
    except Exception:
        await db.commit()  # record the failure even though the request errors
        raise
    return ocr_response(document.id, outcome["document"], outcome["fields"])


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT, response_model=None, response_class=Response, summary="Delete a document")
async def delete_document(
    document_id: int,
    _: User = Depends(require(Permission.INVOICES_DELETE)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
) -> None:
    """Removes the stored file and its record. Documents linked to an invoice are protected (409)."""
    await document_service.delete_document(db, document_id, ws)
