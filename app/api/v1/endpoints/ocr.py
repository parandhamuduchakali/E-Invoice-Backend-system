"""OCR endpoints — PDF / image upload → stored document → OpenCV clean-up → PaddleOCR text.

Routes
------
GET  /api/v1/ocr/status    Whether the OCR stack is installed and its settings.
POST /api/v1/ocr/extract   Upload a PDF or image: the file is stored as a document
                           (``/documents``), OCR runs, and the recognised text plus
                           GST invoice field hints are returned with ``document_id``.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, Query, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.api.v1.endpoints.documents import ocr_response
from app.config import get_settings
from app.core import rate_limit
from app.core.ocr_engine import OcrBackend, backend_available, get_ocr_engine
from app.core.permissions import Permission, require, resolve_workspace_id
from app.database import get_db
from app.exceptions import BadRequestError, PayloadTooLargeError
from app.models.user import User
from app.schemas.ocr import OcrDocumentResponse, OcrStatusResponse
from app.services import document_service, ocr_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ocr", tags=["OCR"])


@router.get("/status", response_model=OcrStatusResponse, summary="OCR availability and settings")
async def ocr_status(current_user: User = Depends(require(Permission.OCR_RUN))) -> OcrStatusResponse:
    """Report whether the configured OCR backend can run, and its settings."""
    settings = get_settings()
    is_cloud = settings.ocr_backend == "llamaparse"
    return OcrStatusResponse(
        available=backend_available(settings),
        engine="llamaparse" if is_cloud else "paddleocr",
        profile=settings.llamaparse_tier if is_cloud else settings.ocr_model_profile,
        lang=settings.ocr_lang,
        dpi=settings.ocr_dpi,
        max_file_mb=settings.ocr_max_file_mb,
        max_pages=settings.ocr_max_pages,
    )


@router.post("/extract", response_model=OcrDocumentResponse, summary="Upload a document and extract text")
async def extract_text(
    file: UploadFile = File(..., description="PDF, PNG, JPEG, TIFF, BMP or WebP"),
    preprocess: bool = Query(default=True, description="Apply OpenCV clean-up before OCR"),
    deskew: bool = Query(default=True, description="Correct small page rotations"),
    denoise: bool = Query(default=False, description="Median blur (helps noisy scans, hurts clean renders)"),
    binarize: bool = Query(default=False, description="Adaptive threshold (helps noisy scans)"),
    use_text_layer: bool = Query(default=False, description="For PDFs with selectable text, use it instead of OCR"),
    dpi: int | None = Query(default=None, ge=72, le=600, description="PDF render DPI"),
    current_user: User = Depends(require(Permission.OCR_RUN)),
    ws: int = Depends(resolve_workspace_id),
    engine: OcrBackend = Depends(get_ocr_engine),
    db: AsyncSession = Depends(get_db),
) -> OcrDocumentResponse:
    """Store the upload, run the PDF → image → text pipeline, and return the result.

    The file is kept under ``UPLOAD_DIR`` and tracked in ``documents`` so it can
    be reviewed, retried, or linked to the invoice it produces.  Uploading the
    same bytes again reuses the existing record (``duplicate: true``).

    Raises:
        400 Bad Request: When the file is not a PDF or supported image.
        413 Payload Too Large: When the file exceeds ``OCR_MAX_FILE_MB``.
        503 Service Unavailable: When the OCR backend is not available.
    """
    await rate_limit.check(f"user:{current_user.id}", kind="upload")
    settings = get_settings()
    data = await file.read()
    if not data:
        raise BadRequestError("Uploaded file is empty.")
    if len(data) > settings.ocr_max_file_mb * 1024 * 1024:
        raise PayloadTooLargeError(f"File exceeds the {settings.ocr_max_file_mb} MB limit.")

    filename = file.filename or "upload"
    document, duplicate = await document_service.store_upload(
        db, owner_id=ws, uploaded_by_id=current_user.id, filename=filename,
        content_type=file.content_type, data=data,
    )
    logger.info(
        "OCR request from user id=%d: %s (%d bytes) → document id=%d%s.",
        current_user.id, filename, len(data), document.id, " (duplicate)" if duplicate else "",
    )

    options = ocr_service.PreprocessOptions(enabled=preprocess, deskew=deskew, denoise=denoise, binarize=binarize)
    try:
        outcome = await run_in_threadpool(
            document_service.run_ocr, document, data, engine,
            dpi=dpi or settings.ocr_dpi, max_pages=settings.ocr_max_pages,
            max_mb=settings.ocr_max_file_mb, options=options, use_text_layer=use_text_layer,
        )
    except Exception:
        await db.commit()  # keep the stored file + ``failed`` status for a retry
        raise
    return ocr_response(document.id, outcome["document"], outcome["fields"], duplicate=duplicate)
