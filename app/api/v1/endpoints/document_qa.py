"""Workspace-scoped document retrieval, question answering and source previews."""

import logging

from fastapi import APIRouter, Depends, Response
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.core import pipelines, rate_limit
from app.core.permissions import Permission, require, resolve_workspace_id
from app.database import get_db
from app.exceptions import BadRequestError, ConflictError, ServiceUnavailableError
from app.models.document import Document, DocumentStatus
from app.models.user import User
from app.schemas.qa import AnswerResponse, QuestionRequest, RetrievalStatus
from app.services import document_qa, document_service

router = APIRouter(prefix="/documents", tags=["Document Q&A"])
logger = logging.getLogger(__name__)


def ready(document: Document) -> dict:
    if document.status != DocumentStatus.PROCESSED:
        raise ConflictError("Wait for successful OCR before asking questions.")
    if not document.retrieval_index:
        raise ConflictError("Re-run OCR to preserve page evidence for this older document.")
    if document.retrieval_index.get("source_sha256", document.sha256) != document.sha256:
        raise ConflictError("The page evidence does not match this source. Re-run OCR.")
    return document.retrieval_index


@router.get("/{document_id}/retrieval", response_model=RetrievalStatus)
async def retrieval_status(
    document_id: int,
    _: User = Depends(require(Permission.OCR_RUN)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
):
    document = await document_service.get_owned_document(db, document_id, ws)
    index = document.retrieval_index or {}
    return RetrievalStatus(
        indexed=bool(index),
        pages=len(index.get("pages", [])),
        text_embedding=index.get("text_model", document_qa.TEXT_MODEL),
        visual_embedding=index.get("visual_model"),
        model_available=pipelines.ai_configured(),
        warnings=[] if index else ["Re-run OCR to build the page evidence index."],
    )


@router.post("/{document_id}/index-visual", response_model=RetrievalStatus)
async def index_visual(
    document_id: int,
    user: User = Depends(require(Permission.OCR_RUN)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
):
    """Opt into local CLIP (first call downloads model weights); no page leaves the server."""
    await rate_limit.check(f"user:{user.id}", kind="upload")
    document, data = await document_service.read_file(db, document_id, ws)
    index = ready(document)
    processed_at = document.processed_at
    try:
        indexed = await run_in_threadpool(
            document_qa.add_visual_vectors, index, data, document.content_type
        )
    except Exception:
        logger.exception("Visual indexing failed for document %d.", document_id)
        raise ServiceUnavailableError(
            "Visual indexing failed. Install requirements-retrieval.txt and check model-download connectivity; text retrieval is still available."
        ) from None
    # OCR can be retried while the expensive image model is running. Do not
    # overwrite that newer scan's index when this request finally finishes.
    updated = await db.execute(
        update(Document)
        .where(Document.id == document_id, Document.owner_id == ws,
               Document.status == DocumentStatus.PROCESSED,
               Document.processed_at == processed_at, Document.sha256 == document.sha256)
        .values(retrieval_index=indexed)
        .execution_options(synchronize_session=False)
    )
    if updated.rowcount != 1:
        raise ConflictError(
            "Document changed during indexing. Wait for OCR, then build the visual index again."
        )
    await db.commit()
    return RetrievalStatus(
        indexed=True,
        pages=len(index["pages"]),
        text_embedding=index["text_model"],
        visual_embedding=document_qa.VISUAL_MODEL,
        model_available=pipelines.ai_configured(),
    )


@router.get("/{document_id}/pages/{page_number}")
async def page_preview(
    document_id: int,
    page_number: int,
    _: User = Depends(require(Permission.OCR_RUN)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
):
    document, data = await document_service.read_file(db, document_id, ws)
    index = ready(document)
    page = next((p for p in index["pages"] if p["page_number"] == page_number), None)
    if page is None:
        raise BadRequestError("Page is outside the processed document.")
    png = await run_in_threadpool(document_qa.render_page, data, document.content_type, page)
    return Response(
        png,
        media_type="image/png",
        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"},
    )


@router.post("/{document_id}/ask", response_model=AnswerResponse)
async def ask(
    document_id: int,
    request: QuestionRequest,
    user: User = Depends(require(Permission.OCR_RUN)),
    ws: int = Depends(resolve_workspace_id),
    db: AsyncSession = Depends(get_db),
):
    await rate_limit.check(f"user:{user.id}", kind="upload")
    document = await document_service.get_owned_document(db, document_id, ws)
    index = ready(document)
    if request.page_number is not None and request.page_number not in {
        p["page_number"] for p in index["pages"]
    }:
        raise BadRequestError("Page is outside the processed document.")
    model = None
    if request.use_model:
        if not pipelines.ai_configured():
            raise BadRequestError(
                "Azure OpenAI is not configured. Use local retrieval or configure a vision-enabled deployment."
            )
        model = pipelines.llm_extractor()
    mode, evidence = await run_in_threadpool(document_qa.retrieve, index, request)
    images = {}
    if model is not None and mode == "visual":
        _, data = await document_service.read_file(db, document_id, ws)
        selected_pages = {c.page_number for c in evidence}
        for page in index["pages"]:
            if page["page_number"] in selected_pages:
                images[page["page_number"]] = await run_in_threadpool(
                    document_qa.render_page, data, document.content_type, page
                )
    return await run_in_threadpool(
        document_qa.answer, index, request, model=model, images=images, evidence=(mode, evidence)
    )
