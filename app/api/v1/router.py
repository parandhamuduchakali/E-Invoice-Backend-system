"""Top-level v1 API router that aggregates all endpoint sub-routers."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.endpoints import (
    audit,
    auth,
    clients,
    document_qa,
    documents,
    gst,
    invoices,
    ocr,
    users,
)

router = APIRouter(prefix="/api/v1")

router.include_router(auth.router)
router.include_router(users.router)
router.include_router(clients.router)
router.include_router(invoices.router)
router.include_router(gst.router)
router.include_router(ocr.router)
router.include_router(documents.router)
router.include_router(document_qa.router)
router.include_router(audit.router)
