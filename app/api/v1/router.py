"""Top-level v1 API router that aggregates all endpoint sub-routers."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.endpoints import auth, clients, invoices, users

router = APIRouter(prefix="/api/v1")

router.include_router(auth.router)
router.include_router(users.router)
router.include_router(clients.router)
router.include_router(invoices.router)
