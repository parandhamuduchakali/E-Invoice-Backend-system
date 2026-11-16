"""Shared pytest fixtures for E-Invoice backend tests.

Uses an in-memory SQLite database so tests never touch the production DB.
Tables are created and dropped around every test so each test starts from
an empty database.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import AsyncGenerator

# Tests must never write into the developer's logs/app.log or pick up a
# non-default OCR backend from .env; environment variables override .env.
os.environ["LOG_FILE"] = ""
os.environ["LOG_LEVEL"] = "WARNING"
os.environ["LOGFIRE_ENABLED"] = "false"
os.environ["LOGFIRE_SEND_TO_LOGFIRE"] = "false"
os.environ["OCR_BACKEND"] = "paddle"
os.environ["FRONTEND_DIST"] = ""
os.environ["UPLOAD_DIR"] = tempfile.mkdtemp(prefix="einvoice-test-uploads-")
os.environ["LOGIN_RATE_LIMIT_ATTEMPTS"] = "5"

import pytest_asyncio  # noqa: E402
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.database import Base, enable_sqlite_foreign_keys, get_db
from app.main import app
from app.services import audit_service, document_service
from app.services.invoice_service import reset_overdue_cache

# ── In-memory test database ───────────────────────────────────────────────

TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"

test_engine = create_async_engine(TEST_DATABASE_URL, echo=False)
enable_sqlite_foreign_keys(test_engine)
TestSession = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)

# Audit events for failed requests are written through their own session (see
# app/services/audit_service.record_detached), which the get_db override cannot
# reach. Point it at the test engine or those writes go to einvoice.db.
audit_service.session_factory = TestSession
# Same for background OCR: process_document and fail_document open their own
# sessions, so without this a scan started in a test lands in einvoice.db.
document_service.session_factory = TestSession


@pytest_asyncio.fixture(autouse=True)
async def create_tables() -> AsyncGenerator[None, None]:
    """Creates all tables before each test and drops them afterwards.

    Also clears the overdue-sweep cache: it is keyed by owner id, and every
    test starts from an empty database where ids begin at 1 again, so a stale
    entry would make the next test's sweep think it had already run.
    """
    reset_overdue_cache()
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


@pytest_asyncio.fixture()
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    """Yields a database session that rolls back after each test."""
    async with TestSession() as session:
        yield session
        await session.rollback()


@pytest_asyncio.fixture()
async def client(db_session: AsyncSession) -> AsyncGenerator[AsyncClient, None]:
    """Yields an AsyncClient wired to the FastAPI app with the test DB."""

    async def override_get_db() -> AsyncGenerator[AsyncSession, None]:
        yield db_session

    app.dependency_overrides[get_db] = override_get_db

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac

    app.dependency_overrides.clear()


# ── Auth helpers ──────────────────────────────────────────────────────────


async def register_and_login(ac: AsyncClient, email: str) -> dict[str, str]:
    """Registers a user and returns an Authorization header dict for them."""
    await ac.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": "Test User", "password": "securepassword123"},
    )
    response = await ac.post(
        "/api/v1/auth/login", json={"email": email, "password": "securepassword123"}
    )
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest_asyncio.fixture()
async def auth_headers(client: AsyncClient) -> dict[str, str]:
    """Authorization header for a default test user."""
    return await register_and_login(client, "owner@example.com")


@pytest_asyncio.fixture()
async def other_auth_headers(client: AsyncClient) -> dict[str, str]:
    """Authorization header for a second, unrelated user."""
    return await register_and_login(client, "other@example.com")
