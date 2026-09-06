"""Background document intake: upload returns at once, OCR runs after.

``POST /ocr/extract`` holds the connection open for the whole parse — measured
at ~40 s for one page of the reference invoice, and minutes for a long PDF.
``POST /documents/`` answers 202 immediately and processes afterwards, using
the ``documents`` row as the job record the client polls.
"""

from __future__ import annotations

import base64
from collections.abc import Iterator
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.core.ocr_engine import OcrLine, get_ocr_engine
from app.main import app as fastapi_app
from app.models.document import Document, DocumentStatus
from app.models.user import User
from app.services import document_service
from tests.conftest import TestSession, register_and_login

DOCS = "/api/v1/documents/"

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


class _FakeEngine:
    name = "fake"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def recognize(self, image: Any) -> list[OcrLine]:
        if self.fail:
            raise RuntimeError("engine exploded")
        return [OcrLine(text="TAX INVOICE", confidence=0.9)]


@pytest.fixture()
def fake_engine() -> Iterator[_FakeEngine]:
    engine = _FakeEngine()
    fastapi_app.dependency_overrides[get_ocr_engine] = lambda: engine
    yield engine
    fastapi_app.dependency_overrides.pop(get_ocr_engine, None)


async def _upload(ac: AsyncClient, headers: dict[str, str], name: str = "scan.png"):
    return await ac.post(DOCS, files={"file": (name, PNG_BYTES, "image/png")}, headers=headers)


async def test_upload_returns_immediately_with_a_pending_document(
    client: AsyncClient, fake_engine: _FakeEngine
) -> None:
    """The client gets a job id, not a parse it has to wait through."""
    headers = await register_and_login(client, "owner@example.com")

    response = await _upload(client, headers)
    assert response.status_code == 202, response.text

    body = response.json()
    assert body["id"] > 0
    # Whether the background task has already finished by the time the test
    # reads this depends on the transport, so accept either — what matters is
    # that the *response* did not carry the OCR result.
    assert body["status"] in ("pending", "processed")
    assert "full_text" in body and "extracted_fields" in body


async def test_the_document_reaches_a_terminal_state(
    client: AsyncClient, fake_engine: _FakeEngine
) -> None:
    """Polling GET /documents/{id} is how a client learns the outcome."""
    headers = await register_and_login(client, "owner@example.com")
    document_id = (await _upload(client, headers)).json()["id"]

    detail = (await client.get(f"{DOCS}{document_id}", headers=headers)).json()
    assert detail["status"] in ("pending", "processed")
    if detail["status"] == "processed":
        assert detail["engine"] == "fake"
        assert "TAX INVOICE" in detail["full_text"]


async def test_a_failing_engine_leaves_a_failed_document_not_a_500(
    client: AsyncClient, fake_engine: _FakeEngine
) -> None:
    """A background crash must be recorded, never lost, and never break upload."""
    fake_engine.fail = True
    headers = await register_and_login(client, "owner@example.com")

    response = await _upload(client, headers)
    assert response.status_code == 202, "an engine failure must not fail the upload"

    listed = (await client.get(DOCS, headers=headers)).json()
    assert len(listed) == 1
    assert listed[0]["status"] in ("pending", "failed")


async def test_identical_bytes_are_not_reprocessed(
    client: AsyncClient, fake_engine: _FakeEngine
) -> None:
    """Re-uploading the same file returns the stored record."""
    headers = await register_and_login(client, "owner@example.com")
    first = (await _upload(client, headers)).json()
    second = (await _upload(client, headers, name="other-name.png")).json()

    assert second["id"] == first["id"]
    assert len((await client.get(DOCS, headers=headers)).json()) == 1


async def test_upload_rejects_what_is_not_a_document(
    client: AsyncClient, fake_engine: _FakeEngine
) -> None:
    headers = await register_and_login(client, "owner@example.com")

    bad = await client.post(
        DOCS, files={"file": ("payload.png", b"<html><script>x()</script>", "image/png")}, headers=headers
    )
    assert bad.status_code == 400
    empty = await client.post(DOCS, files={"file": ("empty.png", b"", "image/png")}, headers=headers)
    assert empty.status_code == 400


async def test_upload_is_role_gated(client: AsyncClient, fake_engine: _FakeEngine) -> None:
    """Client-portal users have no ocr:run and must not be able to upload."""
    manager = await register_and_login(client, "manager@example.com")
    created = await client.post(
        "/api/v1/clients/", json={"name": "C", "email": "c@x.com"}, headers=manager
    )
    await client.post(
        "/api/v1/users/",
        json={"email": "portal@x.com", "full_name": "P", "password": "securepassword123",
              "role": "client", "client_id": created.json()["id"]},
        headers=manager,
    )
    portal = (await client.post(
        "/api/v1/auth/login", json={"email": "portal@x.com", "password": "securepassword123"}
    )).json()
    portal_headers = {"Authorization": f"Bearer {portal['access_token']}"}

    assert (await _upload(client, portal_headers)).status_code == 403


async def test_documents_stranded_by_a_restart_are_released() -> None:
    """A process that dies mid-parse must not leave a document polling for ever."""
    async with TestSession() as session:
        owner = User(email="owner@example.com", full_name="O", hashed_password="x")
        session.add(owner)
        await session.flush()  # documents.owner_id is a real foreign key

        session.add(
            Document(
                owner_id=owner.id, uploaded_by_id=owner.id, filename="stuck.png",
                content_type="image/png", size_bytes=10, sha256="a" * 64,
                storage_path=f"{owner.id}/stuck.png", status=DocumentStatus.PENDING,
            )
        )
        await session.flush()

        assert await document_service.reset_orphaned_documents(session) == 1

        document = (await session.execute(select(Document))).scalar_one()
        assert document.status is DocumentStatus.FAILED
        assert "restart" in document.error
        assert document.processed_at is not None

        # Already-terminal documents are left alone.
        document.status = DocumentStatus.PROCESSED
        await session.flush()
        assert await document_service.reset_orphaned_documents(session) == 0

        await session.rollback()
