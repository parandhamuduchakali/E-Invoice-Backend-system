"""Resource bounds, source integrity and transactional document guarantees."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
from types import SimpleNamespace

import pytest
from sqlalchemy import select, update

from app.api.v1.endpoints import document_qa as qa_endpoint
from app.api.v1.endpoints import documents as documents_endpoint
from app.core.ocr_engine import OcrLine
from app.exceptions import ConflictError, PayloadTooLargeError, ServiceUnavailableError
from app.models.document import Document, DocumentStatus
from app.models.user import User
from app.services import document_qa, document_service, ocr_service


class MemoryStorage:
    def __init__(self, data=b"source"):
        self.data = data
        self.deleted = []
        self.reads = []

    async def read(self, key):
        self.reads.append(key)
        return self.data

    async def delete(self, key):
        self.deleted.append(key)


async def stored_row(db):
    user = User(email="document-security@example.com", full_name="Test", hashed_password="x")
    db.add(user)
    await db.flush()
    document = Document(
        owner_id=user.id, uploaded_by_id=user.id, filename="source.png",
        content_type="image/png", size_bytes=6, sha256=sha256(b"source").hexdigest(),
        storage_path=f"{user.id}/source.png", status=DocumentStatus.PROCESSED,
        processed_at=datetime.now(UTC), retrieval_index={"pages": [], "chunks": []},
    )
    db.add(document)
    await db.commit()
    return user, document


async def test_upload_reader_limits_bytes_and_closes_spooled_file():
    class Upload:
        size = None
        closed = False
        requested = None

        async def read(self, size):
            self.requested = size
            return b"x" * size

        async def close(self):
            self.closed = True

    upload = Upload()
    with pytest.raises(PayloadTooLargeError):
        await document_service.read_upload(upload, 1)
    assert upload.requested == 1024 * 1024 + 1
    assert upload.closed


async def test_upload_declared_oversize_is_rejected_before_read():
    class Upload:
        size = 1024 * 1024 + 1
        closed = False

        async def read(self, size):
            pytest.fail("oversized upload should not be read")

        async def close(self):
            self.closed = True

    upload = Upload()
    with pytest.raises(PayloadTooLargeError):
        await document_service.read_upload(upload, 1)
    assert upload.closed


async def test_storage_key_cannot_point_to_another_workspace(db_session, monkeypatch):
    user, document = await stored_row(db_session)
    storage = MemoryStorage()
    monkeypatch.setattr(document_service, "get_storage", lambda: storage)
    document.storage_path = f"{user.id + 1}/source.png"
    with pytest.raises(ServiceUnavailableError, match="location is invalid"):
        await document_service.read_file(db_session, document.id, user.id)
    assert not storage.reads


async def test_download_and_visual_source_require_original_hash(db_session, monkeypatch):
    user, document = await stored_row(db_session)
    monkeypatch.setattr(document_service, "get_storage", lambda: MemoryStorage(b"edited"))
    with pytest.raises(ServiceUnavailableError, match="integrity check"):
        await document_service.read_file(db_session, document.id, user.id)


async def test_failed_document_delete_keeps_original_file(db_session, monkeypatch):
    user, document = await stored_row(db_session)
    document_id = document.id
    storage = MemoryStorage()
    monkeypatch.setattr(document_service, "get_storage", lambda: storage)

    async def fail_audit(*args, **kwargs):
        raise RuntimeError("audit unavailable")

    monkeypatch.setattr(documents_endpoint.audit_service, "record", fail_audit)
    with pytest.raises(RuntimeError, match="audit unavailable"):
        await documents_endpoint.delete_document(document_id, user, user.id, db_session)
    await db_session.rollback()
    assert (await db_session.execute(select(Document.id))).scalar_one() == document_id
    assert storage.deleted == []


async def test_retry_claim_uses_database_status(db_session):
    _, document = await stored_row(db_session)
    await db_session.execute(update(Document).where(Document.id == document.id).values(
        status=DocumentStatus.PENDING
    ).execution_options(synchronize_session=False))
    assert document.status == DocumentStatus.PROCESSED  # stale object in a competing request
    with pytest.raises(ConflictError, match="already being processed"):
        await document_service.mark_pending(db_session, document)


async def test_visual_index_cannot_overwrite_newer_ocr(db_session, monkeypatch):
    user, document = await stored_row(db_session)
    original_index = document.retrieval_index

    async def read_file(*args):
        return document, b"source"

    async def no_rate_limit(*args, **kwargs):
        pass

    async def racing_index(*args):
        await db_session.execute(update(Document).where(Document.id == document.id).values(
            processed_at=document.processed_at + timedelta(seconds=1),
        ).execution_options(synchronize_session=False))
        return {"pages": [], "chunks": [], "visual_model": "should-not-be-saved"}

    monkeypatch.setattr(document_service, "read_file", read_file)
    monkeypatch.setattr(qa_endpoint.rate_limit, "check", no_rate_limit)
    monkeypatch.setattr(qa_endpoint, "run_in_threadpool", racing_index)
    with pytest.raises(ConflictError, match="changed during indexing"):
        await qa_endpoint.index_visual(document.id, user, user.id, db_session)
    await db_session.refresh(document)
    assert document.retrieval_index == original_index


def test_index_rejects_different_source_fingerprint():
    document = SimpleNamespace(
        status=DocumentStatus.PROCESSED, sha256="a" * 64,
        retrieval_index={"source_sha256": "b" * 64},
    )
    with pytest.raises(ConflictError, match="does not match"):
        qa_endpoint.ready(document)


@pytest.mark.parametrize("failure", [RuntimeError("secret-token"), ServiceUnavailableError("secret-token")])
def test_ocr_failure_does_not_expose_backend_details(monkeypatch, failure):
    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(ocr_service, "extract_document", fail)
    document = SimpleNamespace(id=1, filename="source.png")
    with pytest.raises(ServiceUnavailableError) as error:
        document_service.run_ocr(document, b"source", object())
    assert "secret-token" not in str(error.value)
    assert "secret-token" not in document.error
    assert document.status == DocumentStatus.FAILED


def test_structured_citations_use_page_roles_not_global_model_roles():
    from tests.test_document_qa import source

    result, fields = source()
    fields.structured.supplier.legal_name = "thirty days"  # appears only as payment terms on page 2
    index = document_qa.build_index(result, fields)
    assert not any(
        c.get("record_type") == "field" and c["text"].startswith("supplier.legal_name: thirty days")
        for c in index["chunks"]
    )


def test_table_reconstruction_rejects_cubic_work():
    page = ocr_service.OcrPage(1, 1000, 1000, 0, [
        OcrLine(text=str(i), confidence=0.9, box=[
            [i * 4, i * 4], [i * 4 + 2, i * 4],
            [i * 4 + 2, i * 4 + 2], [i * 4, i * 4 + 2],
        ])
        for i in range(200)
    ])
    with pytest.raises(PayloadTooLargeError, match="too complex"):
        ocr_service.reconstruct_cells(page)


def test_provider_type_error_does_not_resubmit_document():
    class Parser:
        calls = 0

        def parse_document(self, data, filename, max_pages):
            self.calls += 1
            raise TypeError("provider implementation failed")

    parser = Parser()
    with pytest.raises(TypeError, match="implementation failed"):
        ocr_service.parse_with_document_parser(b"source", "source.pdf", parser, 20)
    assert parser.calls == 1


def test_output_text_and_source_page_numbers_are_bounded(monkeypatch):
    monkeypatch.setattr(ocr_service, "MAX_OCR_TEXT_CHARS", 5)
    page = ocr_service.OcrPage(1, 100, 100, 0, [OcrLine(text="sixsix", confidence=0.9)])
    result = ocr_service.OcrDocument("source.png", "image", "fake", [page])
    with pytest.raises(PayloadTooLargeError, match="text exceeds"):
        ocr_service.validate_ocr_result(result)
    page.page_number = 0
    with pytest.raises(ServiceUnavailableError, match="source page numbers"):
        ocr_service.validate_ocr_result(result)
