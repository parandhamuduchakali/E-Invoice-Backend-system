"""Grounding, isolation, absent evidence and provider failures for document Q&A."""

from dataclasses import asdict

import pytest

from app.core.ocr_engine import OcrLine
from app.models.document import Document, DocumentStatus
from app.schemas.qa import QuestionRequest
from app.services import document_qa, ocr_service
from tests.conftest import register_and_login


def source():
    pages = [
        ocr_service.OcrPage(
            1,
            100,
            200,
            0,
            [
                OcrLine(
                    text="Supplier: Acme Tools",
                    confidence=0.99,
                    box=[[10, 10], [90, 10], [90, 30], [10, 30]],
                ),
                OcrLine(
                    text="Invoice total: 1180.00",
                    confidence=0.98,
                    box=[[10, 160], [90, 160], [90, 180], [10, 180]],
                ),
            ],
        ),
        ocr_service.OcrPage(
            2, 100, 200, 0, [OcrLine(text="Payment terms: thirty days", confidence=0.99)]
        ),
    ]
    result = ocr_service.OcrDocument("invoice.png", "image", "test", pages)
    return result, ocr_service.extract_invoice_fields(result.full_text, pages=pages)


def test_index_preserves_page_and_region():
    index = document_qa.build_index(*source())
    response = document_qa.answer(index, QuestionRequest(question="What is the total?"))
    assert not response.abstained
    assert response.citations[0].page_number == 1
    assert response.citations[0].region is not None
    text_chunk = next(c for c in index["chunks"] if c["source"] == "text")
    assert text_chunk["region"] == [0.1, 0.05, 0.9, 0.9]
    assert "1180.00" in response.answer
    field_chunks = [c for c in index["chunks"] if c.get("record_type") == "field" and "total_invoice_value" in c["text"]]
    assert field_chunks and all(c["page_number"] == 1 for c in field_chunks)


def test_no_evidence_abstains_and_page_filter_does_not_leak():
    index = document_qa.build_index(*source())
    for request in [
        QuestionRequest(question="Unicorn spaceship"),
        QuestionRequest(question="total", page_number=2),
    ]:
        response = document_qa.answer(index, request)
        assert response.abstained and not response.citations


def test_visual_without_model_does_not_pretend_to_interpret_image():
    response = document_qa.answer(
        document_qa.build_index(*source()), QuestionRequest(question="Is there a signature?")
    )
    assert response.mode == "visual" and response.abstained
    assert response.citations and response.warnings


@pytest.mark.parametrize(
    "payload",
    [
        {"answer": "Invented answer", "citation_ids": ["E999"]},
        {"answer": "Uncited answer", "citation_ids": []},
        {"answer": "", "citation_ids": ["E1"]},
    ],
)
def test_model_cannot_invent_citation(payload):
    class Model:
        def answer_question(self, *args):
            return payload

    response = document_qa.answer(
        document_qa.build_index(*source()), QuestionRequest(question="total"), model=Model()
    )
    assert response.abstained and response.warnings
    assert "Invented answer" not in response.answer


def test_model_failure_keeps_evidence():
    class Model:
        def answer_question(self, *args):
            raise RuntimeError("provider down")

    response = document_qa.answer(
        document_qa.build_index(*source()), QuestionRequest(question="total"), model=Model()
    )
    assert response.abstained and response.citations
    assert "provider down" not in response.answer


def test_blank_question_rejected():
    with pytest.raises(ValueError):
        QuestionRequest(question="   ")


def test_generic_table_query_recovers_rows_without_literal_word_items():
    index = {
        "pages": [],
        "chunks": [
            {
                "page_number": 2,
                "text": "description: Chair; quantity: 2",
                "source": "table",
                "region": None,
                "vector": document_qa.embed("description: Chair; quantity: 2"),
            }
        ],
    }
    response = document_qa.answer(index, QuestionRequest(question="List all items"))
    assert not response.abstained and response.mode == "hybrid"
    assert response.citations[0].source == "table" and response.citations[0].page_number == 2


async def test_api_workspace_isolation_and_existing_document_guidance(client, db_session):
    from sqlalchemy import select

    from app.models.user import User

    owner = await register_and_login(client, "qa-owner@example.com")
    other = await register_and_login(client, "qa-other@example.com")
    user = (
        await db_session.execute(select(User).where(User.email == "qa-owner@example.com"))
    ).scalar_one()
    result, fields = source()
    document = Document(
        owner_id=user.id,
        uploaded_by_id=user.id,
        filename="test.png",
        content_type="image/png",
        size_bytes=10,
        sha256="a" * 64,
        storage_path="test.png",
        status=DocumentStatus.PROCESSED,
        full_text=result.full_text,
        extracted_fields=asdict(fields),
        retrieval_index=document_qa.build_index(result, fields),
    )
    db_session.add(document)
    await db_session.commit()
    url = f"/api/v1/documents/{document.id}"
    for suffix, method in [
        ("/retrieval", "get"),
        ("/ask", "post"),
        ("/pages/1", "get"),
        ("/index-visual", "post"),
    ]:
        kwargs = {"json": {"question": "total"}} if suffix == "/ask" else {}
        response = await getattr(client, method)(url + suffix, headers=other, **kwargs)
        assert response.status_code == 404, response.text
    response = await client.post(url + "/ask", headers=owner, json={"question": "total"})
    assert response.status_code == 200, response.text
    assert response.json()["citations"][0]["page_number"] == 1
    response = await client.post(
        url + "/ask", headers=owner, json={"question": "total", "page_number": 999}
    )
    assert response.status_code == 400
    document.retrieval_index = None
    await db_session.commit()
    response = await client.post(url + "/ask", headers=owner, json={"question": "total"})
    assert response.status_code == 409 and "Re-run OCR" in response.text
