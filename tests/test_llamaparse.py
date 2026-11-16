"""Tests for the LlamaParse (cloud) OCR backend — the network call is mocked."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.core import llamaparse_engine as lp
from app.core.ocr_engine import backend_available, build_engine
from app.exceptions import BadRequestError, ServiceUnavailableError
from app.services import ocr_service

# What LlamaParse's `text` view of the sample GST invoice would look like:
# one cell per line, exactly like our PaddleOCR output.
PAGE_TEXT = "\n".join([
    "TAX INVOICE", "GSTIN: 27AAPFU0939F1ZV", "IRN:",
    "def8077c6256c7742085a71875aad0d79207b2e260581875307d2cd519", "a7e57f",
    "Invoice Serial Number:", "234694KF48", "Invoice Date:", "02-07-2020",
    "Place of Supply:", "Karnataka", "State Code:", "29",
    "HSN Code", "9401", "6.00%", "Total", "10,000.00",
])
PAGE_MARKDOWN = "| S.No | Description | HSN |\n|---|---|---|\n| 1 | item15 | 9401 |\n\n## Total\n10,000.00"


def fake_response(status: str = "COMPLETED", *, text: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        job=SimpleNamespace(status=status),
        text=SimpleNamespace(pages=[SimpleNamespace(text=PAGE_TEXT)]) if text else None,
        markdown=SimpleNamespace(pages=[SimpleNamespace(markdown=PAGE_MARKDOWN)]),
    )


@pytest.fixture()
def engine(monkeypatch: pytest.MonkeyPatch) -> lp.LlamaParseEngine:
    monkeypatch.setattr(lp, "llamaparse_dependencies_available", lambda: True)
    eng = lp.LlamaParseEngine(api_key="llx-test", tier="cost_effective")
    monkeypatch.setattr(eng, "_parse_remote", lambda data, filename: fake_response())
    return eng


def test_requires_api_key_and_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ServiceUnavailableError, match="LLAMA_CLOUD_API_KEY"):
        lp.LlamaParseEngine(api_key="")
    monkeypatch.setattr(lp, "llamaparse_dependencies_available", lambda: False)
    with pytest.raises(ServiceUnavailableError, match="llama-cloud"):
        lp.LlamaParseEngine(api_key="llx-test")


def test_unknown_tier_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lp, "llamaparse_dependencies_available", lambda: True)
    assert lp.LlamaParseEngine(api_key="k", tier="bogus").tier == "cost_effective"
    assert lp.LlamaParseEngine(api_key="k", tier="agentic").tier == "agentic"


def test_parse_document_returns_pages(engine: lp.LlamaParseEngine) -> None:
    pages = engine.parse_document(b"%PDF-1.4 fake", "invoice.pdf")
    assert len(pages) == 1
    assert pages[0].page_number == 1
    assert "234694KF48" in pages[0].text
    assert pages[0].markdown == PAGE_MARKDOWN


def test_parse_document_falls_back_to_markdown_text(engine: lp.LlamaParseEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "_parse_remote", lambda d, f: fake_response(text=False))
    page = engine.parse_document(b"data", "scan.png")[0]
    # Table cells become one line each; separator rows and heading markers are dropped.
    assert page.text.splitlines() == ["S.No", "Description", "HSN", "1", "item15", "9401", "Total", "10,000.00"]


def test_failed_job_and_transport_errors(engine: lp.LlamaParseEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "_parse_remote", lambda d, f: fake_response(status="FAILED"))
    with pytest.raises(BadRequestError, match="FAILED"):
        engine.parse_document(b"data", "bad.pdf")

    def boom(d: bytes, f: str) -> None:
        raise ConnectionError("dns")

    monkeypatch.setattr(engine, "_parse_remote", boom)
    with pytest.raises(ServiceUnavailableError, match="LlamaParse request failed"):
        engine.parse_document(b"data", "bad.pdf")


def test_extract_document_uses_parser_and_extracts_gst_fields(engine: lp.LlamaParseEngine) -> None:
    """The service bypasses rasterisation and the field extractor works on the parser text."""
    pymupdf = pytest.importorskip("pymupdf")
    with pymupdf.open() as source:
        source.new_page()
        pdf_bytes = source.tobytes()
    document = ocr_service.extract_document(pdf_bytes, "invoice.pdf", engine, dpi=300)
    assert document.engine == "llamaparse"
    assert document.source_type == "pdf"
    assert document.pages[0].width == 0  # nothing was rendered locally
    assert all(line.confidence == 1.0 for line in document.pages[0].lines)

    fields = ocr_service.extract_invoice_fields(document.full_text)
    assert fields.invoice_numbers == ["234694KF48"]
    assert fields.irn == "def8077c6256c7742085a71875aad0d79207b2e260581875307d2cd519a7e57f"
    assert fields.hsn_codes == ["9401"]
    assert fields.place_of_supply_code == "29"
    assert fields.gstins == ["27AAPFU0939F1ZV"]
    assert fields.total_amount == 10000.0


def test_backend_selection_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lp, "llamaparse_dependencies_available", lambda: True)
    cloud = SimpleNamespace(ocr_backend="llamaparse", llama_cloud_api_key="llx-k", llamaparse_tier="fast", llamaparse_timeout_seconds=30)
    built = build_engine(cloud)
    assert isinstance(built, lp.LlamaParseEngine) and built.tier == "fast"
    assert backend_available(cloud) is True

    no_key = SimpleNamespace(**{**cloud.__dict__, "llama_cloud_api_key": ""})
    assert backend_available(no_key) is False
    with pytest.raises(ServiceUnavailableError):
        build_engine(no_key)
