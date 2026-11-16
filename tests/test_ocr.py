"""Tests for the PDF → OpenCV → OCR pipeline.

Pipeline stages that need OpenCV / PyMuPDF are skipped when those libraries
are not installed.  The OCR engine itself is always replaced by a fake so the
tests never download PaddleOCR models; one opt-in end-to-end test runs real
PaddleOCR when ``RUN_OCR_E2E=1``.
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from httpx import AsyncClient

from app.core.ocr_engine import OcrLine, get_ocr_engine
from app.exceptions import ServiceUnavailableError
from app.main import app
from app.services import ocr_service

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
pymupdf = pytest.importorskip("pymupdf")

EXTRACT_URL = "/api/v1/ocr/extract"
STATUS_URL = "/api/v1/ocr/status"

SAMPLE_TEXT = [
    "TAX INVOICE",
    "Invoice No: INV-2026-0042",
    "Date: 15/01/2026",
    "Seller GSTIN: 27AAPFU0939F1ZV",
    "Buyer GSTIN: 07AAGFF2194N1Z1",
    "HSN 998311 Consulting Rs. 200.00",
    "Grand Total Rs. 275.00",
]


class FakeEngine:
    """Returns canned lines and records what it was given."""

    name = "fake"

    def __init__(self, lines: list[str] | None = None) -> None:
        self.lines = lines if lines is not None else SAMPLE_TEXT
        self.calls: list[tuple[int, int, int]] = []

    def recognize(self, image: np.ndarray) -> list[OcrLine]:
        self.calls.append(image.shape)
        return [
            OcrLine(text=t, confidence=0.9, box=[[0, i * 10], [100, i * 10], [100, i * 10 + 9], [0, i * 10 + 9]])
            for i, t in enumerate(self.lines)
        ]


# ── Fixtures ───────────────────────────────────────────────────────────────


def make_pdf(lines: list[str], pages: int = 1, rotate: float = 0.0) -> bytes:
    """Builds a small PDF with real text using PyMuPDF."""
    document = pymupdf.open()
    for _ in range(pages):
        page = document.new_page(width=595, height=842)
        y = 72
        for line in lines:
            page.insert_text((72, y), line, fontsize=14, rotate=int(rotate))
            y += 24
    data = document.tobytes()
    document.close()
    return data


def make_png(text: str = "Hello OCR", angle: float = 0.0) -> bytes:
    """Renders text onto a white image (optionally rotated) and encodes as PNG."""
    image = np.full((400, 800, 3), 255, dtype=np.uint8)
    cv2.putText(image, text, (60, 200), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 4)
    if angle:
        image = ocr_service.rotate_image(image, angle)
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return buffer.tobytes()


@pytest_asyncio.fixture()
async def fake_engine(client: AsyncClient) -> AsyncGenerator[FakeEngine, None]:
    """Overrides the OCR engine dependency for the duration of a test."""
    engine = FakeEngine()
    app.dependency_overrides[get_ocr_engine] = lambda: engine
    yield engine
    app.dependency_overrides.pop(get_ocr_engine, None)


# ── Stage 1: rasterisation and decoding ────────────────────────────────────


def test_pdf_to_images_renders_each_page() -> None:
    images = ocr_service.pdf_to_images(make_pdf(SAMPLE_TEXT, pages=3), dpi=100)
    assert len(images) == 3
    height, width, channels = images[0].shape
    assert channels == 3
    # 595x842 pt at 100 dpi ≈ 826x1169 px
    assert 800 < width < 850 and 1140 < height < 1200


def test_pdf_to_images_rejects_excess_pages_before_rendering(monkeypatch) -> None:
    def no_allocation(*args, **kwargs):
        pytest.fail("page count must be checked before raster allocation")

    monkeypatch.setattr(pymupdf.Page, "get_pixmap", no_allocation)
    with pytest.raises(ocr_service.PayloadTooLargeError, match="5 pages.*2 page limit"):
        ocr_service.pdf_to_images(make_pdf(SAMPLE_TEXT, pages=5), dpi=72, max_pages=2)


def test_pdf_text_layer_rejects_excess_pages() -> None:
    with pytest.raises(ocr_service.PayloadTooLargeError, match="3 pages.*2 page limit"):
        ocr_service.pdf_text_layer(make_pdf(SAMPLE_TEXT, pages=3), max_pages=2)


@pytest.mark.parametrize("parser", [False, True])
def test_extract_document_rejects_excess_pdf_pages_before_engine_work(parser) -> None:
    class Provider:
        def parse_document(self, *args):
            pytest.fail("oversized PDF must not be sent to the provider")

    class Local:
        def recognize(self, *args):
            pytest.fail("oversized PDF must not reach local OCR")

    with pytest.raises(ocr_service.PayloadTooLargeError, match="3 pages.*2 page limit"):
        ocr_service.extract_document(
            make_pdf(SAMPLE_TEXT, pages=3), "invoice.pdf", Provider() if parser else Local(),
            dpi=72, max_pages=2,
        )


def test_direct_parser_rejects_excess_pdf_pages_before_upload() -> None:
    class Provider:
        def parse_document(self, *args):
            pytest.fail("direct parser helper must validate before provider upload")

    with pytest.raises(ocr_service.PayloadTooLargeError, match="3 pages.*2 page limit"):
        ocr_service.parse_with_document_parser(
            make_pdf(SAMPLE_TEXT, pages=3), "invoice.pdf", Provider(), max_pages=2
        )


def test_parser_excess_output_is_rejected_instead_of_silently_sliced() -> None:
    from types import SimpleNamespace

    class Provider:
        def parse_document(self, *args):
            return [SimpleNamespace(page_number=n, text="page") for n in (1, 2, 3)]

    with pytest.raises(ocr_service.PayloadTooLargeError, match="3 pages.*2 page limit"):
        ocr_service.parse_with_document_parser(
            make_pdf(SAMPLE_TEXT), "invoice.pdf", Provider(), max_pages=2
        )


def test_pdf_to_images_rejects_garbage() -> None:
    with pytest.raises(Exception) as exc:
        ocr_service.pdf_to_images(b"%PDF-1.4 not really a pdf")
    assert "readable PDF" in str(exc.value)


def test_decode_image_and_reject_garbage() -> None:
    image = ocr_service.decode_image(make_png())
    assert image.shape == (400, 800, 3)
    with pytest.raises(Exception) as exc:
        ocr_service.decode_image(b"not an image")
    assert "supported image" in str(exc.value)


def test_pdf_text_layer_reads_embedded_text() -> None:
    texts = ocr_service.pdf_text_layer(make_pdf(SAMPLE_TEXT))
    assert "INV-2026-0042" in texts[0]


# ── Stage 2: OpenCV preprocessing ──────────────────────────────────────────


def test_preprocess_returns_three_channel_image_and_no_skew_for_straight_text() -> None:
    image = ocr_service.decode_image(make_png())
    processed, skew = ocr_service.preprocess_image(image)
    assert processed.ndim == 3 and processed.shape[2] == 3
    assert abs(skew) < 0.5


def test_preprocess_deskews_rotated_text() -> None:
    tilted = ocr_service.decode_image(make_png(angle=4.0))
    estimated = ocr_service.estimate_skew(cv2.cvtColor(tilted, cv2.COLOR_BGR2GRAY))
    assert 2.5 < abs(estimated) < 5.5

    processed, corrected = ocr_service.preprocess_image(tilted)
    assert abs(corrected) > 2.5
    remaining = ocr_service.estimate_skew(cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY))
    assert abs(remaining) < abs(estimated)


def test_preprocess_can_be_disabled_or_binarised() -> None:
    image = ocr_service.decode_image(make_png())

    untouched, skew = ocr_service.preprocess_image(image, ocr_service.PreprocessOptions(enabled=False))
    assert untouched is image and skew == 0.0

    binary, _ = ocr_service.preprocess_image(image, ocr_service.PreprocessOptions(binarize=True))
    assert set(np.unique(binary)).issubset({0, 255})


# ── Stage 3: orchestration with a fake engine ──────────────────────────────


def test_extract_document_pdf_runs_engine_per_page() -> None:
    engine = FakeEngine()
    document = ocr_service.extract_document(
        make_pdf(SAMPLE_TEXT, pages=2), "inv.pdf", engine, dpi=72
    )
    assert document.source_type == "pdf"
    assert [p.page_number for p in document.pages] == [1, 2]
    assert len(engine.calls) == 2
    assert "INV-2026-0042" in document.full_text


def test_extract_document_uses_text_layer_when_requested() -> None:
    engine = FakeEngine(lines=["ENGINE SHOULD NOT RUN"])
    document = ocr_service.extract_document(
        make_pdf(SAMPLE_TEXT), "inv.pdf", engine, dpi=72, use_text_layer=True
    )
    assert engine.calls == []
    assert "Grand Total" in document.full_text
    assert all(line.confidence == 1.0 for line in document.pages[0].lines)


def test_extract_document_enforces_size_limit() -> None:
    with pytest.raises(Exception) as exc:
        ocr_service.extract_document(b"x" * (1024 * 1024 + 1), "big.pdf", FakeEngine(), max_mb=1)
    assert "1 MB" in str(exc.value)


def test_pdf_pixel_limit_checked_before_raster_allocation(monkeypatch) -> None:
    document = pymupdf.open()
    document.new_page(width=20_000, height=20_000)
    data = document.tobytes()
    document.close()

    def no_allocation(*args, **kwargs):
        pytest.fail("oversized page must be rejected before get_pixmap")

    monkeypatch.setattr(pymupdf.Page, "get_pixmap", no_allocation)
    with pytest.raises(ocr_service.PayloadTooLargeError, match="pixel limit"):
        ocr_service.pdf_to_images(data, dpi=72)


def test_pdf_aggregate_limit_checked_before_first_raster(monkeypatch) -> None:
    data = make_pdf(SAMPLE_TEXT, pages=2)
    monkeypatch.setattr(ocr_service, "MAX_DOCUMENT_PIXELS", 600_000)

    def no_allocation(*args, **kwargs):
        pytest.fail("aggregate limit must be checked before rendering any page")

    monkeypatch.setattr(pymupdf.Page, "get_pixmap", no_allocation)
    with pytest.raises(ocr_service.PayloadTooLargeError, match="rendered document"):
        ocr_service.pdf_to_images(data, dpi=72)


def test_image_header_limit_checked_before_opencv_allocation(monkeypatch) -> None:
    import struct
    import zlib

    data = bytearray(make_png())
    data[16:24] = struct.pack(">II", 6000, 6000)
    data[29:33] = struct.pack(">I", zlib.crc32(data[12:29]))

    def no_allocation(*args, **kwargs):
        pytest.fail("image header must be checked before imdecode")

    monkeypatch.setattr(cv2, "imdecode", no_allocation)
    with pytest.raises(ocr_service.PayloadTooLargeError, match="pixel limit"):
        ocr_service.decode_image(bytes(data))


def test_preview_bounds_native_pdf_raster(monkeypatch) -> None:
    from app.services import document_qa

    document = pymupdf.open()
    document.new_page(width=20_000, height=20_000)
    data = document.tobytes()
    document.close()
    original_render = pymupdf.Page.get_pixmap
    sizes = []

    def checked_render(page, *args, **kwargs):
        matrix = kwargs["matrix"]
        assert page.rect.width * matrix.a <= 1800.01
        assert page.rect.height * matrix.d <= 1800.01
        raster = original_render(page, *args, **kwargs)
        sizes.append((raster.width, raster.height))
        return raster

    monkeypatch.setattr(pymupdf.Page, "get_pixmap", checked_render)
    png = document_qa.render_page(data, "application/pdf", {"page_number": 1})
    assert png.startswith(b"\x89PNG")
    assert sizes and max(sizes[0]) <= 1800


# ── Stage 4: invoice field extraction ──────────────────────────────────────


def test_extract_invoice_fields_from_text() -> None:
    text = "\n".join(SAMPLE_TEXT + ["Buyer GSTIN misread: 27AAPFU0939F1ZX", "SAC: 9983"])
    fields = ocr_service.extract_invoice_fields(text)
    assert fields.gstins == ["27AAPFU0939F1ZV", "07AAGFF2194N1Z1"]
    assert fields.invalid_gstins == ["27AAPFU0939F1ZX"]
    assert fields.invoice_numbers == ["INV-2026-0042"]
    assert fields.dates == ["2026-01-15"]
    assert fields.total_amount == 275.0
    assert 200.0 in fields.amounts
    assert fields.hsn_codes == ["998311", "9983"]
    assert fields.irn is None


def test_extract_invoice_fields_handles_more_date_formats_and_irn() -> None:
    irn = "f" * 64
    text = f"Invoice Date 2026-02-01\nDue: 3 Mar 2026\nIRN: {irn}\nTotal Amount INR 1,234.50"
    fields = ocr_service.extract_invoice_fields(text)
    assert fields.dates == ["2026-02-01", "2026-03-03"]
    assert fields.irn == irn
    assert fields.total_amount == 1234.5



# Lines exactly as PaddleOCR emitted them for a real GST tax invoice (one line
# per table cell, IRN wrapped, label and value on separate lines).
REAL_INVOICE_LINES = [
    "ORIGINAL FOR RECIPIENT", "TAX INVOICE", "Logo", "3MXYZ", "Registered Office:", "Tel-No:",
    "CIN:", "3MXYZ,CFVGB,,KARNATAKA,KARNATAKA,560023", "Tel-No:", "GSTIN: 2", "00", "IRN:",
    "def8077c6256c7742085a71875aad0d79207b2e260581875307d2cd519", "a7e57f",
    "Tax is Payable on Reverse", "No", "Transportation Mode:", "Charge:",
    "Invoice Serial Number:", "234694KF48", "Veh. No:", "Invoice Date:", "02-07-2020",
    "Date & Time of Supply:", "Invoice Currency Code:", "INR", "Place of Supply:", "Karnataka",
    "Details of Customer (Bill to)", "Details of Consignee (Ship to)", "Name:", "HDFC", "Name:",
    "leg name15", "Address:", "234,Karnataka", "Address:", "amr tech park", "State Name:", "DELHI",
    "State Name:", "KARNATAKA", "State Code:", "07", "State Code:", "29", "GSTIN:", "29", "SZ",
    "GSTIN:", "2", "MZ", "HSN Code", "QTY", "UOM", "Rate", "Total", "Disc", "Taxable", "CGST",
    "SGST", "IGST", "No", "Goods", "(GST)", "Value", "Rate", "Amount", "%", "1", "item15", "9401",
    "0.00", "19.00", "1,000.00", "6,400.00", "6.00%", "384.00", "6.00%", "384.00", "0.00%", "0.00",
    "Line Total:", "NaN", "6,400.00", "6,400.00", "384.00", "384.00", "0.00",
    "Invoice Value (In Words)", "Total", "10,000.00", "Freight Charges",
    "Loading and Packaging Charges", "Ten Thousand Rupees Only", "Insurance Charges",
    "Other Charges", "Invoice Total", "Order Reference:", "Terms & Conditions of sale", "3MXYZ",
]


def test_extract_fields_from_real_invoice_ocr_lines() -> None:
    """Label/value pairs split across OCR lines are recovered."""
    fields = ocr_service.extract_invoice_fields("\n".join(REAL_INVOICE_LINES))

    assert fields.invoice_numbers == ["234694KF48"]
    assert fields.dates == ["2020-07-02"]
    assert fields.irn == "def8077c6256c7742085a71875aad0d79207b2e260581875307d2cd519a7e57f"
    assert fields.hsn_codes == ["9401"]
    assert fields.gst_rates == [6.0, 0.0]
    assert fields.place_of_supply == "Karnataka"
    assert fields.place_of_supply_code == "29"
    assert fields.state_codes == ["07", "29"]
    assert fields.currency == "INR"
    assert fields.total_amount == 10000.0
    assert 6400.0 in fields.amounts
    # Redacted GSTINs on the sample cannot be recovered — and must not be invented.
    assert fields.gstins == [] and fields.invalid_gstins == []

    kv = fields.key_values
    assert kv["invoice serial number"] == ["234694KF48"]
    assert kv["name"] == ["HDFC", "leg name15"]
    assert kv["state code"] == ["07", "29"]
    assert "address" in kv and kv["address"] == ["234,Karnataka", "amr tech park"]


def test_extract_fields_when_ocr_drops_label_colons() -> None:
    """The fast model emitted these lines for the PDF: no colon after the label,
    and the reverse-charge label wrapped onto two lines."""
    lines = [
        "Tax is Payable on Reverse", "No", "Transportation Mode:", "Charge:",
        "Invoice Serial Number", "234694KF48", "Veh. No:", "Involce Date:", "02-07-2020",
        "Place of Supply", "Karnataka",
    ]
    fields = ocr_service.extract_invoice_fields("\n".join(lines))
    assert fields.invoice_numbers == ["234694KF48"]
    assert fields.reverse_charge is False
    assert fields.place_of_supply_code == "29"
    assert fields.key_values["invoice date"] == ["02-07-2020"]  # "Involce" repaired
    # "Charge:" must not swallow the following label as its value.
    assert "charge" not in fields.key_values


def test_key_values_skip_label_followed_by_label() -> None:
    """A label with no value is not paired with the *next* label."""
    kv = ocr_service.extract_key_values(["Tel-No:", "CIN:", "U12345KA2020PTC000001", "Fax:"])
    assert "tel-no" not in kv
    assert kv["cin"] == ["U12345KA2020PTC000001"]
    assert "fax" not in kv


def test_reverse_charge_and_numeric_place_of_supply() -> None:
    text = "Reverse Charge: Yes\nPlace of Supply: 27-Maharashtra\nInvoice No. AB/2026/001"
    fields = ocr_service.extract_invoice_fields(text)
    assert fields.reverse_charge is True
    assert fields.place_of_supply_code == "27"
    assert fields.invoice_numbers == ["AB/2026/001"]


def test_table_hsn_ignores_pincode_before_header() -> None:
    lines = [
        "Pincode: 560023", "560023", "HSN Code", "Total", "9401", "998311", "Line Total:", "123456",
    ]
    # "Total" as a column header must not stop the scan; "Line Total:" must.
    assert ocr_service._table_hsn_codes(lines) == ["9401", "998311"]


# ── Endpoint ───────────────────────────────────────────────────────────────


async def test_ocr_status(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    response = await client.get(STATUS_URL, headers=auth_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["engine"] == "paddleocr" and body["lang"] == "en"
    assert isinstance(body["available"], bool)


async def test_extract_endpoint_pdf(
    client: AsyncClient, auth_headers: dict[str, str], fake_engine: FakeEngine
) -> None:
    response = await client.post(
        f"{EXTRACT_URL}?dpi=72",
        files={"file": ("invoice.pdf", make_pdf(SAMPLE_TEXT), "application/pdf")},
        headers=auth_headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source_type"] == "pdf" and body["engine"] == "fake"
    assert body["page_count"] == 1
    assert body["pages"][0]["lines"][1]["text"] == "Invoice No: INV-2026-0042"
    assert body["extracted_fields"]["gstins"] == ["27AAPFU0939F1ZV", "07AAGFF2194N1Z1"]
    assert body["extracted_fields"]["total_amount"] == 275.0
    assert len(fake_engine.calls) == 1


async def test_extract_endpoint_image_with_options(
    client: AsyncClient, auth_headers: dict[str, str], fake_engine: FakeEngine
) -> None:
    response = await client.post(
        f"{EXTRACT_URL}?preprocess=true&binarize=true&deskew=false",
        files={"file": ("scan.png", make_png(), "image/png")},
        headers=auth_headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source_type"] == "image"
    # 800x400 input is upscaled so its longest side is 1600 px.
    assert body["pages"][0]["width"] == 1600 and body["pages"][0]["height"] == 800
    assert body["pages"][0]["skew_degrees"] == 0.0


async def test_extract_endpoint_rejects_bad_file_and_requires_auth(
    client: AsyncClient, auth_headers: dict[str, str], fake_engine: FakeEngine
) -> None:
    bad = await client.post(
        EXTRACT_URL, files={"file": ("x.txt", b"hello", "text/plain")}, headers=auth_headers
    )
    assert bad.status_code == 400
    assert bad.json()["error"] == "BAD_REQUEST"

    empty = await client.post(
        EXTRACT_URL, files={"file": ("x.pdf", b"", "application/pdf")}, headers=auth_headers
    )
    assert empty.status_code == 400

    anonymous = await client.post(EXTRACT_URL, files={"file": ("x.png", make_png(), "image/png")})
    assert anonymous.status_code == 401


async def test_extract_endpoint_reports_503_when_engine_missing(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    def unavailable() -> None:
        raise ServiceUnavailableError("OCR is not available: install requirements.txt.")

    app.dependency_overrides[get_ocr_engine] = unavailable
    try:
        response = await client.post(
            EXTRACT_URL, files={"file": ("x.png", make_png(), "image/png")}, headers=auth_headers
        )
    finally:
        app.dependency_overrides.pop(get_ocr_engine, None)
    assert response.status_code == 503
    assert response.json()["error"] == "SERVICE_UNAVAILABLE"


# ── Opt-in end-to-end with real PaddleOCR ──────────────────────────────────


@pytest.mark.skipif(not os.getenv("RUN_OCR_E2E"), reason="set RUN_OCR_E2E=1 to run real PaddleOCR")
def test_real_paddleocr_reads_rendered_pdf() -> None:
    pytest.importorskip("paddleocr")
    engine = get_ocr_engine()
    document = ocr_service.extract_document(make_pdf(SAMPLE_TEXT), "inv.pdf", engine, dpi=200)
    text = document.full_text.upper().replace(" ", "")
    assert "INV-2026-0042" in text
    fields = ocr_service.extract_invoice_fields(document.full_text)
    assert "27AAPFU0939F1ZV" in fields.gstins
