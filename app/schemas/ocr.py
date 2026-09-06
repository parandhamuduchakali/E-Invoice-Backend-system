"""Pydantic schemas for the OCR endpoint."""

from __future__ import annotations

from pydantic import BaseModel, Field


class OcrLineResponse(BaseModel):
    """One recognised text line.

    Attributes:
        text: Recognised string.
        confidence: Engine confidence in ``[0, 1]`` (1.0 for PDF text-layer lines).
        box: Four ``[x, y]`` corners of the text region in pixel coordinates
            of the processed page image; empty for text-layer lines.
    """

    text: str
    confidence: float
    box: list[list[float]] = Field(default_factory=list)


class OcrPageResponse(BaseModel):
    """OCR result for one page.

    Attributes:
        page_number: 1-based page index.
        width: Processed image width in pixels.
        height: Processed image height in pixels.
        skew_degrees: Rotation that was corrected during preprocessing.
        lines: Recognised lines in engine order.
        text: Lines joined with newlines.
    """

    page_number: int
    width: int
    height: int
    skew_degrees: float
    lines: list[OcrLineResponse]
    text: str


class ExtractedInvoiceFieldsResponse(BaseModel):
    """Best-effort structured values found in the recognised text.

    Attributes:
        gstins: Checksum-valid GSTINs in order of appearance.
        invalid_gstins: GSTIN-shaped strings that failed the check digit
            (likely OCR misreads worth reviewing).
        invoice_numbers: Candidate document numbers found near "Invoice No".
        dates: Dates normalised to ``YYYY-MM-DD``.
        amounts: Monetary amounts found with a currency marker or total label.
        total_amount: The value next to the last "total" label, if any.
        hsn_codes: HSN / SAC codes from an "HSN" label or the HSN column of the item table.
        gst_rates: Distinct percentage values seen on the document.
        irn: 64-hex Invoice Reference Number, re-joined if wrapped across lines.
        place_of_supply: Raw value after a "Place of Supply" label.
        place_of_supply_code: 2-digit GST state code resolved from that value.
        state_codes: Valid GST state codes found after "State Code" labels.
        reverse_charge: Yes/No value after a reverse-charge label, if present.
        currency: Value after a "Currency" label (e.g. ``INR``).
        key_values: Every ``Label: value`` pair found (label lower-cased);
            values are lists because labels repeat (bill-to vs ship-to).
    """

    gstins: list[str]
    invalid_gstins: list[str]
    invoice_numbers: list[str]
    dates: list[str]
    amounts: list[float]
    total_amount: float | None
    hsn_codes: list[str]
    gst_rates: list[float]
    irn: str | None
    place_of_supply: str | None
    place_of_supply_code: str | None
    state_codes: list[str]
    reverse_charge: bool | None
    currency: str | None
    key_values: dict[str, list[str]]


class OcrDocumentResponse(BaseModel):
    """Full OCR result for an uploaded document.

    Attributes:
        document_id: Stored document record created for this upload (use it as
            ``document_id`` when creating the invoice to keep the link).
        duplicate: True when the same file had been uploaded before; the stored
            record was reused and re-processed.
        filename: Original upload name.
        source_type: ``"pdf"`` or ``"image"``.
        engine: OCR engine identifier (e.g. ``"paddleocr"``).
        page_count: Number of pages processed.
        pages: Per-page results.
        full_text: All pages' text joined with blank lines.
        extracted_fields: Regex-derived invoice hints from ``full_text``.
    """

    document_id: int | None = None
    duplicate: bool = False
    filename: str
    source_type: str
    engine: str
    page_count: int
    pages: list[OcrPageResponse]
    full_text: str
    extracted_fields: ExtractedInvoiceFieldsResponse


class OcrStatusResponse(BaseModel):
    """Whether the OCR stack is installed and how it is configured."""

    available: bool
    engine: str
    profile: str
    lang: str
    dpi: int
    max_file_mb: int
    max_pages: int
