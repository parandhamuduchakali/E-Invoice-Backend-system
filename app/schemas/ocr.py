"""Pydantic schemas for the OCR endpoint."""

from __future__ import annotations

import logging
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from app.services.document_classifier import DocumentKind

logger = logging.getLogger(__name__)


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


class ExtractedLineItemResponse(BaseModel):
    """One row of the invoice's item table as read off the page.

    Attributes:
        description: Item description (``PrdDesc``).
        hsn_code: HSN / SAC code when the table has that column.
        quantity: Units billed.
        unit: Unit quantity code (``NOS``, ``KGS`` …) when present.
        unit_price: Price per unit.
        discount: Row-level discount.
        gst_rate: GST percentage for the row.
        amount: Row amount as printed on the document (the taxable value where
            the table prints one).
        confidence: Mean OCR confidence of the cells the row was built from.
        warnings: Why the row should not be trusted as-is — arithmetic that
            does not reconcile, an implausible GST rate. Empty means the row
            is internally consistent.
    """

    description: str
    hsn_code: str | None = None
    quantity: float | None = None
    unit: str | None = None
    unit_price: float | None = None
    discount: float | None = None
    gst_rate: float | None = None
    amount: float | None = None
    confidence: float = 1.0
    warnings: list[str] = Field(default_factory=list)


class PartyDetailsResponse(BaseModel):
    """One party named on the document, with everything read about them.

    Attributes:
        legal_name: Registered name as printed.
        trade_name: Trading name where printed separately.
        gstin: Checksum-valid GSTIN, or null.
        address: Address lines joined with ", ".
        place: City / town / village.
        state: State name as printed.
        state_code: 2-digit GST state code, derived from the GSTIN when the
            document does not print one.
        pincode: 6-digit postal code.
    """

    legal_name: str | None = None
    trade_name: str | None = None
    gstin: str | None = None
    address: str | None = None
    place: str | None = None
    state: str | None = None
    state_code: str | None = None
    pincode: str | None = None


class DocumentDetailsResponse(BaseModel):
    """The document's own identity and the transaction it describes.

    Attributes:
        document_type: ``INV`` / ``CRN`` / ``DBN`` where determinable.
        document_type_label: The words the document used ("Tax Invoice").
        document_number: The supplier's own document number, any format.
        document_date: Issue date, ``YYYY-MM-DD``.
        preceding_invoice_number: Original document a credit/debit note amends.
        preceding_invoice_date: That document's date.
        irn: 64-hex Invoice Reference Number.
        ack_no: IRP acknowledgement number.
        ack_date: IRP acknowledgement timestamp, as printed.
        supply_type: ``B2B`` / ``B2C`` / ``SEZWP`` / ``EXPWP`` …
        is_service: Whether the document says the supply is a service.
        place_of_supply: Place of supply as printed.
        place_of_supply_code: 2-digit state code for it.
        reverse_charge: Whether reverse charge applies.
        currency: Currency code where printed.
    """

    document_type: str | None = None
    document_type_label: str | None = None
    document_number: str | None = None
    document_date: str | None = None
    preceding_invoice_number: str | None = None
    preceding_invoice_date: str | None = None
    irn: str | None = None
    ack_no: str | None = None
    ack_date: str | None = None
    supply_type: str | None = None
    is_service: bool | None = None
    place_of_supply: str | None = None
    place_of_supply_code: str | None = None
    reverse_charge: bool | None = None
    currency: str | None = None


class TaxTotalsResponse(BaseModel):
    """Document-level money, as printed.

    Attributes:
        assessable_value: Total taxable value before GST.
        igst_value: Total IGST.
        cgst_value: Total CGST.
        sgst_value: Total SGST / UTGST.
        total_invoice_value: Final payable including tax.
        round_off: Rounding adjustment where printed.
    """

    assessable_value: float | None = None
    igst_value: float | None = None
    cgst_value: float | None = None
    sgst_value: float | None = None
    total_invoice_value: float | None = None
    round_off: float | None = None


class FieldEvidenceResponse(BaseModel):
    """Why a field holds the value it does.

    Attributes:
        field_name: Canonical name, e.g. ``supplier_gstin``.
        value: The value as extracted.
        matched_label: The document text that identified it, where a label did.
        method: ``label`` / ``layout`` / ``pattern`` / ``fuzzy`` / ``derived`` /
            ``context``.
        confidence: 0-1, ordinal rather than calibrated — it ranks "read off an
            explicit label" above "inferred from position", so a reviewer knows
            where to look first. Not a probability.
        section: ``supplier`` / ``recipient`` / ``shipping`` / ``dispatch`` /
            ``document``.
    """

    field_name: str
    value: Any = None
    matched_label: str | None = None
    method: str
    confidence: float
    section: str


class StructuredInvoiceResponse(BaseModel):
    """The e-invoice field set with every value attributed to its role.

    The flat lists on :class:`ExtractedInvoiceFieldsResponse` say *what* is on
    the page; this says *whose* it is — which GSTIN belongs to the supplier and
    which to the buyer. Fields with no evidence are null rather than filled
    from a plausible neighbour.

    Attributes:
        document: The document's identity and transaction type.
        supplier: The issuing party.
        recipient: The billed party ("Bill To").
        shipping: The consignee ("Ship To"), when different from the recipient.
        dispatch: The dispatch location, when different from the supplier.
        totals: Document-level money.
        warnings: Cross-field checks that did not hold — a GSTIN whose state
            prefix contradicts the printed state code, tax that does not add up
            to the total.
        evidence: One entry per field that was filled.
    """

    document: DocumentDetailsResponse = Field(default_factory=DocumentDetailsResponse)
    supplier: PartyDetailsResponse = Field(default_factory=PartyDetailsResponse)
    recipient: PartyDetailsResponse = Field(default_factory=PartyDetailsResponse)
    shipping: PartyDetailsResponse = Field(default_factory=PartyDetailsResponse)
    dispatch: PartyDetailsResponse = Field(default_factory=PartyDetailsResponse)
    totals: TaxTotalsResponse = Field(default_factory=TaxTotalsResponse)
    warnings: list[str] = Field(default_factory=list)
    evidence: list[FieldEvidenceResponse] = Field(default_factory=list)


class DocumentClassificationResponse(BaseModel):
    """What kind of document the scan is, decided before the fields are read.

    Attributes:
        kind: The recognised kind.
        label: Human-readable name for it.
        confidence: 0-1, ordinal rather than calibrated — a clear title match
            ranks above a body-cue guess, which is what a reviewer needs.
        invoice_like: Whether an invoice record can be created from this. A
            purchase order, proforma, challan or receipt is reviewed, not
            imported.
        document_type: ``INV`` / ``CRN`` / ``DBN`` when invoice-like, else null.
        evidence: The cues that fired, most influential first (``title:``,
            ``body:``, ``mentions:``, ``structure:``).
        runner_up: The second-placed kind when the call was close.
    """

    kind: DocumentKind
    label: str
    confidence: float
    invoice_like: bool
    document_type: Literal["INV", "CRN", "DBN"] | None
    evidence: list[str] = Field(default_factory=list)
    runner_up: DocumentKind | None = None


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
        line_items: Rows of the item table, recovered from the OCR box layout.
            Empty when the engine returned no box positions (PDF text layer,
            LlamaParse) or no item table was recognised.
        key_values: Every ``Label: value`` pair found (label lower-cased);
            values are lists because labels repeat (bill-to vs ship-to).
        structured: The same document with every value attributed to its role,
            plus per-field evidence and cross-field warnings. This is what the
            invoice form should be built from; the flat lists above remain for
            a reviewer scanning for anything the role assignment missed.
        classification: What kind of document this is. Read it first: the
            fields above are extracted from anything, and a purchase order
            produces a perfectly plausible set of them.
        extraction_method: ``rules`` or ``ai`` — which pipeline produced this.
        extraction_notes: Messages for the reviewer from the pipeline: values
            the model proposed that were not on the page, a fallback from AI
            to rules, printed charges the form cannot hold.
    """

    gstins: list[str] = Field(default_factory=list)
    invalid_gstins: list[str] = Field(default_factory=list)
    invoice_numbers: list[str] = Field(default_factory=list)
    dates: list[str] = Field(default_factory=list)
    amounts: list[float] = Field(default_factory=list)
    total_amount: float | None = None
    hsn_codes: list[str] = Field(default_factory=list)
    gst_rates: list[float] = Field(default_factory=list)
    irn: str | None = None
    place_of_supply: str | None = None
    place_of_supply_code: str | None = None
    state_codes: list[str] = Field(default_factory=list)
    reverse_charge: bool | None = None
    currency: str | None = None
    line_items: list[ExtractedLineItemResponse] = Field(default_factory=list)
    key_values: dict[str, list[str]] = Field(default_factory=dict)
    structured: StructuredInvoiceResponse = Field(default_factory=StructuredInvoiceResponse)
    # Default for documents stored before classification existed.
    classification: DocumentClassificationResponse = Field(
        default_factory=lambda: DocumentClassificationResponse(
            kind=DocumentKind.OTHER, label="Not classified", confidence=0.0, invoice_like=True, document_type=None,
            evidence=["scanned before document classification existed; re-run OCR to classify"],
        )
    )
    extraction_method: str = "rules"
    extraction_notes: list[str] = Field(default_factory=list)


def normalise_extracted_fields(stored: dict[str, Any] | None) -> dict[str, Any] | None:
    """Fills in keys that did not exist when a document was scanned.

    ``documents.extracted_fields`` is a JSON column written by whatever version
    of the extractor ran at the time, and it is re-served for as long as the
    document exists. A client told to read ``classification`` first — which is
    what the field is for — would otherwise break on every row scanned before
    that existed. Running the stored dict through the response model applies the
    same defaults a fresh scan gets.

    A row too old or too odd to validate is returned untouched rather than
    dropped: partial hints still beat none, and the caller can see the shape.
    """
    if stored is None:
        return None
    try:
        return ExtractedInvoiceFieldsResponse.model_validate(stored).model_dump()
    except ValidationError:
        logger.warning("Stored extracted_fields did not match the current schema; served as stored.")
        return stored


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


class PipelineInfoResponse(BaseModel):
    """One of the two extraction pipelines and whether this server can run it.

    Attributes:
        name: ``rules`` or ``ai`` — pass it as ``?pipeline=`` on upload or retry.
        label: Short name for a chooser.
        available: Whether it can run here right now.
        reason: Why not, when it cannot.
        ocr: The OCR backend it uses (``paddleocr``, ``llamaparse``, ``azure-vision``).
        extractor: ``rules`` or ``azure-openai:<deployment>``.
        data_leaves_server: The document or its text is sent to a third party.
        description: One sentence for the chooser.
    """

    name: str
    label: str
    available: bool
    reason: str
    ocr: str
    extractor: str
    data_leaves_server: bool
    description: str


class OcrStatusResponse(BaseModel):
    """Whether the OCR stack is installed and how it is configured.

    Attributes:
        available: The default OCR backend can run.
        engine: Its OCR engine.
        default_pipeline: Pipeline used when an upload names none.
        pipelines: Both pipelines with availability, so a client can offer the choice.
    """

    available: bool
    engine: str
    profile: str
    lang: str
    dpi: int
    max_file_mb: int
    max_pages: int
    default_pipeline: str = "rules"
    pipelines: list[PipelineInfoResponse] = Field(default_factory=list)
