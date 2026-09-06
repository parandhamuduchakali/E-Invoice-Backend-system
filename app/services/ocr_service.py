"""Document OCR pipeline: PDF → images (PyMuPDF) → clean-up (OpenCV) → text (PaddleOCR).

Stages
------
1. :func:`pdf_to_images` rasterises each PDF page to a BGR ``numpy`` array.
   :func:`decode_image` does the same for PNG / JPEG uploads.
2. :func:`preprocess_image` applies OpenCV clean-up: grayscale, upscale of
   small images, optional denoise, deskew, optional adaptive binarisation.
   PaddleOCR expects 3 channels, so the result is converted back to BGR.
3. The injected :class:`~app.core.ocr_engine.OcrEngine` recognises text lines.
4. :func:`extract_invoice_fields` pulls GSTINs, invoice numbers, dates,
   amounts, HSN codes, place of supply and more out of the recognised text so
   the result can pre-fill an e-invoice.

The OpenCV / PyMuPDF imports are deferred to call time so the module can be
imported (and the rest of the API served) without them.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from app.core import gst
from app.core.ocr_engine import OcrEngine, OcrLine
from app.exceptions import BadRequestError, PayloadTooLargeError

__all__ = ["OcrEngine"]  # re-exported for type hints in callers

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF"


# ── Options and results ────────────────────────────────────────────────────


@dataclass(frozen=True)
class PreprocessOptions:
    """Switches for the OpenCV clean-up stage.

    Attributes:
        enabled: Skip all clean-up when False (raw render goes to the engine).
        upscale_min_side: Enlarge images whose longest side is below this many
            pixels so small table text is legible to the recogniser. 0 disables.
        denoise: Apply a median blur to remove salt-and-pepper noise. Off by
            default — on clean digital renders it smears thin strokes and
            measurably hurts recognition of small text.
        deskew: Estimate and correct small page rotations.
        binarize: Apply adaptive thresholding. Often helps scanned paper,
            can hurt clean digital renders — off by default.
        max_skew_degrees: Ignore estimated skew larger than this (likely a
            mis-detection rather than a tilted scan).
    """

    enabled: bool = True
    upscale_min_side: int = 1600
    denoise: bool = False
    deskew: bool = True
    binarize: bool = False
    max_skew_degrees: float = 15.0


@dataclass
class OcrPage:
    """OCR output for one page / image."""

    page_number: int
    width: int
    height: int
    skew_degrees: float
    lines: list[OcrLine] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)


@dataclass
class OcrDocument:
    """OCR output for a whole upload."""

    filename: str
    source_type: str  # "pdf" | "image"
    engine: str
    pages: list[OcrPage] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.text for page in self.pages)


# ── Stage 1: bytes → images ────────────────────────────────────────────────


def is_pdf(data: bytes) -> bool:
    """True when the payload starts with the PDF magic bytes."""
    return data[:4] == PDF_MAGIC


def pdf_to_images(pdf_bytes: bytes, dpi: int = 200, max_pages: int = 20) -> list[np.ndarray]:
    """Rasterises each page of a PDF into a BGR ``uint8`` array.

    Args:
        pdf_bytes: Raw PDF content.
        dpi: Render resolution. 200 is a good OCR trade-off; 300 for small print.
        max_pages: Stop after this many pages.

    Returns:
        One array per page, in page order.

    Raises:
        BadRequestError: When the bytes are not a readable PDF.
    """
    import numpy as np
    import pymupdf

    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:  # pymupdf raises several concrete types
        raise BadRequestError("The uploaded file is not a readable PDF.") from exc

    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)
    images: list[np.ndarray] = []

    with document:
        if document.is_encrypted and not document.authenticate(""):
            raise BadRequestError("The PDF is password protected.")
        for index, page in enumerate(document):
            if index >= max_pages:
                logger.info("PDF has more than %d pages; extra pages skipped.", max_pages)
                break
            pixmap = page.get_pixmap(matrix=matrix, alpha=False, colorspace=pymupdf.csRGB)
            rgb = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                pixmap.height, pixmap.width, pixmap.n
            )
            images.append(rgb[:, :, ::-1].copy())  # RGB → BGR for OpenCV
    return images


def pdf_text_layer(pdf_bytes: bytes, max_pages: int = 20) -> list[str]:
    """Returns the embedded text of each PDF page ('' for image-only pages)."""
    import pymupdf

    texts: list[str] = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        for index, page in enumerate(document):
            if index >= max_pages:
                break
            texts.append(page.get_text("text").strip())
    return texts


def decode_image(data: bytes) -> np.ndarray:
    """Decodes PNG / JPEG / BMP / TIFF / WebP bytes into a BGR array.

    Raises:
        BadRequestError: When OpenCV cannot decode the bytes.
    """
    import cv2
    import numpy as np

    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise BadRequestError("The uploaded file is not a supported image (PNG, JPEG, TIFF, BMP, WebP).")
    return image


# ── Stage 2: OpenCV clean-up ───────────────────────────────────────────────


def estimate_skew(gray: np.ndarray) -> float:
    """Estimates page rotation in degrees from the ink pixels' minimum-area rectangle.

    Positive values mean the text is rotated counter-clockwise.

    Args:
        gray: Single-channel image.

    Returns:
        Angle in the range ``(-45, 45]``; ``0.0`` when there is too little ink.
    """
    import cv2
    import numpy as np

    _, inverted = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(inverted)
    if coords is None or len(coords) < 50:
        return 0.0
    angle = float(cv2.minAreaRect(coords)[-1])
    # OpenCV versions differ in the reported range ([-90, 0) vs [0, 90)).
    # A rectangle's orientation is only meaningful modulo 90°, so fold the
    # value into (-45, 45] regardless of convention.
    angle = angle % 90.0
    if angle > 45.0:
        angle -= 90.0
    return float(np.round(angle, 2))


def rotate_image(image: np.ndarray, degrees: float) -> np.ndarray:
    """Rotates an image about its centre, padding with white."""
    import cv2

    height, width = image.shape[:2]
    centre = (width / 2, height / 2)
    matrix = cv2.getRotationMatrix2D(centre, degrees, 1.0)
    border = (255, 255, 255) if image.ndim == 3 else 255
    return cv2.warpAffine(
        image, matrix, (width, height),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=border,
    )


def preprocess_image(
    image: np.ndarray, options: PreprocessOptions | None = None
) -> tuple[np.ndarray, float]:
    """Cleans a page image for OCR.

    Args:
        image: BGR or grayscale ``uint8`` array.
        options: Which steps to apply; defaults to :class:`PreprocessOptions`.

    Returns:
        ``(processed_bgr_image, skew_degrees_corrected)``.
    """
    import cv2

    opts = options or PreprocessOptions()
    if not opts.enabled:
        return image, 0.0

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()

    longest = max(gray.shape[:2])
    if opts.upscale_min_side and longest < opts.upscale_min_side:
        factor = opts.upscale_min_side / longest
        gray = cv2.resize(gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)

    if opts.denoise:
        gray = cv2.medianBlur(gray, 3)

    skew = 0.0
    if opts.deskew:
        estimated = estimate_skew(gray)
        if 0.3 <= abs(estimated) <= opts.max_skew_degrees:
            gray = rotate_image(gray, estimated)
            skew = estimated

    if opts.binarize:
        gray = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
        )

    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), skew


# ── Stage 3: orchestration ─────────────────────────────────────────────────


def _check_size(data: bytes, max_mb: int) -> None:
    if len(data) > max_mb * 1024 * 1024:
        raise PayloadTooLargeError(f"File exceeds the {max_mb} MB limit.")


def ocr_images(
    images: list[np.ndarray], engine: OcrEngine, options: PreprocessOptions
) -> list[OcrPage]:
    """Preprocesses and recognises a list of page images."""
    pages: list[OcrPage] = []
    for number, image in enumerate(images, start=1):
        processed, skew = preprocess_image(image, options)
        lines = engine.recognize(processed)
        height, width = processed.shape[:2]
        pages.append(OcrPage(number, width, height, skew, lines))
        logger.info("OCR page %d: %d lines (skew %.2f°).", number, len(lines), skew)
    return pages


def parse_with_document_parser(data: bytes, filename: str, parser: Any, max_pages: int) -> OcrDocument:
    """Runs a whole-document backend (e.g. LlamaParse) instead of the local pipeline.

    The document is sent as-is — no rasterisation or OpenCV clean-up happens
    locally — and each returned page becomes an :class:`OcrPage` whose lines are
    the parser's text lines (confidence 1.0, no bounding boxes).
    """
    pages: list[OcrPage] = []
    for parsed in parser.parse_document(data, filename)[:max_pages]:
        lines = [OcrLine(text=t, confidence=1.0) for t in parsed.text.splitlines() if t.strip()]
        pages.append(OcrPage(parsed.page_number, 0, 0, 0.0, lines))
        logger.info("%s page %d: %d lines.", parser.name, parsed.page_number, len(lines))
    return OcrDocument(
        filename=filename,
        source_type="pdf" if is_pdf(data) else "image",
        engine=parser.name,
        pages=pages,
    )


def extract_document(
    data: bytes,
    filename: str,
    engine: Any,
    *,
    dpi: int = 200,
    max_pages: int = 20,
    max_mb: int = 20,
    options: PreprocessOptions | None = None,
    use_text_layer: bool = False,
) -> OcrDocument:
    """Runs the full pipeline on an uploaded PDF or image.

    Args:
        data: Raw upload bytes.
        filename: Original filename (for the response and type sniffing).
        engine: Either an image-level :class:`~app.core.ocr_engine.OcrEngine`
            (PaddleOCR) or a whole-document parser exposing ``parse_document``
            (LlamaParse). The latter bypasses rasterisation and preprocessing.
        dpi: PDF render resolution.
        max_pages: Maximum PDF pages to process.
        max_mb: Maximum accepted upload size.
        options: OpenCV preprocessing switches.
        use_text_layer: For PDFs that already contain selectable text, use it
            instead of OCR for those pages (faster and exact).

    Returns:
        An :class:`OcrDocument` with one :class:`OcrPage` per page.

    Raises:
        PayloadTooLargeError: When the upload exceeds ``max_mb``.
        BadRequestError: When the bytes are neither a PDF nor a decodable image.
    """
    _check_size(data, max_mb)
    opts = options or PreprocessOptions()

    if hasattr(engine, "parse_document"):
        return parse_with_document_parser(data, filename, engine, max_pages)

    if is_pdf(data):
        images = pdf_to_images(data, dpi=dpi, max_pages=max_pages)
        if not images:
            raise BadRequestError("The PDF contains no pages.")

        text_layers = pdf_text_layer(data, max_pages=max_pages) if use_text_layer else []
        pages: list[OcrPage] = []
        for number, image in enumerate(images, start=1):
            embedded = text_layers[number - 1] if number - 1 < len(text_layers) else ""
            if embedded:
                height, width = image.shape[:2]
                lines = [OcrLine(text=t, confidence=1.0) for t in embedded.splitlines() if t.strip()]
                pages.append(OcrPage(number, width, height, 0.0, lines))
            else:
                pages.extend(
                    _renumber(ocr_images([image], engine, opts), number)
                )
        return OcrDocument(filename=filename, source_type="pdf", engine=engine.name, pages=pages)

    image = decode_image(data)
    pages = ocr_images([image], engine, opts)
    return OcrDocument(filename=filename, source_type="image", engine=engine.name, pages=pages)


def _renumber(pages: list[OcrPage], start: int) -> list[OcrPage]:
    for offset, page in enumerate(pages):
        page.page_number = start + offset
    return pages


# ── Stage 4: invoice field extraction ──────────────────────────────────────
#
# OCR output from tabular invoices arrives as one line per table cell, so a
# label ("Invoice Serial Number:") and its value ("234694KF48") are usually on
# consecutive lines rather than the same line.  Extraction therefore works on
# the line list first (label → same-line value, else next line) and falls back
# to whole-text regexes.

_GSTIN_RE = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")
_HEX_RUN_RE = re.compile(
    r"(?<![0-9a-zA-Z])[0-9a-f]{6,}(?:\s+[0-9a-f]{2,})*(?![0-9a-zA-Z])", re.IGNORECASE
)
_LABEL_LINE_RE = re.compile(
    r"^\s*(?P<label>[A-Za-z][A-Za-z0-9 &./()'\-]{1,48}?)\s*[:：]\s*(?P<value>.*?)\s*$"
)
# Labels that count even when OCR dropped the trailing colon (a cell boundary
# often swallows it).  Matched against the whole line, punctuation stripped.
_KNOWN_LABEL_RE = re.compile(
    r"^(?:(?:tax\s+)?invoice\s+(?:serial\s+)?(?:no|number|num|date)|invoice\s+currency\s+code"
    r"|bill\s+(?:no|number|date)|document\s+(?:no|number)|place\s+of\s+supply|state\s+(?:code|name)"
    r"|gstin|pan|cin|irn|ack(?:nowledgement)?\s+(?:no|date)|hsn\s+code|due\s+date|order\s+reference"
    r"|tax\s+is\s+payable\s+on\s+reverse(?:\s+charge)?|reverse\s+charge|transportation\s+mode"
    r"|veh(?:icle)?\.?\s+no|date\s*&\s*time\s+of\s+supply|name|address|tel-?\s*no|e-?mail)$",
    re.IGNORECASE,
)
# Frequent OCR confusions inside label words.
_LABEL_FIXES = (
    (re.compile(r"\binvo[il1]ce\b", re.IGNORECASE), "invoice"),
    (re.compile(r"\b[il1]nvoice\b", re.IGNORECASE), "invoice"),
    (re.compile(r"\bgst[il1]n\b", re.IGNORECASE), "gstin"),
)
_DOC_ID = r"([A-Z0-9][A-Z0-9\-/]*\d[A-Z0-9\-/]*)"
_INVOICE_NO_INLINE_RE = re.compile(
    r"\b(?:tax[ \t]+invoice|invoice|inv\.?|bill)\b[ \t]*(?:serial[ \t]*)?(?:no\.?|number|num\.?|#)"
    r"[ \t]*[:.\-]?[ \t]*" + _DOC_ID,
    re.IGNORECASE,
)
_INVOICE_NO_LABEL_RE = re.compile(
    r"^(?:tax\s+)?(?:invoice|inv\.?|bill|document|doc\.?)\s*(?:serial\s*)?(?:no\.?|number|num\.?|#)$",
    re.IGNORECASE,
)
_DATE_RES = [
    re.compile(r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})\b"),  # DD/MM/YYYY
    re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"),  # YYYY-MM-DD
    re.compile(
        r"\b(\d{1,2})\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?,?\s+(\d{4})\b",
        re.IGNORECASE,
    ),
]
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1
)}
_TOTAL_RE = re.compile(
    r"(?:grand\s*total|invoice\s*total|total\s*(?:amount|payable|due|invoice\s*value)?"
    r"|amount\s*(?:due|payable)|net\s*payable)"
    r"[^\d\-]{0,25}(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
_AMOUNT_RE = re.compile(r"(?:rs\.?|inr|₹|�)\s*([\d,]+(?:\.\d{1,2})?)", re.IGNORECASE)
_HSN_INLINE_RE = re.compile(r"\b(?:hsn|sac)\b[^\d]{0,12}(\d{4,8})\b", re.IGNORECASE)
_STANDALONE_CODE_RE = re.compile(r"^\d{4,8}$")
_PERCENT_RE = re.compile(r"\b(\d{1,2}(?:\.\d{1,2})?)\s*%")
_STATE_NAME_TO_CODE = {name.lower(): code for code, name in gst.GST_STATE_CODES.items()}


@dataclass
class ExtractedInvoiceFields:
    """Structured hints pulled from OCR text (best effort).

    Attributes:
        gstins: Checksum-valid GSTINs in order of appearance.
        invalid_gstins: GSTIN-shaped strings that failed the check digit.
        invoice_numbers: Document numbers found next to / below an invoice-number label.
        dates: Dates normalised to ``YYYY-MM-DD``.
        amounts: Amounts found with a currency marker or total label.
        total_amount: Value beside the last "total" label, if any.
        hsn_codes: HSN/SAC codes from an "HSN" label or the HSN column of an item table.
        gst_rates: Distinct percentage values seen (e.g. ``[6.0, 0.0]``).
        irn: 64-hex Invoice Reference Number, re-joined if wrapped across lines.
        place_of_supply: Raw value after a "Place of Supply" label.
        place_of_supply_code: 2-digit state code resolved from ``place_of_supply``.
        state_codes: Values after "State Code" labels that are valid GST codes.
        reverse_charge: True/False when a reverse-charge label has a Yes/No value.
        currency: Value after a "Currency" label (e.g. ``INR``).
        key_values: Every ``Label: value`` pair found, keyed by lower-cased label.
            Values are lists because labels repeat (bill-to vs ship-to).
    """

    gstins: list[str] = field(default_factory=list)
    invalid_gstins: list[str] = field(default_factory=list)
    invoice_numbers: list[str] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    amounts: list[float] = field(default_factory=list)
    total_amount: float | None = None
    hsn_codes: list[str] = field(default_factory=list)
    gst_rates: list[float] = field(default_factory=list)
    irn: str | None = None
    place_of_supply: str | None = None
    place_of_supply_code: str | None = None
    state_codes: list[str] = field(default_factory=list)
    reverse_charge: bool | None = None
    currency: str | None = None
    key_values: dict[str, list[str]] = field(default_factory=dict)


def _to_amount(raw: str) -> float | None:
    try:
        return round(float(raw.replace(",", "")), 2)
    except ValueError:
        return None


def _normalise_date(match: re.Match[str], pattern_index: int) -> str | None:
    """Converts a regex match into ``YYYY-MM-DD`` if it is a real date."""
    from datetime import date

    try:
        if pattern_index == 0:
            day, month, year = int(match[1]), int(match[2]), int(match[3])
        elif pattern_index == 1:
            year, month, day = int(match[1]), int(match[2]), int(match[3])
        else:
            day, year = int(match[1]), int(match[3])
            month = _MONTHS[match[2][:3].lower()]
        return date(year, month, day).isoformat()
    except (ValueError, KeyError):
        return None


def _normalise_label(label: str) -> str:
    """Lower-cases, collapses whitespace and repairs common OCR misreads."""
    text = re.sub(r"\s+", " ", label).strip().lower()
    for pattern, replacement in _LABEL_FIXES:
        text = pattern.sub(replacement, text)
    return text


def _split_label(line: str) -> tuple[str, str] | None:
    """Splits a line into ``(label, value)``.

    Accepts ``Label: value`` / ``Label:`` forms, and bare known labels such as
    ``"Invoice Serial Number"`` or ``"Invoice Serial Number."`` whose colon
    the OCR engine dropped.  Returns None when the line is not a label.
    """
    m = _LABEL_LINE_RE.match(line)
    if m:
        return _normalise_label(m.group("label")), m.group("value").strip()
    bare = _normalise_label(line.rstrip(" .:-"))
    if _KNOWN_LABEL_RE.match(bare):
        return bare, ""
    return None


def _is_label_only(line: str) -> bool:
    """True for lines like ``"Address:"`` — a label with no value."""
    split = _split_label(line)
    return split is not None and not split[1]


def extract_key_values(lines: list[str]) -> dict[str, list[str]]:
    """Pairs label lines with their value on the same or the next line.

    Args:
        lines: Recognised lines in reading order.

    Returns:
        Mapping of normalised lower-cased label → list of values in order of
        appearance.
    """
    pairs: dict[str, list[str]] = {}
    cleaned = [ln.strip() for ln in lines if ln.strip()]
    for index, line in enumerate(cleaned):
        split = _split_label(line)
        if split is None:
            continue
        label, value = split
        if not value and index + 1 < len(cleaned):
            candidate = cleaned[index + 1]
            if not _is_label_only(candidate):
                value = candidate
        if value:
            pairs.setdefault(label, []).append(value)
    return pairs


def _values_for(key_values: dict[str, list[str]], pattern: str) -> list[str]:
    """Returns all values whose label matches ``pattern``."""
    rx = re.compile(pattern, re.IGNORECASE)
    out: list[str] = []
    for label, values in key_values.items():
        if rx.search(label):
            out.extend(values)
    return out


def _find_irn(text: str) -> str | None:
    """Finds a 64-hex IRN even when OCR wrapped it across lines."""
    for m in _HEX_RUN_RE.finditer(text):
        joined = re.sub(r"\s+", "", m.group(0)).lower()
        if len(joined) == gst.IRN_LENGTH:
            return joined
    return None


def _table_hsn_codes(lines: list[str]) -> list[str]:
    """Collects standalone 4–8 digit lines that follow an ``HSN`` header line.

    Item tables put the HSN code in its own cell, so it surfaces as a line of
    pure digits after the column header.  Codes are collected until a totals
    row ("Line Total", "Sub Total", "Grand Total", "Invoice Total") is
    reached.  A bare "Total" is *not* a stop marker because it is also the
    name of a column in the header row.  Pincodes in the address block come
    *before* the header, so they are not picked up.
    """
    codes: list[str] = []
    in_table = False
    for raw in lines:
        line = raw.strip()
        lowered = line.lower()
        if not in_table:
            if "hsn" in lowered or lowered.startswith("sac"):
                in_table = True
            continue
        if lowered.startswith(("line total", "sub total", "subtotal", "grand total", "invoice total")):
            break
        if _STANDALONE_CODE_RE.match(line):
            codes.append(line)
    return codes


def extract_invoice_fields(text: str) -> ExtractedInvoiceFields:
    """Finds GST-relevant values in OCR text.

    GSTIN candidates are verified with the mod-36 check digit so OCR
    misreads are reported separately in ``invalid_gstins``.

    Args:
        text: Full recognised text of the document, one OCR line per line.

    Returns:
        :class:`ExtractedInvoiceFields` with de-duplicated values in order of
        appearance.
    """
    fields = ExtractedInvoiceFields()
    lines = text.splitlines()
    upper = text.upper()

    # ── Label / value pairs ───────────────────────────────────────────
    fields.key_values = extract_key_values(lines)

    # ── GSTIN / IRN ───────────────────────────────────────────────────
    for candidate in _dedupe(_GSTIN_RE.findall(upper)):
        try:
            fields.gstins.append(gst.validate_gstin(candidate))
        except ValueError:
            fields.invalid_gstins.append(candidate)
    fields.irn = _find_irn(text)

    # ── Invoice number: inline regex, then label→value pairs ──────────
    numbers = [m.group(1).upper() for m in _INVOICE_NO_INLINE_RE.finditer(text)]
    for label, values in fields.key_values.items():
        if _INVOICE_NO_LABEL_RE.match(label):
            numbers.extend(v.upper() for v in values if re.search(r"\d", v))
    fields.invoice_numbers = _dedupe(numbers)

    # ── Dates ─────────────────────────────────────────────────────────
    dates: list[str] = []
    for index, pattern in enumerate(_DATE_RES):
        for match in pattern.finditer(text):
            normalised = _normalise_date(match, index)
            if normalised:
                dates.append(normalised)
    fields.dates = _dedupe(dates)

    # ── Amounts ───────────────────────────────────────────────────────
    totals = [a for a in (_to_amount(m.group(1)) for m in _TOTAL_RE.finditer(text)) if a is not None]
    amounts = [a for a in (_to_amount(m.group(1)) for m in _AMOUNT_RE.finditer(text)) if a is not None]
    # "Total" label on one line, value on the next (table layout).
    for value in _values_for(fields.key_values, r"^(grand\s*)?(invoice\s*)?total"):
        amount = _to_amount(re.sub(r"^[^\d]+", "", value))
        if amount is not None:
            totals.append(amount)
    fields.amounts = _dedupe(amounts + totals)
    fields.total_amount = totals[-1] if totals else (max(amounts) if amounts else None)

    # ── HSN / GST rates ───────────────────────────────────────────────
    fields.hsn_codes = _dedupe(
        [m.group(1) for m in _HSN_INLINE_RE.finditer(text)] + _table_hsn_codes(lines)
    )
    fields.gst_rates = _dedupe(float(m.group(1)) for m in _PERCENT_RE.finditer(text))

    # ── Place of supply / state codes / flags ─────────────────────────
    pos_values = _values_for(fields.key_values, r"place\s*of\s*supply")
    if pos_values:
        fields.place_of_supply = pos_values[0]
        raw = pos_values[0].strip()
        if raw[:2].isdigit() and raw[:2] in gst.GST_STATE_CODES:
            fields.place_of_supply_code = raw[:2]
        else:
            fields.place_of_supply_code = _STATE_NAME_TO_CODE.get(raw.lower())

    for value in _values_for(fields.key_values, r"state\s*code"):
        code = value.strip()[:2]
        if code in gst.GST_STATE_CODES:
            fields.state_codes.append(code)
    fields.state_codes = _dedupe(fields.state_codes)

    for value in _values_for(fields.key_values, r"reverse\s*charge|payable\s*on\s*reverse"):
        lowered = value.strip().lower()
        if lowered.startswith(("y", "n")):
            fields.reverse_charge = lowered.startswith("y")
            break

    for value in _values_for(fields.key_values, r"currency"):
        code = value.strip().upper()[:3]
        if code.isalpha():
            fields.currency = code
            break

    return fields


def _dedupe(items: Any) -> list[Any]:
    seen: set[Any] = set()
    ordered: list[Any] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered
