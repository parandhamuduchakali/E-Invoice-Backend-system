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
import math
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from inspect import signature
from io import BytesIO
from typing import TYPE_CHECKING, Any

from app.core import gst
from app.core.ocr_engine import OcrEngine, OcrLine
from app.exceptions import BadRequestError, PayloadTooLargeError, ServiceUnavailableError
from app.services.document_classifier import KIND_LABELS, Classification, classify
from app.services.invoice_fields import StructuredInvoice, extract_structured

__all__ = ["OcrEngine"]  # re-exported for type hints in callers

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF"

# Compressed upload size does not bound decoded image memory. Check geometry
# before allocating native OpenCV / MuPDF pixel buffers.
MAX_PAGE_PIXELS = 25_000_000
MAX_DOCUMENT_PIXELS = 100_000_000
MAX_OCR_PAGE_LINES = 4000
MAX_OCR_TEXT_CHARS = 2_000_000
MAX_TABLE_COMPARISONS = 5_000_000


def check_image_dimensions(width: int, height: int) -> int:
    if width < 1 or height < 1:
        raise BadRequestError("The document has invalid page dimensions.")
    pixels = width * height
    if pixels > MAX_PAGE_PIXELS:
        raise PayloadTooLargeError(
            f"A rendered page exceeds the {MAX_PAGE_PIXELS:,} pixel limit. Reduce image size or PDF DPI."
        )
    return pixels

# Formats the pipeline can actually read, keyed by the leading bytes that
# identify them.  Uploads are matched against this rather than against the
# browser-supplied Content-Type, which the client controls.
_MAGIC_CONTENT_TYPES: tuple[tuple[bytes, str], ...] = (
    (PDF_MAGIC, "application/pdf"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"BM", "image/bmp"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
)

SUPPORTED_CONTENT_TYPES = frozenset({t for _, t in _MAGIC_CONTENT_TYPES} | {"image/webp"})
"""Content types :func:`sniff_content_type` may return."""


def sniff_content_type(data: bytes) -> str | None:
    """Identifies an upload from its leading bytes.

    Returns:
        The canonical content type, or None when the bytes are not a format
        this pipeline supports.
    """
    for magic, content_type in _MAGIC_CONTENT_TYPES:
        if data.startswith(magic):
            return content_type
    # WebP is a RIFF container: "RIFF" + 4 size bytes + "WEBP".
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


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


def _check_page_count(page_count: int, max_pages: int) -> None:
    if max_pages < 1:
        raise BadRequestError("The page limit must be positive.")
    if page_count > max_pages:
        raise PayloadTooLargeError(
            f"The PDF contains {page_count} pages and exceeds the {max_pages} page limit. Split the document before uploading."
        )


def check_pdf_page_count(pdf_bytes: bytes, max_pages: int) -> None:
    """Reject oversized PDFs before raster allocation or a whole-document upload."""
    import pymupdf

    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise BadRequestError("The uploaded file is not a readable PDF.") from exc
    with document:
        if document.is_encrypted and not document.authenticate(""):
            raise BadRequestError("The PDF is password protected.")
        _check_page_count(len(document), max_pages)


def pdf_to_images(pdf_bytes: bytes, dpi: int = 200, max_pages: int = 20) -> list[np.ndarray]:
    """Rasterises each page of a PDF into a BGR ``uint8`` array.

    Args:
        pdf_bytes: Raw PDF content.
        dpi: Render resolution. 200 is a good OCR trade-off; 300 for small print.
        max_pages: Reject PDFs containing more than this many pages.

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
        _check_page_count(len(document), max_pages)
        total_pixels = 0
        for index in range(len(document)):
            rect = document[index].rect
            if not all(math.isfinite(v) for v in (rect.width, rect.height)):
                raise BadRequestError("The PDF has invalid page dimensions.")
            total_pixels += check_image_dimensions(
                math.ceil(rect.width * zoom), math.ceil(rect.height * zoom)
            )
            if total_pixels > MAX_DOCUMENT_PIXELS:
                raise PayloadTooLargeError(
                    f"The rendered document exceeds the {MAX_DOCUMENT_PIXELS:,} pixel limit. Reduce PDF DPI or page count."
                )
        for page in document:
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
        _check_page_count(len(document), max_pages)
        for page in document:
            texts.append(page.get_text("text").strip())
    return texts


def decode_image(data: bytes) -> np.ndarray:
    """Decodes PNG / JPEG / BMP / TIFF / WebP bytes into a BGR array.

    Raises:
        BadRequestError: When OpenCV cannot decode the bytes.
    """
    import cv2
    import numpy as np
    from PIL import Image, UnidentifiedImageError

    # Image.open reads the header lazily. Do this before imdecode, which would
    # otherwise allocate a potentially enormous image from a tiny upload.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as header:
                check_image_dimensions(*header.size)
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise PayloadTooLargeError("The image exceeds the decoded pixel limit.") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise BadRequestError("The uploaded file is not a supported image (PNG, JPEG, TIFF, BMP, WebP).") from exc

    array = np.frombuffer(data, dtype=np.uint8)
    try:
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise BadRequestError("The uploaded file is not a readable image.") from exc
    if image is None:
        raise BadRequestError("The uploaded file is not a supported image (PNG, JPEG, TIFF, BMP, WebP).")
    check_image_dimensions(image.shape[1], image.shape[0])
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
    locally — and each returned page becomes an :class:`OcrPage`. A parser that
    returns geometry (Azure Vision) yields positioned lines, so the item table
    can be rebuilt; one that returns only text (LlamaParse) yields lines with
    confidence 1.0 and no boxes.
    """
    if is_pdf(data):
        check_pdf_page_count(data, max_pages)
    # Tell providers the limit as well, but never turn excess output into a
    # successful partial document by slicing off pages.
    try:
        signature(parser.parse_document).bind(data, filename, max_pages)
    except TypeError:
        parsed_pages = parser.parse_document(data, filename)
    else:
        # Do not catch a TypeError raised *inside* a provider call and send the
        # entire document a second time as if it were an argument mismatch.
        parsed_pages = parser.parse_document(data, filename, max_pages)
    _check_page_count(len(parsed_pages), max_pages)
    pages: list[OcrPage] = []
    for parsed in parsed_pages:
        if getattr(parsed, "lines", None):
            lines = list(parsed.lines)
        else:
            lines = [OcrLine(text=t, confidence=1.0) for t in parsed.text.splitlines() if t.strip()]
        width, height = getattr(parsed, "width", 0), getattr(parsed, "height", 0)
        pages.append(OcrPage(parsed.page_number, width, height, 0.0, lines))
        logger.info("%s page %d: %d lines.", parser.name, parsed.page_number, len(lines))
    return validate_ocr_result(OcrDocument(
        filename=filename,
        source_type="pdf" if is_pdf(data) else "image",
        engine=parser.name,
        pages=pages,
    ))


def validate_ocr_result(document: OcrDocument) -> OcrDocument:
    """Bound downstream parsing/index work before constructing text or SQL JSON."""
    text_chars = 0
    for expected, page in enumerate(document.pages, 1):
        if page.page_number != expected:
            raise ServiceUnavailableError("OCR returned invalid source page numbers.")
        if len(page.lines) > MAX_OCR_PAGE_LINES:
            raise PayloadTooLargeError("A page contains too many OCR lines. Split the document.")
        for line in page.lines:
            text_chars += len(line.text)
            if text_chars > MAX_OCR_TEXT_CHARS:
                raise PayloadTooLargeError("The extracted document text exceeds the processing limit.")
    return document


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
        max_pages: Maximum accepted PDF page count; longer PDFs are rejected.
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
    if sniff_content_type(data) is None:
        raise BadRequestError("The uploaded file is not a PDF or a supported image.")
    if not 72 <= dpi <= 600 or max_pages < 1 or max_mb < 1:
        raise BadRequestError("Invalid OCR resource limits.")
    opts = options or PreprocessOptions()
    if is_pdf(data):
        check_pdf_page_count(data, max_pages)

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
        return validate_ocr_result(OcrDocument(filename=filename, source_type="pdf", engine=engine.name, pages=pages))

    image = decode_image(data)
    pages = ocr_images([image], engine, opts)
    return validate_ocr_result(OcrDocument(filename=filename, source_type="image", engine=engine.name, pages=pages))


def _renumber(pages: list[OcrPage], start: int) -> list[OcrPage]:
    for offset, page in enumerate(pages):
        page.page_number = start + offset
    return pages


# ── Stage 3b: table reconstruction ─────────────────────────────────────────
#
# OCR returns one box per table cell with no idea which row or column it sits
# in.  The grid is recovered by projecting every box twice — once to a
# full-width horizontal strip, once to a full-height vertical strip — and
# collapsing each set of overlapping strips down to one representative with
# non-maximum suppression.  What survives is the list of distinct rows and
# distinct columns; a cell is where a row strip and a column strip cross, and
# its text is whichever recognised box overlaps that rectangle most.
#
# The suppression is a plain greedy loop rather than a tensor op: a page holds
# a few hundred boxes, so the cost is irrelevant and it keeps the dependency
# footprint (and the import time) where it is.

Box = tuple[float, float, float, float]
"""An axis-aligned rectangle as ``(x0, y0, x1, y1)``."""

# Overlap above which two projected strips are treated as the same row/column.
_GRID_IOU = 0.1
# A grid needs at least this many cells before it is worth reading as a table.
_MIN_TABLE_LINES = 4


def _bounds(box: list[list[float]]) -> Box | None:
    """Converts a 4-point polygon into its bounding rectangle."""
    if not box:
        return None
    xs = [float(point[0]) for point in box]
    ys = [float(point[1]) for point in box]
    return min(xs), min(ys), max(xs), max(ys)


def _iou(a: Box, b: Box) -> float:
    """Intersection over union of two rectangles; 0.0 when they do not overlap."""
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    intersection = (x1 - x0) * (y1 - y0)
    area_a = abs((a[2] - a[0]) * (a[3] - a[1]))
    area_b = abs((b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def suppress_overlapping(
    boxes: list[Box],
    scores: list[float],
    threshold: float,
    order: Sequence[int] | None = None,
) -> list[int]:
    """Greedy non-maximum suppression.

    Args:
        boxes: Candidate rectangles.
        scores: Confidence per box; used only when ``order`` is not given, in
            which case the highest-scoring box in a cluster wins.
        threshold: Overlap above which a box is considered a duplicate.
        order: Indices in the order they should be considered, overriding the
            confidence ranking. Row and column strips are swept by position
            instead — see :func:`reconstruct_cells`.

    Returns:
        Indices of the boxes that survive, in the order they were considered.
    """
    sequence = order if order is not None else sorted(
        range(len(boxes)), key=lambda i: scores[i], reverse=True
    )
    kept: list[int] = []
    for index in sequence:
        if all(_iou(boxes[index], boxes[k]) <= threshold for k in kept):
            kept.append(index)
    return kept


@dataclass(frozen=True)
class Cell:
    """One reconstructed table cell and the OCR confidence behind it.

    Attributes:
        text: Recognised text, stripped. Empty when no box covered the cell.
        confidence: Confidence of the box that filled it; 1.0 for an empty cell
            so blanks never drag a row's score down.
    """

    text: str = ""
    confidence: float = 1.0


def reconstruct_cells(page: OcrPage, iou_threshold: float = _GRID_IOU) -> list[list[Cell]]:
    """Rebuilds the page's cell grid, keeping each cell's OCR confidence.

    Args:
        page: A recognised page. Pages whose lines carry no boxes (the PDF
            text layer, or a whole-document parser such as LlamaParse) cannot
            be gridded and yield an empty result.
        iou_threshold: Overlap at which two strips count as the same row/column.

    Returns:
        Rows of cells in reading order — top to bottom, left to right. Empty
        when the page has too little positioned text to form a table.
    """
    entries = [(line, _bounds(line.box)) for line in page.lines]
    positioned = [(line, box) for line, box in entries if box is not None]
    if len(positioned) < _MIN_TABLE_LINES:
        return []
    if len(positioned) > 1000:
        raise PayloadTooLargeError("The OCR page has too many positioned lines for table reconstruction.")

    width = float(page.width) or max(box[2] for _, box in positioned)
    height = float(page.height) or max(box[3] for _, box in positioned)

    horizontal = [(0.0, box[1], width, box[3]) for _, box in positioned]
    vertical = [(box[0], 0.0, box[2], height) for _, box in positioned]
    scores = [line.confidence for line, _ in positioned]

    # Order by geometry, not by confidence. Which of two boxes on a line the
    # engine happened to be surer about says nothing about where the row sits,
    # and ranking by it made the grid hostage to tie-breaking — rounding a
    # confidence in the fourth decimal was enough to move columns.
    #
    # Narrowest (and shortest) first, because a tight box marks one column; a
    # wide one — a spanning header, a long description — straddles several and
    # would swallow them all if it were considered first. Position breaks ties,
    # so the result is reproducible across engine versions.
    thinnest_first = sorted(
        range(len(vertical)), key=lambda i: (vertical[i][2] - vertical[i][0], vertical[i][0], i)
    )
    shortest_first = sorted(
        range(len(horizontal)), key=lambda i: (horizontal[i][3] - horizontal[i][1], horizontal[i][1], i)
    )
    rows = sorted(
        suppress_overlapping(horizontal, scores, iou_threshold, order=shortest_first),
        key=lambda i: horizontal[i][1],
    )
    columns = sorted(
        suppress_overlapping(vertical, scores, iou_threshold, order=thinnest_first),
        key=lambda i: vertical[i][0],
    )
    if not rows or not columns:
        return []
    if len(rows) * len(columns) * len(positioned) > MAX_TABLE_COMPARISONS:
        raise PayloadTooLargeError("The OCR page is too complex for safe table reconstruction.")

    grid: list[list[Cell]] = []
    for row in rows:
        cells: list[Cell] = []
        for column in columns:
            area = (vertical[column][0], horizontal[row][1], vertical[column][2], horizontal[row][3])
            # The best overlap wins, so a wide cell spanning two columns lands
            # in the one it covers most rather than the last one tested.
            best, best_overlap = None, iou_threshold
            for line, box in positioned:
                overlap = _iou(area, box)
                if overlap > best_overlap:
                    best, best_overlap = line, overlap
            cells.append(Cell(best.text.strip(), best.confidence) if best else Cell())
        grid.append(cells)
    return grid


def reconstruct_grid(page: OcrPage, iou_threshold: float = _GRID_IOU) -> list[list[str]]:
    """Text-only view of :func:`reconstruct_cells`, for callers that ignore confidence."""
    return [[cell.text for cell in row] for row in reconstruct_cells(page, iou_threshold)]


# ── Stage 3c: item table → line items ──────────────────────────────────────

# Column header synonyms, most specific first: "gst rate" has to be tested
# before "rate", or a tax-percentage column would be read as a unit price.
# Column kinds that are recognised but not stored on the line item. They exist
# so that a column which is *not* the taxable value cannot be mistaken for one:
# without them "Total Inc GST" matches the generic amount pattern and a
# tax-inclusive figure is silently filed as ``AssAmt``. Two of them earn their
# keep beyond that — see :func:`extract_line_items`, which derives the GST rate
# from the tax column and falls back to the inclusive total when a table prints
# no ex-tax amount at all.
NON_ITEM_COLUMNS = frozenset({"tax_amount", "inclusive_total", "product_code"})

# Header vocabulary. Ordered most specific first: each field claims one column
# (its leftmost match), so a pattern that could match two columns must come
# after the pattern that names the more specific one.
#
# The synonym lists are wider than any one invoice needs on purpose — supplier
# templates label the same column a dozen ways ("Qty Supp", "Inv Qty", "Total
# Qty"), and every unmatched header is a column of real data thrown away.
_COLUMN_PATTERNS: tuple[tuple[str, str], ...] = (
    ("hsn_code", r"hsn|sac"),
    ("gst_rate", r"gst\s*(?:rate|%|percent)|tax\s*(?:rate|%)|igst\s*%|cgst\s*%|rate\s*%|%\s*of\s*tax"),
    ("quantity", r"^qty\b|quantity|quantities|no\.?\s*of\s*(?:units|items)|qty\s*(?:ord|delivered|supp)"
                 r"|supply\s*qty|total\s*qty|inv\s*qty|^supplied$|^ord$"),
    ("unit", r"^u[oq][mc]$|^unit$|^units$|^u\s*/\s*m$|unit\s*of\s*measure"),
    ("discount", r"discount|^disc"),
    # The tax column, claimed before any amount pattern can take it.
    ("tax_amount", r"(?:gst|vat|tax)\s*(?:amount|amt|payable|paid|charged)|^(?:gst|vat|tax)$"
                   r"|total\s+(?:gst|vat|tax)\b|tax\s*type"),
    # The tax-*inclusive* line total. Not the assessable amount, and the whole
    # reason this kind exists.
    ("inclusive_total", r"inc(?:l|luding)?\.?\s*(?:gst|vat|tax)|\(\s*inc|incl\.|total\s*\(?\s*incl"
                        r"|gross\s*(?:amount|total|value)"),
    # A stock/product code column, claimed so it cannot be read as the
    # description of what was sold.
    ("product_code", r"(?:product|item|stock|part)\s*(?:code|no\.?|number|#)|^code$|^ref(?:/inv)?$"
                     r"|isbn|^nat\s*no$|^sku$"),
    ("unit_price", r"unit\s*(?:price|rate|cost)|price\s*\(?\s*ex|rate|price|mrp|volume\s*of\s*unit"),
    # "Taxable Value" is the assessable amount (AssAmt) the e-invoice needs, so
    # it wins over a plain "Total" column when an invoice prints both. The
    # ex-tax synonyms sit here for the same reason.
    ("amount", r"taxable\s*(?:value|amount)?|ex(?:cl?)?\.?\s*(?:gst|vat|tax)|ex\s*-?\s*gst"
               r"|net\s*(?:total|amount|value)"),
    ("amount", r"amount|value|total|extend"),
    ("description", r"description|particular|item|product|goods|service|nature\s*of|activity"
                    r"|(?:item|goods|supply)\s*details|details\s*of\s*(?:goods|supply|item|service)"
                    r"|job\s*description|cost\s*centre|^name$"),
)

# Header words that label the row itself rather than a value — a description
# that drifts into one of these columns is still a description.
_ROW_LABEL_RE = re.compile(r"^s\.?\s*(?:no|n0)?\.?$|^sr\.?$|^#$|^no\.?$", re.IGNORECASE)

# A row starting with one of these closes the item table.
_TABLE_END_RE = re.compile(
    r"^(?:grand\s*total|sub\s*-?\s*total|invoice\s*total|line\s*total|net\s*total"
    r"|total\s*(?:invoice)?\s*value|total\s*[:\s]|amount\s*(?:in\s*words|chargeable)"
    r"|rupees|terms|declaration|bank\s*detail|for\s+[A-Z]|e\.?\s*&\s*o\.?e)",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"-?[\d,]*\d(?:\.\d+)?")


@dataclass
class ExtractedLineItem:
    """One row of the invoice's item table, as read off the page.

    Every field is a best-effort hint for the invoice form — the user reviews
    and corrects before saving.

    Attributes:
        description: Item description (``PrdDesc``).
        hsn_code: HSN / SAC code when the table has that column.
        quantity: Units billed.
        unit: Unit quantity code (``NOS``, ``KGS`` …) when present.
        unit_price: Price per unit.
        discount: Row-level discount.
        gst_rate: GST percentage for the row.
        amount: Row amount as printed, used to sanity-check the other numbers.
        confidence: Mean OCR confidence of the cells this row was built from.
        warnings: Why the row should not be trusted as-is (arithmetic that does
            not reconcile, an implausible GST rate …). A row with warnings is
            still returned — the user decides — but the UI flags it.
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
    warnings: list[str] = field(default_factory=list)


# GST slabs actually leviable in India; anything else in a rate column is a
# misread (a quantity or an amount that landed in the wrong column).
_GST_SLABS = frozenset({0.0, 0.1, 0.25, 1.0, 1.5, 3.0, 5.0, 6.0, 7.5, 9.0, 12.0, 14.0, 18.0, 28.0})
# Unit quantity codes are short alphabetic tokens (NOS, KGS, PCS…). "0.00" is not one.
_UNIT_RE = re.compile(r"^[A-Za-z]{2,8}$")
# Row arithmetic is allowed to drift by this much before it counts as broken —
# a rupee absorbs per-line rounding, 1% absorbs an unread discount column.
_ROW_TOLERANCE_ABS = 1.0
_ROW_TOLERANCE_REL = 0.01

# How far a rate derived from a tax column may sit from a real slab before it
# is discarded. OCR misreads a digit often enough that 17.6% must not become
# 18%; but 17.98% from rounded rupee figures should.
_SLAB_TOLERANCE = 0.4


def snap_to_gst_slab(percent: float) -> float | None:
    """The GST slab a computed percentage is standing in for, if any.

    A tax column plus a taxable-value column implies the rate, but only to the
    precision the printed rupees allow. Returns None when the figure is not
    close enough to a real slab to be worth asserting.
    """
    nearest = min(_GST_SLABS, key=lambda slab: abs(slab - percent))
    return nearest if abs(nearest - percent) <= _SLAB_TOLERANCE else None


def validate_line_item(item: ExtractedLineItem) -> list[str]:
    """Checks a row against the arithmetic an invoice line has to satisfy.

    Model output goes straight into a financial document, so a row that cannot
    be true is worth more as a flagged row than as a silent pre-fill.

    Returns:
        Human-readable reasons the row looks wrong; empty when it is coherent.
    """
    warnings: list[str] = []

    if item.gst_rate is not None and item.gst_rate not in _GST_SLABS:
        warnings.append(f"GST rate {item.gst_rate}% is not a GST slab.")
    if item.unit is not None and not _UNIT_RE.match(item.unit):
        warnings.append(f"Unit '{item.unit}' is not a unit code.")
    for name, value in (("quantity", item.quantity), ("unit_price", item.unit_price), ("amount", item.amount)):
        if value is not None and value < 0:
            warnings.append(f"Negative {name}.")

    # quantity x rate - discount should reach the printed amount.
    if item.quantity is not None and item.unit_price is not None and item.amount is not None:
        expected = item.quantity * item.unit_price - (item.discount or 0.0)
        tolerance = max(_ROW_TOLERANCE_ABS, abs(item.amount) * _ROW_TOLERANCE_REL)
        if abs(expected - item.amount) > tolerance:
            warnings.append(
                f"{item.quantity} x {item.unit_price} = {round(expected, 2)}, "
                f"but the row reads {item.amount}."
            )
    return warnings


def _to_number(cell: str) -> float | None:
    """Reads the first number out of a cell, ignoring currency and units."""
    match = _NUMBER_RE.search(cell.replace(" ", ""))
    if match is None:
        return None
    try:
        return float(match.group(0).replace(",", ""))
    except ValueError:
        return None


def map_header_columns(row: list[str]) -> dict[int, str]:
    """Maps column indices to line-item field names using a header row.

    Returns:
        ``{column index: field name}``; empty when the row is not a header.
        Each field is claimed at most once, by its leftmost match.
    """
    texts = [" ".join(cell.split()).lower().strip(".:") for cell in row]
    mapping: dict[int, str] = {}
    claimed: set[str] = set()

    def span_of(index: int) -> list[int]:
        """Every column a wide header label covers.

        A header box wider than one column strip is reported once per strip it
        overlaps, so "HSN Code" comes back at columns 3, 5 and 6 while the 9401
        below it sits under column 5 alone. Claiming only the leftmost would
        lose the value, so the whole run — including empty strips *between*
        repeats — belongs to the field.
        """
        anchor = texts[index]
        covered = [index]
        for step in (-1, 1):
            position, gap = index + step, []
            while 0 <= position < len(texts):
                if texts[position] == anchor:
                    covered.extend(gap)
                    covered.append(position)
                    gap = []
                elif not texts[position]:
                    gap.append(position)  # only kept if a repeat follows
                else:
                    break
                position += step
        return sorted(covered)

    # Patterns outer, cells inner, so the most specific pattern claims its
    # column first. Scanning cells outer instead would let a "Total" column
    # take `amount` before the "Taxable Value" column further right was ever
    # considered — and taxable value is the one the e-invoice needs.
    for field_name, pattern in _COLUMN_PATTERNS:
        if field_name in claimed:
            continue
        matcher = re.compile(pattern, re.IGNORECASE)
        for index, text in enumerate(texts):
            if not text or index in mapping:
                continue
            if matcher.search(text):
                for column in span_of(index):
                    mapping.setdefault(column, field_name)
                claimed.add(field_name)
                break
    # A header has to name what the row *is*, not just some numbers beside it.
    # A stock code counts: plenty of trade invoices identify a line by part
    # number and nothing else.
    if not claimed & {"description", "hsn_code", "product_code"}:
        return {}
    if len(claimed) < 2:
        return {}
    return mapping


def _describe_row(row: list[Cell], columns: dict[int, str], mapped: str) -> str:
    """Recovers a description that drifted out of its column.

    A narrow left-aligned cell ("item15") often overlaps the serial-number
    strip more than the description strip, so the mapped cell comes back empty
    while the text sits one column to the left.  Falls back to the leftmost
    unmapped, non-numeric cell — but only over columns that label the row
    (S.No and friends), never over a value column.
    """
    if mapped:
        return mapped
    for index, cell in enumerate(row):
        text = cell.text.strip()
        # Unmapped columns carry no field meaning, so text sitting in one is
        # unclaimed; a bare number there is a serial number, not a description.
        if text and index not in columns and not _NUMBER_RE.fullmatch(text.replace(" ", "")):
            return text
    return ""


def _as_cells(row: Sequence[Cell | str]) -> list[Cell]:
    """Lifts a plain string row into cells so both shapes can be read."""
    return [c if isinstance(c, Cell) else Cell(c) for c in row]


def extract_line_items(grid: Sequence[Sequence[Cell | str]]) -> list[ExtractedLineItem]:
    """Reads the item table out of a reconstructed grid.

    Finds the header row, then treats every following row as an item until a
    totals or footer row closes the table.  Each row is checked against
    :func:`validate_line_item`; if most rows fail that check the grid was not
    really an item table (a stray header match on an address block, columns
    that drifted) and nothing is returned, because a wrong pre-filled invoice
    is worse than an empty one.

    Args:
        grid: Rows from :func:`reconstruct_cells`, or plain strings.

    Returns:
        One :class:`ExtractedLineItem` per item row, in order.
    """
    header_index, columns = -1, {}
    for index, row in enumerate(grid):
        mapping = map_header_columns([cell.text for cell in _as_cells(row)])
        if mapping:
            header_index, columns = index, mapping
            break
    if header_index < 0:
        return []

    items: list[ExtractedLineItem] = []
    for raw_row in grid[header_index + 1:]:
        row = _as_cells(raw_row)
        joined = " ".join(cell.text for cell in row if cell.text).strip()
        if not joined:
            continue
        if _TABLE_END_RE.match(joined):
            break

        # A field can own several columns (a wide header label), so take the
        # first cell in its span that actually carries a value.
        spans: dict[str, list[int]] = {}
        for index, field_name in sorted(columns.items()):
            spans.setdefault(field_name, []).append(index)

        values: dict[str, Any] = {}
        used: list[float] = []
        for field_name, indices in spans.items():
            cell = next(
                (row[i] for i in indices if i < len(row) and row[i].text.strip()), Cell()
            )
            text = cell.text.strip()
            if not text:
                continue
            used.append(cell.confidence)
            if field_name == "description":
                values["description"] = text
            elif field_name == "hsn_code":
                digits = "".join(ch for ch in text if ch.isdigit())
                values["hsn_code"] = digits if 4 <= len(digits) <= 8 else None
            elif field_name == "unit":
                # Only keep a real unit code; a number here means the column
                # drifted, and validation reports it rather than inventing one.
                values["unit"] = text.upper()[:8]
            elif field_name == "product_code":
                values["product_code"] = text  # recognised so it is not read as a description
            else:
                values[field_name] = _to_number(text)

        extra_warnings: list[str] = []

        # A table that prints tax but no rate still tells us the rate.
        if values.get("gst_rate") is None and values.get("tax_amount") and values.get("amount"):
            implied = values["tax_amount"] / values["amount"] * 100
            values["gst_rate"] = snap_to_gst_slab(implied)

        # Some templates print only a tax-inclusive line total. That figure is
        # not the assessable amount, so it is used only when nothing better is
        # on the row, and the row says so rather than quietly overstating the
        # taxable value by the tax.
        if values.get("amount") is None and values.get("inclusive_total") is not None:
            inclusive = values["inclusive_total"]
            rate = values.get("gst_rate")
            if rate:
                values["amount"] = round(inclusive / (1 + rate / 100), 2)
                extra_warnings.append(
                    f"The table prints only a tax-inclusive total ({inclusive}); "
                    f"{values['amount']} is it less {rate}% GST. Check it."
                )
            else:
                values["amount"] = inclusive
                extra_warnings.append(
                    f"Amount {inclusive} is the tax-inclusive total — the table prints no "
                    "ex-GST column and no rate, so tax could not be backed out."
                )

        description = _describe_row(row, columns, str(values.get("description") or "").strip())
        numbers = [k for k in ("quantity", "unit_price", "amount") if values.get(k) is not None]
        # A row is an item only if it says what was sold and carries a figure;
        # this drops stray sub-headers and the blank spacer rows OCR invents.
        if not (description or values.get("hsn_code") or values.get("product_code")) or not numbers:
            continue

        item = ExtractedLineItem(
            description=description or str(values.get("product_code") or "") or f"HSN {values.get('hsn_code')}",
            hsn_code=values.get("hsn_code"),
            quantity=values.get("quantity"),
            unit=values.get("unit"),
            unit_price=values.get("unit_price"),
            discount=values.get("discount"),
            gst_rate=values.get("gst_rate"),
            amount=values.get("amount"),
            confidence=round(sum(used) / len(used), 4) if used else 1.0,
        )
        item.warnings = extra_warnings + validate_line_item(item)
        items.append(item)

    if items:
        unsound = sum(1 for item in items if item.warnings)
        if unsound:
            logger.info(
                "%d of %d reconstructed row(s) do not reconcile; returning them flagged.",
                unsound, len(items),
            )
    return items


def line_items_from_pages(pages: list[OcrPage]) -> list[ExtractedLineItem]:
    """Reads the item table from the first page that yields one."""
    for page in pages:
        try:
            items = extract_line_items(reconstruct_cells(page))
        except Exception:  # a malformed grid must never fail the whole upload
            logger.exception("Table reconstruction failed on page %d.", page.page_number)
            continue
        if items:
            logger.info("Recovered %d line item(s) from page %d.", len(items), page.page_number)
            return items
    return []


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
        line_items: Rows of the item table, recovered from the OCR box layout.
            Empty when the engine returned no positions (PDF text layer,
            LlamaParse) or no item table was recognised.
        key_values: Every ``Label: value`` pair found, keyed by lower-cased label.
            Values are lists because labels repeat (bill-to vs ship-to).
        structured: The same document with every value attributed to its role —
            supplier vs recipient vs consignee — plus per-field evidence and
            cross-field warnings. See :mod:`app.services.invoice_fields`. The
            flat lists above stay as they are: they answer "what is on the
            page", which is still the right question for a reviewer scanning
            for anything the role assignment missed.
        classification: What kind of document this is (tax invoice, credit
            note, purchase order, ...) with the cues that decided it. Read it
            before trusting anything else here: a purchase order yields a
            perfectly plausible-looking set of invoice fields.
        extraction_method: ``rules`` (label vocabularies, layout, table grid)
            or ``ai`` (Azure OpenAI, grounded against the OCR text).
        extraction_notes: What the pipeline wants the reviewer to know: a
            value the model proposed that was not on the page, a fallback
            from AI to rules, a printed charge the form has no field for.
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
    line_items: list[ExtractedLineItem] = field(default_factory=list)
    key_values: dict[str, list[str]] = field(default_factory=dict)
    structured: StructuredInvoice = field(default_factory=StructuredInvoice)
    classification: Classification = field(default_factory=lambda: classify(""))
    extraction_method: str = "rules"
    extraction_notes: list[str] = field(default_factory=list)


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


def extract_invoice_fields(
    text: str, pages: list[OcrPage] | None = None
) -> ExtractedInvoiceFields:
    """Finds GST-relevant values in OCR text.

    GSTIN candidates are verified with the mod-36 check digit so OCR
    misreads are reported separately in ``invalid_gstins``.

    Args:
        text: Full recognised text of the document, one OCR line per line.
        pages: Recognised pages *with* box positions. When given, the item
            table is reconstructed from the layout and returned as
            ``line_items``; without them only the text-level hints are found.

    Returns:
        :class:`ExtractedInvoiceFields` with de-duplicated values in order of
        appearance.
    """
    fields = ExtractedInvoiceFields()
    lines = text.splitlines()
    upper = text.upper()

    # Role assignment: which of these values is the *supplier's*. Needs the box
    # positions, because a GST invoice prints bill-to and ship-to side by side.
    fields.structured = extract_structured(text, pages)

    # ── Label / value pairs ───────────────────────────────────────────
    fields.key_values = extract_key_values(lines)

    # ── Item table (needs box positions) ──────────────────────────────
    if pages:
        fields.line_items = line_items_from_pages(pages)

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
    # Codes read off the reconstructed table come first: they are tied to a
    # row, where the line-scanning fallback can only guess from a digit run.
    fields.hsn_codes = _dedupe(
        [item.hsn_code for item in fields.line_items if item.hsn_code]
        + [m.group(1) for m in _HSN_INLINE_RE.finditer(text)]
        + _table_hsn_codes(lines)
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

    # -- What kind of document is this? Decided last, because it weighs the
    # words on the page together with the tax structure the passes above
    # found. The UI reads this first.
    totals = fields.structured.totals
    fields.classification = classify(
        text,
        gstins=len(fields.gstins),
        hsn_codes=len(fields.hsn_codes),
        has_tax_totals=any(
            value is not None
            for value in (totals.assessable_value, totals.igst_value, totals.cgst_value, totals.sgst_value)
        ),
    )
    document = fields.structured.document
    if document.document_type is None and fields.classification.document_type:
        # The title pass looks at the top forty fragments for an exact title;
        # the classifier also weighs body cues, so it can name the type when
        # the title pass could not. Same answer when both found one.
        document.document_type = fields.classification.document_type
        # Only a decisive title is the document's own wording. The weak cues
        # match words like the "Bill" of "Bill To:", which is not a title and
        # must not be shown to the reviewer as one.
        document.document_type_label = (
            fields.classification.title_text or KIND_LABELS[fields.classification.kind]
        )

    return fields


def _dedupe(items: Any) -> list[Any]:
    seen: set[Any] = set()
    ordered: list[Any] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered
