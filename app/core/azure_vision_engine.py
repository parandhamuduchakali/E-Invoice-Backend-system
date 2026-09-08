"""Azure AI Vision's Read API as an OCR backend.

The second of the two extraction pipelines starts here: the document goes to
Azure as-is (PDF or image), Azure returns every text line with its bounding
box and per-word confidence, and from there the result looks exactly like a
PaddleOCR page — so the table reconstruction and the role-assigned extractor
work on it unchanged, and the LLM extractor gets clean, ordered text.

This is the Read 3.2 endpoint: asynchronous (submit, then poll), handles
multi-page PDFs natively, and returns geometry. Nothing is installed for it;
``httpx`` is already a dependency. Documents leave the server when this
backend is used — the status endpoint says so, and the UI repeats it.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from app.core.llamaparse_engine import ParsedPage
from app.core.ocr_engine import OcrLine
from app.exceptions import BadRequestError, ServiceUnavailableError

logger = logging.getLogger(__name__)

_READ_PATH = "/vision/v3.2/read/analyze"
_PDF_MAGIC = b"%PDF"


class AzureVisionEngine:
    """Whole-document OCR through Azure AI Vision Read.

    Implements the same ``parse_document`` contract as LlamaParse, but the pages
    it returns carry line geometry, so downstream code treats them like
    locally OCR'd images.

    Args:
        endpoint: The resource URL, e.g. ``https://<name>.cognitiveservices.azure.com/``.
        key: The subscription key.
        timeout_seconds: Upper bound on the whole submit-and-poll exchange.
        poll_interval: Seconds between status polls.
        dpi: Scale for PDF pages, whose coordinates Azure reports in inches.
            Images are reported in pixels and are not scaled.
        transport: Injected ``httpx`` transport, for tests.
    """

    name = "azure-vision"

    def __init__(
        self,
        endpoint: str,
        key: str,
        *,
        timeout_seconds: int = 240,
        poll_interval: float = 1.0,
        dpi: int = 200,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not endpoint or not key:
            raise ServiceUnavailableError("Azure Vision is not configured: set AZURE_VISION_ENDPOINT and AZURE_VISION_KEY.")
        self._endpoint = endpoint.rstrip("/")
        self._key = key
        self._timeout = timeout_seconds
        self._poll_interval = poll_interval
        self._dpi = dpi
        self._transport = transport

    def _client(self) -> httpx.Client:
        return httpx.Client(
            headers={"Ocp-Apim-Subscription-Key": self._key},
            timeout=httpx.Timeout(min(self._timeout, 30)),
            transport=self._transport,
        )

    # -- public -----------------------------------------------------------

    def parse_document(self, data: bytes, filename: str, max_pages: int = 0) -> list[ParsedPage]:
        """Submits the document and waits for the read result.

        Raises:
            BadRequestError: Azure could not read this file (unsupported, corrupt,
                too many pages for the tier).
            ServiceUnavailableError: Credentials refused, service down, or the
                job did not finish inside the timeout.
        """
        content_type = "application/pdf" if data[:4] == _PDF_MAGIC else "application/octet-stream"
        deadline = time.monotonic() + self._timeout
        logger.info("Azure Vision: submitting %s (%d bytes).", filename, len(data))

        with self._client() as client:
            operation = self._submit(client, data, content_type, filename, max_pages)
            result = self._poll(client, operation, deadline, filename)

        pages = [_page_from(read, self._dpi) for read in result.get("readResults") or []]
        if not pages:
            raise BadRequestError(f"Azure Vision returned no pages for '{filename}'.")
        logger.info("Azure Vision: %d page(s) read for %s.", len(pages), filename)
        return pages

    # -- protocol ----------------------------------------------------------

    def _submit(
        self, client: httpx.Client, data: bytes, content_type: str, filename: str, max_pages: int = 0
    ) -> str:
        params = {"readingOrder": "natural"}
        if max_pages > 0:
            # Pages past the limit are discarded locally anyway; asking for them
            # is time spent and money billed on output nobody reads.
            params["pages"] = f"1-{max_pages}"
        try:
            response = client.post(
                self._endpoint + _READ_PATH,
                content=data,
                headers={"Content-Type": content_type},
                params=params,
            )
        except httpx.HTTPError as exc:
            raise ServiceUnavailableError(f"Azure Vision could not be reached: {exc}") from exc
        if response.status_code == 202:
            location = response.headers.get("Operation-Location")
            if not location:
                raise ServiceUnavailableError("Azure Vision accepted the document but returned no Operation-Location.")
            return location
        raise _translate(response, filename)

    def _poll(self, client: httpx.Client, operation: str, deadline: float, filename: str) -> dict[str, Any]:
        while True:
            try:
                response = client.get(operation)
            except httpx.HTTPError as exc:
                raise ServiceUnavailableError(f"Azure Vision could not be reached: {exc}") from exc
            if response.status_code in (429, 500, 502, 503, 504):
                # The job is running; this is the *status* call being throttled
                # or briefly unavailable. Abandoning here would fail a document
                # Azure is in the middle of reading successfully.
                if time.monotonic() >= deadline:
                    raise _translate(response, filename)
                logger.warning("Azure Vision status returned %s; still polling.", response.status_code)
                time.sleep(max(self._poll_interval, 2.0))
                continue
            if response.status_code != 200:
                raise _translate(response, filename)
            body = response.json()
            status = str(body.get("status", "")).lower()
            if status == "succeeded":
                return body.get("analyzeResult") or {}
            if status == "failed":
                message = _error_message(body) or "the read operation failed"
                raise BadRequestError(f"Azure Vision could not read '{filename}': {message}.")
            if time.monotonic() >= deadline:
                raise ServiceUnavailableError(
                    f"Azure Vision did not finish reading '{filename}' within {self._timeout}s."
                )
            time.sleep(self._poll_interval)


def _translate(response: httpx.Response, filename: str) -> Exception:
    """Turns an Azure error response into the pipeline's own exception types."""
    try:
        message = _error_message(response.json())
    except ValueError:
        message = response.text[:200]
    status = response.status_code
    if status in (401, 403):
        return ServiceUnavailableError("Azure Vision rejected the credentials (check AZURE_VISION_KEY and the endpoint).")
    if status == 429:
        return ServiceUnavailableError("Azure Vision is rate limiting this resource; try again shortly.")
    if 400 <= status < 500:
        return BadRequestError(f"Azure Vision could not read '{filename}': {message or status}.")
    return ServiceUnavailableError(f"Azure Vision returned {status}: {message or 'no detail'}.")


def _error_message(body: Any) -> str:
    if not isinstance(body, dict):
        return ""
    error = body.get("error") or body.get("analyzeResult", {}).get("errors") or {}
    if isinstance(error, list):
        error = error[0] if error else {}
    if isinstance(error, dict):
        inner = error.get("innererror")
        if isinstance(inner, dict) and inner.get("message"):
            return str(inner["message"])
        return str(error.get("message") or error.get("code") or "")
    return str(error)


def _page_from(read: dict[str, Any], dpi: int) -> ParsedPage:
    """One Azure ``readResult`` → a page with positioned lines.

    Azure reports PDF geometry in inches and image geometry in pixels; both are
    brought to a pixel-like scale so the grid reconstruction's tolerances,
    tuned on rendered pages, keep their meaning.
    """
    scale = float(dpi) if str(read.get("unit", "")).lower() == "inch" else 1.0
    lines: list[OcrLine] = []
    for raw in read.get("lines") or []:
        text = str(raw.get("text") or "").strip()
        if not text:
            continue
        words = raw.get("words") or []
        confidences = [float(w["confidence"]) for w in words if isinstance(w, dict) and "confidence" in w]
        confidence = sum(confidences) / len(confidences) if confidences else 1.0
        lines.append(OcrLine(text=text, confidence=round(confidence, 4), box=_box(raw.get("boundingBox"), scale)))
    return ParsedPage(
        page_number=int(read.get("page") or 1),
        text="\n".join(line.text for line in lines),
        markdown=None,
        lines=lines,
        width=int(round(float(read.get("width") or 0) * scale)),
        height=int(round(float(read.get("height") or 0) * scale)),
    )


def _box(flat: Any, scale: float) -> list[list[float]]:
    """Azure's eight-number polygon → four ``[x, y]`` corners, scaled."""
    try:
        values = [float(v) * scale for v in flat]
    except (TypeError, ValueError):
        return []
    if len(values) != 8:
        return []
    return [[values[i], values[i + 1]] for i in range(0, 8, 2)]
