"""LlamaParse (LlamaIndex Cloud) document parser — an alternative OCR backend.

Unlike :class:`~app.core.ocr_engine.PaddleOcrEngine`, which recognises text
from page *images* on the local CPU, LlamaParse is a hosted service: the whole
PDF or image is uploaded to LlamaIndex Cloud, parsed there (layout-aware, good
at tables), and text / markdown come back per page.  Nothing runs locally, so
it needs no GPU and no model downloads — but it does need an API key, network
access, credits, and the document leaves your machine.

Select it with ``OCR_BACKEND=llamaparse`` and ``LLAMA_CLOUD_API_KEY=…``.
The ``llama-cloud`` SDK (in ``requirements.txt``) is imported lazily so the
rest of the API starts even if it is missing.
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass
from typing import Any, Protocol

from app.exceptions import BadRequestError, ServiceUnavailableError

logger = logging.getLogger(__name__)

TIERS = ("fast", "cost_effective", "agentic", "agentic_plus")


@dataclass
class ParsedPage:
    """One page as returned by a document parser.

    Attributes:
        page_number: 1-based page index.
        text: Plain text of the page (line-oriented, used for field extraction).
        markdown: Markdown rendering with tables, when the backend provides it.
        lines: Positioned text lines (:class:`~app.core.ocr_engine.OcrLine`)
            when the backend returns geometry (Azure Vision does; LlamaParse
            does not). With them the item table can be reconstructed.
        width / height: Page size in the same units as the line boxes.
    """

    page_number: int
    text: str
    markdown: str | None = None
    lines: list[Any] | None = None
    width: int = 0
    height: int = 0


class DocumentParser(Protocol):
    """A backend that parses a whole document (PDF or image) remotely."""

    name: str

    def parse_document(self, data: bytes, filename: str) -> list[ParsedPage]:  # pragma: no cover
        """Parses the document and returns one entry per page."""
        ...


def llamaparse_dependencies_available() -> bool:
    """True when the ``llama-cloud`` SDK is installed."""
    return importlib.util.find_spec("llama_cloud") is not None


class LlamaParseEngine:
    """Adapter over the ``llama-cloud`` SDK's parsing API.

    Args:
        api_key: LlamaIndex Cloud API key.
        tier: Parsing tier — ``fast`` (cheapest, text-only), ``cost_effective``
            (default; layout + tables), ``agentic`` / ``agentic_plus`` (LLM-assisted,
            slowest, most expensive).
        timeout_seconds: How long to wait for the remote job.
    """

    name = "llamaparse"

    def __init__(self, api_key: str, tier: str = "cost_effective", timeout_seconds: int = 180) -> None:
        if not api_key:
            raise ServiceUnavailableError(
                "LlamaParse backend selected but LLAMA_CLOUD_API_KEY is not set."
            )
        if not llamaparse_dependencies_available():
            raise ServiceUnavailableError(
                "LlamaParse backend selected but the 'llama-cloud' SDK is not installed: "
                "pip install -r requirements.txt"
            )
        self._api_key = api_key
        self._tier = tier if tier in TIERS else "cost_effective"
        self._timeout = timeout_seconds
        self._client: Any = None

    @property
    def tier(self) -> str:
        return self._tier

    # ── Remote call (mocked in tests) ─────────────────────────────────

    def _client_instance(self) -> Any:
        if self._client is None:
            from llama_cloud import LlamaCloud  # deferred: optional dependency

            self._client = LlamaCloud(api_key=self._api_key)
        return self._client

    def _parse_remote(self, data: bytes, filename: str) -> Any:
        """Uploads the document and runs a parse job; returns the SDK response."""
        client = self._client_instance()
        uploaded = client.files.create(file=(filename, data), purpose="parse")
        return client.parsing.parse(
            file_id=uploaded.id,
            tier=self._tier,
            version="latest",
            expand=["text", "markdown"],
            timeout=self._timeout,
        )

    # ── Public API ────────────────────────────────────────────────────

    def parse_document(self, data: bytes, filename: str) -> list[ParsedPage]:
        """Parses a PDF or image with LlamaParse.

        Args:
            data: Raw file bytes.
            filename: Original filename (used for type detection server-side).

        Returns:
            One :class:`ParsedPage` per page, in order.

        Raises:
            BadRequestError: When the remote job fails for this document.
            ServiceUnavailableError: When the service cannot be reached.
        """
        logger.info("LlamaParse: uploading %s (%d bytes, tier=%s).", filename, len(data), self._tier)
        try:
            response = self._parse_remote(data, filename)
        except (BadRequestError, ServiceUnavailableError):
            raise
        except Exception as exc:  # network / auth / SDK errors
            logger.exception("LlamaParse request failed.")
            raise ServiceUnavailableError(f"LlamaParse request failed: {exc}") from exc

        status = _get(_get(response, "job"), "status")
        if status not in (None, "COMPLETED"):
            raise BadRequestError(f"LlamaParse could not parse '{filename}' (job status: {status}).")

        text_pages = _get(_get(response, "text"), "pages") or []
        md_pages = _get(_get(response, "markdown"), "pages") or []
        count = max(len(text_pages), len(md_pages))
        if count == 0:
            raise BadRequestError(f"LlamaParse returned no pages for '{filename}'.")

        pages: list[ParsedPage] = []
        for index in range(count):
            text = _get(text_pages[index], "text") if index < len(text_pages) else None
            markdown = _get(md_pages[index], "markdown") if index < len(md_pages) else None
            pages.append(
                ParsedPage(
                    page_number=index + 1,
                    text=(text or _markdown_to_text(markdown or "")).strip(),
                    markdown=markdown,
                )
            )
        logger.info("LlamaParse: %d page(s) parsed for %s.", len(pages), filename)
        return pages


def _get(obj: Any, key: str) -> Any:
    """Reads ``key`` from a pydantic model, dict or object; None when absent."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _markdown_to_text(markdown: str) -> str:
    """Cheap markdown → text: strips table pipes and heading markers.

    Used only when the ``text`` view is missing; keeps one cell per line so the
    line-aware field extractor behaves like it does on OCR output.
    """
    lines: list[str] = []
    for raw in markdown.splitlines():
        line = raw.strip().lstrip("#").strip()
        if not line or set(line) <= {"|", "-", ":", " "}:
            continue  # empty or table separator row
        if "|" in line:
            lines.extend(cell.strip() for cell in line.strip("|").split("|") if cell.strip())
        else:
            lines.append(line)
    return "\n".join(lines)
