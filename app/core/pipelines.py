"""The two extraction pipelines, and choosing between them.

``rules``
    The configured OCR backend (PaddleOCR on this server, or LlamaParse) and
    the rule-based extractor: label vocabularies, layout, the table grid and
    the role assignment in :mod:`app.services.invoice_fields`. Free, local,
    deterministic, and every value carries the label that identified it.

``ai``
    Azure AI Vision reads the document (or, when Vision is not configured,
    the same OCR backend as above), and an Azure OpenAI chat model turns the
    text into the structured JSON. Stronger on layouts the rules have never
    seen; costs money per page; the document's text leaves the server. Every
    identifier the model returns is checked against the OCR text before it is
    believed (:mod:`app.services.llm_fields`).

The client chooses per upload; the deployment sets the default. This module
knows which pipelines are configured, says so for the status endpoint, and
hands the endpoints and the worker the engine and extractor to run.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from app.config import get_settings
from app.exceptions import BadRequestError

PipelineName = Literal["rules", "ai"]
PIPELINES: tuple[PipelineName, ...] = ("rules", "ai")


@dataclass(slots=True)
class PipelineInfo:
    """What a pipeline is and whether this server can run it.

    Attributes:
        name: ``rules`` or ``ai``.
        label: Short name for a UI.
        available: Whether it can run here right now.
        reason: Why not, when it cannot.
        ocr: The OCR backend it would use.
        extractor: The field extractor it would use.
        data_leaves_server: Whether the document (or its text) is sent to a
            third party. The UI must say so before a user picks it.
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


@dataclass(slots=True)
class ResolvedPipeline:
    """A pipeline ready to run: the engine to read with and, for ``ai``, the model."""

    name: str
    engine: Any
    llm: Any | None = None


def vision_configured(settings: Any | None = None) -> bool:
    settings = settings or get_settings()
    return bool(settings.azure_vision_endpoint and settings.azure_vision_key)


def ai_configured(settings: Any | None = None) -> bool:
    settings = settings or get_settings()
    return bool(settings.azure_openai_endpoint and settings.azure_openai_api_key and settings.azure_openai_deployment)


def describe(settings: Any | None = None, *, local_ocr_available: bool | None = None) -> list[PipelineInfo]:
    """Both pipelines, as the status endpoint reports them.

    Args:
        settings: Application settings.
        local_ocr_available: Whether the configured OCR backend can run; looked
            up when not given.
    """
    settings = settings or get_settings()
    if local_ocr_available is None:
        from app.core.ocr_engine import backend_available

        local_ocr_available = backend_available(settings)

    local_ocr = "llamaparse" if settings.ocr_backend == "llamaparse" else "paddleocr"
    local_leaves = settings.ocr_backend == "llamaparse"

    rules = PipelineInfo(
        name="rules",
        label="Rule-based",
        available=local_ocr_available,
        reason="" if local_ocr_available else "The OCR backend is not installed or not configured.",
        ocr=local_ocr,
        extractor="rules",
        data_leaves_server=local_leaves,
        description=(
            f"{'LlamaParse' if local_leaves else 'PaddleOCR on this server'} reads the page; label vocabularies, "
            "layout and the table grid pick out the fields. Free and deterministic; every value shows the label that found it."
        ),
    )

    ai_ok = ai_configured(settings)
    ai_ocr = "azure-vision" if vision_configured(settings) else local_ocr
    ai_available = ai_ok and (vision_configured(settings) or local_ocr_available)
    if not ai_ok:
        reason = "Azure OpenAI is not configured (AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT)."
    elif not ai_available:
        reason = "Neither Azure Vision nor a local OCR backend is available to read the page."
    else:
        reason = ""
    ai = PipelineInfo(
        name="ai",
        label="AI (Azure)",
        available=ai_available,
        reason=reason,
        ocr=ai_ocr,
        extractor=f"azure-openai:{settings.azure_openai_deployment}" if ai_ok else "azure-openai",
        data_leaves_server=True,
        description=(
            f"{'Azure AI Vision' if ai_ocr == 'azure-vision' else 'The local OCR backend'} reads the page and Azure OpenAI "
            f"({settings.azure_openai_deployment or 'gpt'}) fills the invoice schema. Handles layouts the rules have not seen; "
            "billed per page; the document text is sent to Azure. Identifiers are checked against the OCR text before they are trusted."
        ),
    )
    return [rules, ai]


# -- singletons -------------------------------------------------------------

_lock = threading.Lock()
_vision: Any = None
_llm: Any = None
_built_for: tuple[str, ...] | None = None


def _fingerprint(settings: Any) -> tuple[str, ...]:
    return (
        settings.azure_vision_endpoint,
        settings.azure_vision_key,
        settings.azure_openai_endpoint,
        settings.azure_openai_api_key,
        settings.azure_openai_deployment,
        settings.azure_openai_api_version,
    )


def reset_pipelines() -> None:
    """Drops the cached clients (tests, or after settings change)."""
    global _vision, _llm, _built_for
    with _lock:
        # _built_for first: a reader that passes the fingerprint check is then
        # guaranteed to see clients, not the None of a reset in progress.
        _built_for = None
        _vision = _llm = None


def vision_engine(settings: Any | None = None) -> Any:
    """The shared Azure Vision client."""
    settings = settings or get_settings()
    _ensure_built(settings)
    return _vision


def llm_extractor(settings: Any | None = None) -> Any:
    """The shared Azure OpenAI client."""
    settings = settings or get_settings()
    _ensure_built(settings)
    return _llm


def _ensure_built(settings: Any) -> None:
    """Builds the Azure clients once per distinct configuration.

    The three module globals are published as one tuple under the lock. Setting
    them one at a time let a concurrent reader see the cleared ``_vision`` of a
    reset while ``_built_for`` still said it was current, and get None back for
    a pipeline it had just been told was available.
    """
    global _vision, _llm, _built_for
    fingerprint = _fingerprint(settings)
    if _built_for == fingerprint:
        return
    with _lock:
        if _built_for == fingerprint:
            return
        from app.core.azure_vision_engine import AzureVisionEngine
        from app.core.llm_extractor import AzureOpenAIExtractor

        vision = (
            AzureVisionEngine(
                settings.azure_vision_endpoint,
                settings.azure_vision_key,
                timeout_seconds=settings.azure_vision_timeout_seconds,
                dpi=settings.ocr_dpi,
            )
            if vision_configured(settings)
            else None
        )
        llm = (
            AzureOpenAIExtractor(
                settings.azure_openai_endpoint,
                settings.azure_openai_api_key,
                settings.azure_openai_deployment,
                settings.azure_openai_api_version,
                timeout_seconds=settings.azure_timeout_seconds,
            )
            if ai_configured(settings)
            else None
        )
        _vision, _llm, _built_for = vision, llm, fingerprint


# -- choosing -----------------------------------------------------------------


def resolve(
    name: str | None,
    default_engine: Callable[[], Any],
    settings: Any | None = None,
) -> ResolvedPipeline:
    """Turns a requested pipeline name into something that can run.

    Args:
        name: ``rules``, ``ai``, or None for the deployment default.
        default_engine: Builds (or returns) the configured OCR backend. A
            callable so the AI pipeline with Azure Vision never loads PaddleOCR.
        settings: Application settings.

    Raises:
        BadRequestError: An unknown name, or ``ai`` on a server without Azure
            OpenAI configured.
    """
    settings = settings or get_settings()
    chosen = name or settings.extraction_pipeline
    if chosen not in PIPELINES:
        raise BadRequestError(f"Unknown extraction pipeline '{chosen}'. Choose one of: {', '.join(PIPELINES)}.")
    if chosen == "rules":
        return ResolvedPipeline("rules", default_engine(), None)

    if not ai_configured(settings):
        raise BadRequestError(
            "The AI pipeline is not configured on this server. Set AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY and "
            "AZURE_OPENAI_DEPLOYMENT (and AZURE_VISION_ENDPOINT / AZURE_VISION_KEY to read pages with Azure Vision), "
            "or choose the rule-based pipeline."
        )
    engine = vision_engine(settings) if vision_configured(settings) else default_engine()
    return ResolvedPipeline("ai", engine, llm_extractor(settings))
