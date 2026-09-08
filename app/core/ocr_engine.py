"""OCR engine abstraction with a PaddleOCR implementation.

The heavy dependencies (``paddlepaddle``, ``paddleocr``) are imported lazily
so the API starts without them; the OCR endpoint returns 503 until they are
installed.  Tests inject a fake engine through the FastAPI dependency.

Usage::

    from app.core.ocr_engine import get_ocr_engine
    engine = get_ocr_engine()
    lines = engine.recognize(image_bgr)
"""

from __future__ import annotations

import importlib.util
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Protocol, Union

from fastapi import Request

from app.config import get_settings
from app.exceptions import ServiceUnavailableError

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

    from app.core.llamaparse_engine import DocumentParser

logger = logging.getLogger(__name__)


@dataclass
class OcrLine:
    """One recognised text line.

    Attributes:
        text: Recognised string.
        confidence: Recognition confidence in ``[0, 1]``.
        box: Four ``[x, y]`` corner points of the text region, clockwise from
            top-left, in pixel coordinates of the image passed to the engine.
    """

    text: str
    confidence: float
    box: list[list[float]] = field(default_factory=list)


class OcrEngine(Protocol):
    """Anything that turns an image into text lines."""

    name: str

    def recognize(self, image: np.ndarray) -> list[OcrLine]:  # pragma: no cover
        """Runs detection + recognition on a BGR image."""
        ...


class PaddleOcrEngine:
    """Adapter over :class:`paddleocr.PaddleOCR` supporting the 2.x and 3.x APIs.

    The underlying model is created on first use and shared thereafter.  Model
    weights are downloaded by PaddleOCR on first run.
    """

    name = "paddleocr"

    # Model names per profile for the PaddleOCR 3.x pipeline API, benchmarked
    # CPU-only on a full-page GST invoice (same machine, same run):
    #
    #   tiny     PP-OCRv6_tiny     9.5 s/page  conf 0.978  missed the total amount
    #   fast     PP-OCRv6_small   32 s/page    conf 0.991  all GST fields found  ← default
    #   (old)    PP-OCRv5_mobile  87 s/page    conf 0.974  all GST fields found
    #   accurate PP-OCRv6_medium 177 s/page    conf 0.997  all GST fields found
    #
    # "accurate" passes no names, i.e. PaddleOCR's current defaults (v6 medium).
    _PROFILE_MODELS: dict[str, dict[str, str]] = {
        "tiny": {
            "text_detection_model_name": "PP-OCRv6_tiny_det",
            "text_recognition_model_name": "PP-OCRv6_tiny_rec",
        },
        "fast": {
            "text_detection_model_name": "PP-OCRv6_small_det",
            "text_recognition_model_name": "PP-OCRv6_small_rec",
        },
        "accurate": {},
    }

    def __init__(
        self,
        lang: str = "en",
        use_gpu: bool = False,
        enable_mkldnn: bool = False,
        profile: str = "fast",
        cpu_threads: int = 0,
    ) -> None:
        self._lang = lang
        self._use_gpu = use_gpu
        self._profile = profile if profile in self._PROFILE_MODELS else "fast"
        self._cpu_threads = cpu_threads
        # oneDNN (MKL-DNN) is off by default: PaddlePaddle 3.3's PIR executor
        # fails with "ConvertPirAttribute2RuntimeAttribute not support
        # pir::ArrayAttribute<pir::DoubleAttribute>" on the PP-OCRv5/v6 models
        # when oneDNN is enabled on CPU.  Plain CPU inference works.
        self._enable_mkldnn = enable_mkldnn
        self._ocr: Any = None
        self._lock = threading.Lock()
        # PaddleOCR pipelines are not thread-safe; concurrent uploads run in the
        # worker pool, so recognition is serialised on this lock.
        self._predict_lock = threading.Lock()

    # ── Initialisation ────────────────────────────────────────────────

    def _load(self) -> Any:
        if self._ocr is not None:
            return self._ocr
        with self._lock:
            if self._ocr is not None:
                return self._ocr
            from paddleocr import PaddleOCR  # heavy import, deferred

            logger.info(
                "Loading PaddleOCR (lang=%s, gpu=%s, mkldnn=%s, profile=%s)…",
                self._lang, self._use_gpu, self._enable_mkldnn, self._profile,
            )
            try:
                # PaddleOCR 3.x.  Textline orientation is only worth its cost
                # with the accurate profile; the pipeline deskews pages itself.
                models = self._PROFILE_MODELS[self._profile]
                kwargs: dict[str, Any] = dict(
                    device="gpu" if self._use_gpu else "cpu",
                    enable_mkldnn=self._enable_mkldnn,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=self._profile == "accurate",
                    **models,
                )
                if not models:  # explicit model names override `lang`; only pass it when meaningful
                    kwargs["lang"] = self._lang
                if self._cpu_threads > 0:
                    kwargs["cpu_threads"] = self._cpu_threads
                self._ocr = PaddleOCR(**kwargs)
            except TypeError:
                # PaddleOCR 2.x
                self._ocr = PaddleOCR(
                    lang=self._lang,
                    use_gpu=self._use_gpu,
                    enable_mkldnn=self._enable_mkldnn,
                    use_angle_cls=True,
                    show_log=False,
                )
            logger.info("PaddleOCR ready.")
            return self._ocr

    # ── Recognition ───────────────────────────────────────────────────

    def recognize(self, image: np.ndarray) -> list[OcrLine]:
        """Runs PaddleOCR on a BGR image and normalises the result.

        Args:
            image: HxWx3 ``uint8`` array in BGR channel order.

        Returns:
            Recognised lines in reading order as returned by the engine.
        """
        ocr = self._load()

        with self._predict_lock:
            if hasattr(ocr, "predict"):  # 3.x pipeline API
                results = ocr.predict(image)
                return [line for res in results for line in _lines_from_v3(res)]

            raw = ocr.ocr(image, cls=True)  # 2.x API
            return _lines_from_v2(raw)


def _lines_from_v3(res: Any) -> list[OcrLine]:
    """Converts a PaddleOCR 3.x result object into :class:`OcrLine` items."""
    texts = _get(res, "rec_texts") or []
    scores = _get(res, "rec_scores") or []
    polys = _get(res, "rec_polys")
    if polys is None:
        polys = _get(res, "dt_polys") or []
    lines: list[OcrLine] = []
    for index, text in enumerate(texts):
        if not text:
            continue
        score = float(scores[index]) if index < len(scores) else 0.0
        box = _to_points(polys[index]) if index < len(polys) else []
        lines.append(OcrLine(text=str(text), confidence=score, box=box))
    return lines


def _lines_from_v2(raw: Any) -> list[OcrLine]:
    """Converts the PaddleOCR 2.x nested list result into :class:`OcrLine` items."""
    lines: list[OcrLine] = []
    if not raw:
        return lines
    for page in raw:
        if not page:
            continue
        for entry in page:
            try:
                box, (text, score) = entry
            except (TypeError, ValueError):
                continue
            if text:
                lines.append(OcrLine(text=str(text), confidence=float(score), box=_to_points(box)))
    return lines


def _get(obj: Any, key: str) -> Any:
    """Reads ``key`` from a dict-like or attribute-style result object."""
    if isinstance(obj, dict):
        return obj.get(key)
    try:
        return obj[key]
    except (KeyError, TypeError, IndexError):
        return getattr(obj, key, None)


def _to_points(poly: Any) -> list[list[float]]:
    """Converts a 4x2 array-like polygon into a plain list of float pairs."""
    try:
        return [[float(pt[0]), float(pt[1])] for pt in poly]
    except (TypeError, ValueError, IndexError):
        return []


# ── FastAPI dependency ─────────────────────────────────────────────────────

OcrBackend = Union[OcrEngine, "DocumentParser"]
"""Either an image-level engine (PaddleOCR) or a whole-document parser (LlamaParse)."""

_engine_singleton: Any = None
_engine_lock = threading.Lock()


@lru_cache(maxsize=1)
def ocr_dependencies_available() -> bool:
    """True when the local OCR stack (numpy, OpenCV, PyMuPDF, PaddleOCR) is installed.

    Uses ``find_spec`` rather than importing: importing paddleocr takes several
    seconds and would stall the lightweight ``/ocr/status`` endpoint.
    """
    return all(importlib.util.find_spec(name) is not None for name in ("numpy", "cv2", "pymupdf", "paddleocr"))


def backend_available(settings: Any | None = None) -> bool:
    """True when the configured ``OCR_BACKEND`` can actually run."""
    settings = settings or get_settings()
    if settings.ocr_backend == "llamaparse":
        from app.core.llamaparse_engine import llamaparse_dependencies_available

        return bool(settings.llama_cloud_api_key) and llamaparse_dependencies_available()
    return ocr_dependencies_available()


def build_engine(settings: Any) -> OcrBackend:
    """Constructs the backend selected by ``settings.ocr_backend`` (no caching).

    Raises:
        ServiceUnavailableError: When the backend's dependencies or credentials
            are missing.
    """
    if settings.ocr_backend == "llamaparse":
        from app.core.llamaparse_engine import LlamaParseEngine

        return LlamaParseEngine(
            api_key=settings.llama_cloud_api_key,
            tier=settings.llamaparse_tier,
            timeout_seconds=settings.llamaparse_timeout_seconds,
        )

    if not ocr_dependencies_available():
        raise ServiceUnavailableError(
            "OCR is not available: install the dependencies with "
            "'pip install -r requirements.txt'."
        )
    return PaddleOcrEngine(
        lang=settings.ocr_lang,
        use_gpu=settings.ocr_use_gpu,
        enable_mkldnn=settings.ocr_enable_mkldnn,
        profile=settings.ocr_model_profile,
        cpu_threads=settings.ocr_cpu_threads,
    )


def ocr_engine_factory(request: Request) -> Callable[[], OcrBackend]:
    """The OCR backend as a *callable*, for endpoints that may not need it.

    ``Depends(get_ocr_engine)`` is resolved before the handler runs, so it
    builds (and on a server without PaddleOCR, fails on) the local engine even
    when the request asked for a pipeline that reads pages at Azure. Handing
    over a callable defers that to whoever actually needs it.

    FastAPI cannot apply a dependency override to a call it never makes, so the
    override map is consulted here; tests that swap ``get_ocr_engine`` keep
    working unchanged.
    """
    override = request.app.dependency_overrides.get(get_ocr_engine)
    return override or get_ocr_engine


def get_ocr_engine() -> OcrBackend:
    """Returns the shared OCR backend, or raises 503 if it cannot run.

    Used as a FastAPI dependency so tests can substitute a fake engine.
    """
    global _engine_singleton
    if _engine_singleton is None:
        with _engine_lock:
            if _engine_singleton is None:
                _engine_singleton = build_engine(get_settings())
    return _engine_singleton
