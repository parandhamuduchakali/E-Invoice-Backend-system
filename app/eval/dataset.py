"""Loading recorded OCR output and golden expectations.

Two kinds of file live under ``eval/``:

``eval/recorded/<name>.ocr.json``
    Real engine output for a document — every recognised line with its box and
    confidence — captured once by :func:`record_document`.  Replaying it exercises
    the *extraction* logic (grids, regexes, validation) deterministically, in
    milliseconds, with no model weights.  That is what CI can afford to run on
    every commit.

``eval/golden/<name>.json``
    What the document actually says, read off the page by a human.  Never
    generated from pipeline output: a golden file derived from the system it
    grades only measures self-consistency.

Separating the two matters because they fail for different reasons.  A drop in
score against a recorded fixture means someone broke the parsing; a drop when
re-recording means the engine, its version, or its settings changed.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.ocr_engine import OcrLine
from app.services.ocr_service import OcrPage

EVAL_ROOT = Path(__file__).resolve().parents[2] / "eval"
RECORDED_DIR = EVAL_ROOT / "recorded"
GOLDEN_DIR = EVAL_ROOT / "golden"


@dataclass
class GoldenDocument:
    """One graded document.

    Attributes:
        name: Stem shared by the golden and recorded files.
        expected: Ground-truth field values to score against.
        pages: Replayed OCR pages, when a recording exists.
        recording: Metadata of the recording (engine, profile, dpi).
    """

    name: str
    expected: dict[str, Any]
    pages: list[OcrPage]
    recording: dict[str, Any]

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.text for page in self.pages)


def _pages_from_recording(payload: dict[str, Any]) -> list[OcrPage]:
    return [
        OcrPage(
            page_number=page["page_number"],
            width=page["width"],
            height=page["height"],
            skew_degrees=page["skew_degrees"],
            lines=[
                OcrLine(text=line["text"], confidence=line["confidence"], box=line["box"])
                for line in page["lines"]
            ],
        )
        for page in payload["pages"]
    ]


def load(name: str) -> GoldenDocument:
    """Loads one document's golden expectations and recorded OCR output.

    Raises:
        FileNotFoundError: When the golden file is missing.
    """
    golden_path = GOLDEN_DIR / f"{name}.json"
    if not golden_path.is_file():
        raise FileNotFoundError(f"No golden file for '{name}' at {golden_path}")
    golden = json.loads(golden_path.read_text(encoding="utf-8"))

    recorded_path = RECORDED_DIR / f"{name}.ocr.json"
    if recorded_path.is_file():
        payload = json.loads(recorded_path.read_text(encoding="utf-8"))
        return GoldenDocument(name, golden["expected"], _pages_from_recording(payload), payload)
    return GoldenDocument(name, golden["expected"], [], {})


def available() -> list[str]:
    """Names of every document that has a golden file."""
    return sorted(p.stem for p in GOLDEN_DIR.glob("*.json"))


def record_document(source: Path, engine: Any, *, dpi: int, max_pages: int = 5) -> dict[str, Any]:
    """Runs the real engine over ``source`` and returns a replayable recording.

    Re-record when the engine, its version, or the render settings change —
    and expect the scores to move, which is the point.
    """
    from app.services import ocr_service

    started = time.perf_counter()
    document = ocr_service.extract_document(
        source.read_bytes(), source.name, engine, dpi=dpi, max_pages=max_pages
    )
    elapsed = time.perf_counter() - started
    return {
        "source": source.name,
        "engine": document.engine,
        "dpi": dpi,
        "recorded_seconds": round(elapsed, 1),
        "pages": [
            {
                "page_number": page.page_number,
                "width": page.width,
                "height": page.height,
                "skew_degrees": page.skew_degrees,
                "lines": [
                    {
                        "text": line.text,
                        "confidence": round(line.confidence, 4),
                        "box": [[round(x, 1), round(y, 1)] for x, y in line.box],
                    }
                    for line in page.lines
                ],
            }
            for page in document.pages
        ],
    }
