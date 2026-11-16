"""Page-grounded text/table/visual retrieval with an optional vision answerer.

The default text index uses deterministic hashed word embeddings. Optional local
CLIP vectors share an image/text space for visual search. Both are stored in SQL
JSON alongside page geometry; neither an OCR confidence nor cosine is accuracy.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections import Counter
from dataclasses import asdict
from io import BytesIO
from typing import Any

from app.exceptions import BadRequestError, ServiceUnavailableError
from app.schemas.qa import AnswerResponse, Citation, QuestionRequest

_STOP = set(
    "what which is are was were the a an of for to in on and please show tell me this document invoice".split()
)
_ALIASES = {
    "price": "rate",
    "unit_price": "rate",
    "quantity": "qty",
    "items": "item",
    "rows": "row",
    "supplier": "seller",
    "recipient": "buyer",
    "payable": "total",
}
_clip: Any = None
_clip_lock = threading.Lock()
TEXT_MODEL = "hashed-words-v1-512"
VISUAL_MODEL = "clip-ViT-B-32"


def tokens(text: str) -> list[str]:
    return [_ALIASES.get(t, t) for t in re.findall(r"[^\W_]+", text.lower()) if t not in _STOP]


def embed(text: str) -> list[float]:
    vector = [0.0] * 512
    for word, count in Counter(tokens(text)).items():
        digest = hashlib.sha256(word.encode()).digest()
        vector[int.from_bytes(digest[:4], "big") % 512] += (1 + math.log(count)) * (
            1 if digest[4] & 1 else -1
        )
    norm = math.sqrt(sum(v * v for v in vector)) or 1
    return [round(v / norm, 7) for v in vector]


def clip_model() -> Any:
    """Explicit opt-in; first use downloads the model into the HF cache."""
    global _clip
    with _clip_lock:
        if _clip is None:
            from sentence_transformers import SentenceTransformer

            _clip = SentenceTransformer(VISUAL_MODEL)
    return _clip


def _region(lines: list[dict], width: int, height: int) -> list[float] | None:
    points = [p for line in lines for p in line.get("box", [])]
    if not points or not width or not height:
        return None
    xs, ys = [p[0] / width for p in points], [p[1] / height for p in points]
    return [max(0, min(1, v)) for v in (min(xs), min(ys), max(xs), max(ys))]


def build_index(result: Any, fields: Any) -> dict:
    """Retain raw OCR lines and page-specific table rows, never guess a page."""
    from app.services.ocr_service import extract_invoice_fields

    pages, chunks = [], []
    for page in result.pages:
        lines = [asdict(line) for line in page.lines]
        pages.append(
            {
                "page_number": page.page_number,
                "width": page.width,
                "height": page.height,
                "skew_degrees": page.skew_degrees,
                "lines": lines,
            }
        )
        # Overlapping windows keep labels next to values even when OCR splits them.
        for start in range(0, len(lines), 4):
            window = lines[start : start + 6]
            text = "\n".join(line["text"] for line in window)[:4000]
            chunks.append(
                {
                    "page_number": page.page_number,
                    "text": text,
                    "source": "text",
                    "region": _region(window, page.width, page.height),
                    "vector": embed(text),
                }
            )
        # Reconstruct each page separately so a row cannot acquire another page's citation.
        page_fields = extract_invoice_fields(page.text, pages=[page])
        for item in page_fields.line_items:
            row = asdict(item)
            text = "; ".join(
                f"{k}: {v}"
                for k, v in row.items()
                if v is not None and k not in ("warnings", "confidence")
            )
            matched = [line for line in lines if item.description.lower() in line["text"].lower()]
            chunks.append(
                {
                    "page_number": page.page_number,
                    "text": text,
                    "source": "table",
                    "region": _region(matched, page.width, page.height),
                    "vector": embed(text),
                }
            )
        # Label/value columns can be far apart in the OCR reading order. Keep
        # role-assigned header/total records too, but only cite a page where
        # the value actually occurs; never infer its page from a global field.
        if fields is not None:
            # Use fields reconstructed from this page's own OCR. A global
            # model-assigned role is not proved merely because its value (often
            # a repeated number or party name) occurs somewhere on this page.
            structured = asdict(page_fields.structured)
            for section in ("document", "supplier", "recipient", "shipping", "dispatch", "totals"):
                for name, value in structured.get(section, {}).items():
                    if value is None or isinstance(value, bool | list | dict):
                        continue
                    if isinstance(value, int | float):

                        def matches(line):
                            numbers = re.findall(
                                r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?![\w.])", line["text"]
                            )
                            return any(
                                abs(float(n.replace(",", "")) - value) < 0.005 for n in numbers
                            )
                    else:

                        def matches(line):
                            return (
                                re.search(
                                    r"(?<!\w)" + re.escape(str(value)) + r"(?!\w)",
                                    line["text"],
                                    re.I,
                                )
                                is not None
                            )

                    matched = [line for line in lines if matches(line)]
                    if not matched:
                        continue
                    text = f"{section}.{name}: {value}\nSource: " + " | ".join(
                        line["text"] for line in matched
                    )
                    chunks.append(
                        {
                            "page_number": page.page_number,
                            "text": text,
                            "source": "table",
                            "record_type": "field",
                            "region": _region(matched, page.width, page.height),
                            "vector": embed(text),
                        }
                    )
    return {
        "version": 1,
        "text_model": TEXT_MODEL,
        "visual_model": None,
        "pages": pages,
        "chunks": chunks,
        "warnings": list(
            dict.fromkeys(
                (fields.structured.warnings if fields is not None else [])
                + [
                    warning
                    for item in (fields.line_items if fields is not None else [])
                    for warning in item.warnings
                ]
            )
        )[:20],
    }


def render_page(data: bytes, content_type: str | None, page: dict) -> bytes:
    """Render one source page in the coordinate system used by the OCR boxes."""
    import cv2
    import numpy as np

    from app.services.ocr_service import decode_image, rotate_image

    if content_type == "application/pdf":
        import pymupdf

        try:
            doc = pymupdf.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise BadRequestError("The stored file is not a readable PDF.") from exc
        with doc:
            if doc.is_encrypted and not doc.authenticate(""):
                raise BadRequestError("The PDF is password protected.")
            number = page["page_number"]
            if not isinstance(number, int) or not 1 <= number <= len(doc):
                raise BadRequestError("Page is outside this document.")
            source_page = doc[number - 1]
            longest = max(source_page.rect.width, source_page.rect.height)
            if not math.isfinite(longest) or longest <= 0:
                raise BadRequestError("The PDF has invalid page dimensions.")
            # Bound the native raster allocation itself, before imdecode/resize.
            scale = min(2, 1800 / longest)
            pix = source_page.get_pixmap(
                matrix=pymupdf.Matrix(scale, scale), alpha=False, colorspace=pymupdf.csRGB
            )
            image = (
                np.frombuffer(pix.samples, dtype=np.uint8)
                .reshape(pix.height, pix.width, 3)[:, :, ::-1]
                .copy()
            )
    else:
        image = decode_image(data)
    width, height = page.get("width", 0), page.get("height", 0)
    if width and height:
        # Only aspect ratio matters to normalized citations; cap rendering memory.
        scale = min(1, 1800 / max(width, height))
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))))
    if page.get("skew_degrees"):
        image = rotate_image(image, page["skew_degrees"])
    ok, png = cv2.imencode(".png", image)
    if not ok:
        raise ServiceUnavailableError("Could not render this page.")
    return png.tobytes()


def add_visual_vectors(index: dict, data: bytes, content_type: str | None) -> dict:
    """Embed page pixels using CLIP; write a new JSON value for SQLAlchemy."""
    from PIL import Image

    index = json.loads(json.dumps(index))
    model = clip_model()
    for page in index["pages"]:
        with Image.open(BytesIO(render_page(data, content_type, page))) as image:
            page["visual_vector"] = model.encode(
                image.convert("RGB"), normalize_embeddings=True
            ).tolist()
    index["visual_model"] = VISUAL_MODEL
    return index


def route(question: str, requested: str) -> str:
    if requested != "auto":
        return requested
    if re.search(
        r"\b(logo|signature|stamp|colour|color|image|diagram|chart|picture|visual|flow)\b",
        question,
        re.I,
    ):
        return "visual"
    if re.search(r"\b(table|items?|rows?|qty|quantity|hsn|rate|price)\b", question, re.I):
        return "hybrid"
    return "text"


def retrieve(index: dict, request: QuestionRequest) -> tuple[str, list[Citation]]:
    mode = route(request.question, request.mode)
    query = embed(request.question)
    query_words = set(tokens(request.question))
    list_table = not (
        query_words - {"item", "row", "table", "list", "all", "line", "details", "listed"}
    )
    candidates = []
    chunks = index.get("chunks", [])
    if mode == "visual":
        visual_query = None
        if index.get("visual_model") == VISUAL_MODEL:
            visual_query = clip_model().encode(request.question, normalize_embeddings=True).tolist()
        for page in index["pages"]:
            text = "\n".join(line["text"] for line in page["lines"])
            vector = page.get("visual_vector") if visual_query is not None else embed(text)
            score = sum(
                a * b
                for a, b in zip(visual_query if visual_query is not None else query, vector or [])
            )
            candidates.append(
                (
                    score,
                    {
                        "page_number": page["page_number"],
                        "text": text[:4000],
                        "region": None,
                        "source": "visual",
                    },
                )
            )
    else:
        for chunk in chunks:
            if list_table and chunk.get("record_type") == "field":
                continue
            if mode == "table" and chunk["source"] != "table":
                continue
            overlap = query_words & set(tokens(chunk["text"]))
            # Hash collisions alone must never count as evidence.
            if not overlap and not (list_table and chunk["source"] == "table"):
                continue
            score = sum(a * b for a, b in zip(query, chunk["vector"])) + len(overlap) / max(
                1, len(query_words)
            )
            if chunk["source"] == "table" and mode in ("table", "hybrid"):
                score += 0.25
            if chunk.get("record_type") == "field":
                score += 0.5
            candidates.append((score, chunk))
    candidates = [
        (score, chunk)
        for score, chunk in candidates
        if request.page_number is None or chunk["page_number"] == request.page_number
    ]
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    citations = []
    seen = set()
    for score, chunk in candidates:
        key = (chunk["page_number"], chunk["text"])
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            Citation(
                id=f"E{len(citations) + 1}",
                page_number=chunk["page_number"],
                region=chunk["region"],
                text=chunk["text"],
                source=chunk["source"],
                score=round(score, 4),
            )
        )
        if len(citations) == (3 if mode == "visual" else 6):
            break
    return mode, citations


def answer(
    index: dict,
    request: QuestionRequest,
    *,
    model: Any = None,
    images: dict[int, bytes] | None = None,
    evidence: tuple[str, list[Citation]] | None = None,
) -> AnswerResponse:
    mode, citations = evidence if evidence is not None else retrieve(index, request)
    warnings = list(index.get("warnings", []))
    if not citations:
        return AnswerResponse(
            answer="I could not find supporting evidence. Try another question or page.",
            mode=mode,
            method="retrieval",
            abstained=True,
        )
    if mode == "visual" and not index.get("visual_model"):
        warnings.append(
            "CLIP is not indexed: pages were selected using OCR text. Specify a page if the relevant graphic has no text."
        )
    if model is None:
        if mode == "visual":
            return AnswerResponse(
                answer="Visual interpretation needs the model option. These are candidate pages for review.",
                mode=mode,
                method="retrieval",
                citations=citations,
                warnings=warnings,
                abstained=True,
            )
        return AnswerResponse(
            answer="Retrieved source evidence:\n\n"
            + "\n\n".join(f"[{c.id}] {c.text}" for c in citations),
            mode=mode,
            method="retrieval",
            citations=citations,
            warnings=warnings,
        )
    try:
        payload = model.answer_question(
            request.question, [c.model_dump() for c in citations], images or {}
        )
        selected = payload.get("citation_ids", [])
        valid_ids = {c.id for c in citations}
        if (
            not isinstance(payload.get("answer"), str)
            or not payload["answer"].strip()
            or not isinstance(selected, list)
            or not selected
            or any(i not in valid_ids for i in selected)
        ):
            raise ValueError("Model returned an answer without valid source citations.")
        citations = [c for c in citations if c.id in selected]
        return AnswerResponse(
            answer=payload["answer"],
            mode=mode,
            method="vision-language-model" if images else "language-model",
            citations=citations,
            warnings=warnings,
        )
    except Exception:
        # Do not expose provider response bodies, secrets, or a fabricated fallback answer.
        warnings.append(
            "The model could not produce a cited answer. Review the retrieved evidence or retry."
        )
        return AnswerResponse(
            answer="No verified model answer is available.",
            mode=mode,
            method="retrieval",
            citations=citations,
            warnings=warnings,
            abstained=True,
        )
