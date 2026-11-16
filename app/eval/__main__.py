"""CLI for scoring the invoice extractor.

    # Score every golden document against its recorded OCR output (fast, no models)
    python -m app.eval

    # Gate a build on it
    python -m app.eval --fail-under 0.99

    # Re-record with the real engine after changing OCR settings, then score
    python -m app.eval --record --profile accurate --dpi 300

Replay is the default because it is the mode you can afford to run often: it
takes milliseconds, needs no model weights, and isolates the extraction logic
from the engine underneath it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

from app.eval import dataset
from app.eval.metrics import DocumentScore, format_report, score_document


def _extract(document: dataset.GoldenDocument) -> dict[str, Any]:
    """Runs field extraction over a document's replayed pages."""
    from app.services import ocr_service

    fields = ocr_service.extract_invoice_fields(document.full_text, pages=document.pages)
    payload = dataclasses.asdict(fields)
    # The golden grades how many rows survive validation, not their contents:
    # row-level accuracy is asserted in tests/test_table_extraction.py.
    payload["line_item_count"] = len(fields.line_items)
    return payload


def evaluate(names: list[str]) -> list[DocumentScore]:
    """Scores each named document against its golden expectations."""
    scores: list[DocumentScore] = []
    for name in names:
        document = dataset.load(name)
        if not document.pages:
            print(f"skipping '{name}': no recording — run with --record first.", file=sys.stderr)
            continue
        scores.append(score_document(name, document.expected, _extract(document)))
    return scores


def record(names: list[str], profile: str, dpi: int) -> None:
    """Re-records real engine output for each document."""
    import os

    os.environ["OCR_MODEL_PROFILE"] = profile
    from app.config import get_settings

    get_settings.cache_clear()
    settings = get_settings()
    from app.core.ocr_engine import build_engine

    engine = build_engine(settings)
    for name in names:
        source = next(Path("s_data").glob(f"{name}.*"), None)
        if source is None:
            print(f"no source document for '{name}' in s_data/", file=sys.stderr)
            continue
        payload = dataset.record_document(source, engine, dpi=dpi)
        payload["model_profile"] = profile
        target = dataset.RECORDED_DIR / f"{name}.ocr.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        lines = sum(len(p["lines"]) for p in payload["pages"])
        print(f"recorded {lines} lines from {source.name} -> {target} ({payload['recorded_seconds']}s)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.eval", description=__doc__)
    parser.add_argument("documents", nargs="*", help="golden names (default: all)")
    parser.add_argument("--record", action="store_true", help="re-run the real engine first")
    parser.add_argument("--profile", default="fast", choices=("tiny", "fast", "accurate"))
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--fail-under", type=float, default=None, metavar="F1",
                        help="exit non-zero when mean macro F1 falls below this")
    parser.add_argument("--json", action="store_true", help="emit machine-readable output")
    parser.add_argument("--logfire", action="store_true", help="send numeric evaluation results to configured Logfire")
    args = parser.parse_args(argv)

    names = args.documents or dataset.available()
    if not names:
        print("no golden documents found under eval/golden/", file=sys.stderr)
        return 1

    if args.record:
        record(names, args.profile, args.dpi)

    scores = evaluate(names)
    if not scores:
        return 1

    if args.json:
        print(json.dumps(
            [
                {
                    "document": s.document,
                    "macro_f1": round(s.macro_f1, 4),
                    "exact_match_rate": round(s.exact_match_rate, 4),
                    "fields": [
                        {"field": f.field, "precision": round(f.precision, 4),
                         "recall": round(f.recall, 4), "f1": round(f.f1, 4), "exact": f.exact}
                        for f in s.fields
                    ],
                }
                for s in scores
            ],
            indent=2,
        ))
    else:
        for score in scores:
            print(format_report(score))
            print()

    mean_f1 = sum(s.macro_f1 for s in scores) / len(scores)
    if not args.json:
        print(f"mean macro F1 across {len(scores)} document(s): {mean_f1:.3f}")

    if args.logfire:
        from app.config import get_settings
        from app.core import observability

        observability.configure(get_settings())
        observability.record_evaluation("invoice-extraction-replay", [
            {"case": "macro_f1", "passed": mean_f1 >= (args.fail_under or 0.99), "score": mean_f1},
            {"case": "exact_match_rate", "passed": all(s.exact_match_rate >= 0.99 for s in scores),
             "score": sum(s.exact_match_rate for s in scores) / len(scores)},
        ])
        flushed = observability.flush()
        delivery = observability.delivery_status()
        print(f"Logfire flush completed={flushed}; ingestion acknowledgements={delivery}", file=sys.stderr)

    if args.fail_under is not None and mean_f1 < args.fail_under:
        print(f"FAIL: {mean_f1:.3f} is below the --fail-under threshold {args.fail_under:.3f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
