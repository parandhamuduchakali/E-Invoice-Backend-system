"""Extraction quality gate, scored against hand-written ground truth.

This replays *recorded* PaddleOCR output (``eval/recorded/``) rather than
running the engine, so it needs no model weights, finishes in milliseconds and
is safe to run on every commit.  What it protects is the layer above the
engine: the table grid, the field regexes, the row validation.

It is deliberately a floor, not an equality assertion.  Pinning every field
would make the file churn on any harmless change; a floor catches the thing
that matters — extraction silently getting worse.

Re-record and re-check the golden when the engine or its settings change:

    python -m app.eval --record --profile fast --dpi 200
"""

from __future__ import annotations

import dataclasses

import pytest

from app.eval import dataset
from app.eval.metrics import format_report, score_document, score_field
from app.services import ocr_service

# The extractor scores 1.00 on the reference document today. The gate sits a
# little below so an unrelated rounding change cannot fail a build, while any
# real regression (a dropped field, a broken regex) lands well under it.
MIN_MACRO_F1 = 0.99

# Fields an invoice cannot be filed without: these are checked individually,
# because a high average must not be able to hide one of them going missing.
CRITICAL_FIELDS = ("invoice_numbers", "dates", "total_amount", "irn")


@pytest.fixture(scope="module")
def scored():
    document = dataset.load("sample_invoice")
    if not document.pages:
        pytest.skip("no recorded OCR output — run: python -m app.eval --record")
    fields = ocr_service.extract_invoice_fields(document.full_text, pages=document.pages)
    actual = dataclasses.asdict(fields)
    actual["line_item_count"] = len(fields.line_items)
    return document, fields, score_document(document.name, document.expected, actual)


def test_extraction_meets_the_quality_floor(scored) -> None:
    _, _, score = scored
    assert score.macro_f1 >= MIN_MACRO_F1, "\n" + format_report(score)


def test_every_critical_field_is_exact(scored) -> None:
    """A good average must not hide a missing invoice number or total."""
    document, _, _ = scored
    fields = {s.field: s for s in scored[2].fields}
    for name in CRITICAL_FIELDS:
        assert name in fields, f"{name} is not covered by the golden file"
        assert fields[name].exact, f"{name}: expected {fields[name].expected!r}, got {fields[name].actual!r}"


def test_redacted_gstins_are_not_invented(scored) -> None:
    """Every GSTIN on the reference document is blacked out.

    Returning one would mean the extractor assembled a checksum-valid GSTIN
    from OCR fragments ('GSTIN:2', '00', 'ZS'), which would put a wrong tax
    identity on a filed invoice.
    """
    _, fields, _ = scored
    assert fields.gstins == []


def test_the_item_row_is_recovered_and_flagged(scored) -> None:
    """The document's one item row must survive, warning and all.

    Regression guard for three bugs found on this exact document: the
    description drifting into the serial-number column, ``amount`` binding to
    'Total' instead of 'Taxable Value', and the 'Line Total:' row being read
    as a second item.
    """
    _, fields, _ = scored
    assert len(fields.line_items) == 1

    row = fields.line_items[0]
    assert row.description == "item15"
    assert row.hsn_code == "9401"
    assert row.unit_price == 19.0
    assert row.amount == 6400.0  # Taxable Value (AssAmt), not the 1,000.00 'Total'
    # 0.00 x 19.00 cannot reach 6,400.00 — the document itself is inconsistent,
    # and the row has to say so rather than quietly pre-fill an invoice.
    assert row.warnings


def test_scoring_rewards_returning_nothing_when_nothing_is_expected() -> None:
    """An empty expectation is a real one, not a blank to be skipped."""
    assert score_field("gstins", [], []).f1 == 1.0
    assert score_field("gstins", [], ["27AAPFU0939F1ZV"]).f1 == 0.0
    assert score_field("gstins", ["27AAPFU0939F1ZV"], []).f1 == 0.0


def test_scoring_penalises_both_misses_and_inventions() -> None:
    """Recall alone would reward dumping the page; precision alone, silence."""
    half_right = score_field("hsn_codes", ["9401", "998314"], ["9401", "1234"])
    assert half_right.precision == 0.5
    assert half_right.recall == 0.5
    assert not half_right.exact

    numeric = score_field("total_amount", 10000.0, 10000.004)  # within tolerance
    assert numeric.exact
