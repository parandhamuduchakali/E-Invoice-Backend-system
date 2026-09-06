"""Field-level scoring for the invoice extractor.

Why this exists
---------------
The pipeline turns a scanned page into the values that pre-fill a GST invoice.
Every knob on it — ``OCR_MODEL_PROFILE``, ``OCR_DPI``, deskew, denoise,
binarize, the regexes in ``ocr_service`` — changes those values, and until
there is a number attached, "did that help?" is a matter of opinion.  A run of
this module answers it in one figure.

What is measured
----------------
Two kinds of field, scored differently:

* **Set fields** (``gstins``, ``hsn_codes``, ``dates``, ``invoice_numbers`` …)
  are compared as sets, giving precision, recall and F1.  Recall alone would
  reward an extractor that returns every string on the page; precision alone
  would reward one that returns nothing.
* **Scalar fields** (``total_amount``, ``irn``, ``currency`` …) are exact
  match, which for a scalar makes precision, recall and F1 all 0.0 or 1.0.

An expected value of ``[]`` or ``None`` is a real expectation, not a blank:
on the reference document the GSTINs are redacted, so returning none of them
scores 1.0 and inventing one scores 0.0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

# Fields compared as sets rather than by equality.
SET_FIELDS = frozenset({
    "gstins", "invalid_gstins", "invoice_numbers", "dates", "hsn_codes",
    "gst_rates", "state_codes",
})

# How close two numbers must be to count as the same value.
_NUMERIC_TOLERANCE = 0.01


@dataclass
class FieldScore:
    """Precision / recall / F1 for one field of one document.

    Attributes:
        field: Field name as it appears on ``ExtractedInvoiceFields``.
        expected: Ground-truth value.
        actual: What the pipeline produced.
        true_positives: Correct values returned.
        false_positives: Values returned that are not in the ground truth.
        false_negatives: Ground-truth values the pipeline missed.
    """

    field: str
    expected: Any
    actual: Any
    true_positives: int
    false_positives: int
    false_negatives: int

    @property
    def precision(self) -> float:
        returned = self.true_positives + self.false_positives
        # Returning nothing when nothing was expected is perfect, not undefined.
        return 1.0 if returned == 0 else self.true_positives / returned

    @property
    def recall(self) -> float:
        wanted = self.true_positives + self.false_negatives
        return 1.0 if wanted == 0 else self.true_positives / wanted

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 0.0 if p + r == 0 else 2 * p * r / (p + r)

    @property
    def exact(self) -> bool:
        """True when the field came out exactly right."""
        return self.false_positives == 0 and self.false_negatives == 0


@dataclass
class DocumentScore:
    """Every field score for one document, plus the aggregates."""

    document: str
    fields: list[FieldScore] = field(default_factory=list)

    @property
    def macro_f1(self) -> float:
        """Mean F1 across fields — every field counts the same.

        Macro rather than micro on purpose: a document has one IRN and can have
        a dozen HSN codes, and micro-averaging would let the long list drown out
        a field the invoice cannot be filed without.
        """
        return sum(s.f1 for s in self.fields) / len(self.fields) if self.fields else 0.0

    @property
    def exact_match_rate(self) -> float:
        """Share of fields that came out exactly right."""
        return sum(1 for s in self.fields if s.exact) / len(self.fields) if self.fields else 0.0

    @property
    def failures(self) -> list[FieldScore]:
        return [s for s in self.fields if not s.exact]


def _normalise(value: Any) -> Any:
    """Canonical form for comparison: case-folded strings, rounded numbers."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return round(float(value), 2)
    if isinstance(value, str):
        return value.strip().casefold()
    return value


def _as_set(value: Any) -> set[Any]:
    if value is None:
        return set()
    if isinstance(value, list | tuple | set):
        return {_normalise(v) for v in value}
    return {_normalise(value)}


def _scalars_match(expected: Any, actual: Any) -> bool:
    if isinstance(expected, int | float) and isinstance(actual, int | float) and not isinstance(expected, bool):
        return math.isclose(float(expected), float(actual), abs_tol=_NUMERIC_TOLERANCE)
    return _normalise(expected) == _normalise(actual)


def score_field(name: str, expected: Any, actual: Any) -> FieldScore:
    """Scores one field against its ground truth."""
    if name in SET_FIELDS:
        want, got = _as_set(expected), _as_set(actual)
        return FieldScore(
            field=name, expected=expected, actual=actual,
            true_positives=len(want & got),
            false_positives=len(got - want),
            false_negatives=len(want - got),
        )

    # Scalar: right or wrong. "Expected nothing and got nothing" is right.
    if expected is None and actual is None:
        return FieldScore(name, expected, actual, 0, 0, 0)
    if _scalars_match(expected, actual):
        return FieldScore(name, expected, actual, 1, 0, 0)
    return FieldScore(
        name, expected, actual,
        true_positives=0,
        false_positives=1 if actual is not None else 0,
        false_negatives=1 if expected is not None else 0,
    )


def score_document(document: str, expected: dict[str, Any], actual: dict[str, Any]) -> DocumentScore:
    """Scores every field named in ``expected`` against ``actual``.

    Only fields present in the golden file are scored, so a golden can grade
    the handful of values that matter without asserting on everything the
    extractor happens to return.

    Args:
        document: Name used in the report.
        expected: Ground-truth field values.
        actual: The pipeline's ``ExtractedInvoiceFields`` as a dict.

    Returns:
        A :class:`DocumentScore`.
    """
    return DocumentScore(
        document=document,
        fields=[score_field(name, want, actual.get(name)) for name, want in expected.items()],
    )


def format_report(score: DocumentScore) -> str:
    """Renders a score as a fixed-width table for a terminal or a CI log."""
    header = f"{'field':<22} {'P':>5} {'R':>5} {'F1':>5}  {'':<3} expected -> actual"
    lines = [f"Extraction quality — {score.document}", "", header, "-" * 96]
    for s in sorted(score.fields, key=lambda x: (x.exact, x.field)):
        mark = "ok " if s.exact else "MISS"
        detail = "" if s.exact else f"  {s.expected!r} -> {s.actual!r}"
        lines.append(
            f"{s.field:<22} {s.precision:>5.2f} {s.recall:>5.2f} {s.f1:>5.2f}  {mark:<3}{detail}"
        )
    lines += [
        "-" * 96,
        f"macro F1 {score.macro_f1:.3f}   exact-match {score.exact_match_rate:.1%}   "
        f"({len(score.fields) - len(score.failures)}/{len(score.fields)} fields exact)",
    ]
    return "\n".join(lines)
