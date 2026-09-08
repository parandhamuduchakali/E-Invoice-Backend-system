"""What kind of document is this?

Everything downstream of OCR assumes the upload is a tax invoice. A purchase
order, a delivery challan, a proforma, a receipt or an unrelated scan all fit
that assumption badly — and the extractor, doing its job, produces a
confident-looking invoice draft from whatever numbers it finds. Classifying
first lets the UI say "this is a purchase order" and stop, route credit and
debit notes to the CRN/DBN path, and flag anything it does not recognise.

Method
------
Weighted cue matching, deliberately simple and explainable. Each kind has
title cues (weighted highest when they appear at the top of the document,
where a title sits), body cues, and structural signals that only tax documents
carry — a GSTIN, HSN codes, tax totals. The winning kind, its margin over the
runner-up, and the cues that fired are all returned, so the reviewer can see
*why* and the number can be argued with.

Confidence is ordinal, not calibrated: it ranks a clean title match above a
body-cue guess, which is what a reviewer needs to decide where to look. A
document with no cues at all is ``OTHER`` at low confidence, never silently
an invoice.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass, field

from app.core import gst


class DocumentKind(str, enum.Enum):
    """The kinds an upload is sorted into."""

    TAX_INVOICE = "tax_invoice"
    CREDIT_NOTE = "credit_note"
    DEBIT_NOTE = "debit_note"
    BILL_OF_SUPPLY = "bill_of_supply"
    PROFORMA_INVOICE = "proforma_invoice"
    PURCHASE_ORDER = "purchase_order"
    DELIVERY_CHALLAN = "delivery_challan"
    RECEIPT = "receipt"
    EWAY_BILL = "eway_bill"
    OTHER = "other"


#: Kinds that can legitimately become an invoice record here, and the
#: ``DocDtls.Typ`` each maps to. Everything else is reviewed, not imported.
INVOICE_LIKE: dict[DocumentKind, str] = {
    DocumentKind.TAX_INVOICE: "INV",
    DocumentKind.BILL_OF_SUPPLY: "INV",
    DocumentKind.CREDIT_NOTE: "CRN",
    DocumentKind.DEBIT_NOTE: "DBN",
}

#: Kinds that print GST structure — GSTINs, HSN codes, tax totals — as a
#: matter of course. Structure lifts all of them equally, so it separates
#: "GST document" from "purchase order / challan / receipt" without choosing
#: between an invoice, a note and a proforma; the titles do that.
_TAX_STRUCTURED: tuple[DocumentKind, ...] = (
    DocumentKind.TAX_INVOICE,
    DocumentKind.CREDIT_NOTE,
    DocumentKind.DEBIT_NOTE,
    DocumentKind.BILL_OF_SUPPLY,
    DocumentKind.PROFORMA_INVOICE,
)

KIND_LABELS: dict[DocumentKind, str] = {
    DocumentKind.TAX_INVOICE: "Tax invoice",
    DocumentKind.CREDIT_NOTE: "Credit note",
    DocumentKind.DEBIT_NOTE: "Debit note",
    DocumentKind.BILL_OF_SUPPLY: "Bill of supply",
    DocumentKind.PROFORMA_INVOICE: "Proforma invoice",
    DocumentKind.PURCHASE_ORDER: "Purchase order",
    DocumentKind.DELIVERY_CHALLAN: "Delivery challan",
    DocumentKind.RECEIPT: "Payment receipt",
    DocumentKind.EWAY_BILL: "E-way bill",
    DocumentKind.OTHER: "Unrecognised document",
}


@dataclass(slots=True)
class Classification:
    """The verdict and the reasons for it.

    Attributes:
        kind: The winning kind.
        label: Human-readable name for it.
        confidence: 0-1, ordinal. A title match with a clear margin sits near
            the top; a body-cue guess in the middle; no cues at all at the
            bottom.
        invoice_like: Whether an invoice record can be created from this.
        document_type: ``INV`` / ``CRN`` / ``DBN`` when invoice-like, else None.
        evidence: The cues that fired, most influential first.
        runner_up: The second-placed kind, when the decision was close enough
            to be worth showing.
    """

    kind: DocumentKind
    label: str
    confidence: float
    invoice_like: bool
    document_type: str | None
    evidence: list[str] = field(default_factory=list)
    runner_up: DocumentKind | None = None
    #: The words a decisive title matched ("TAX INVOICE"), or None when the kind
    #: was decided by weaker cues. Not part of the API response: it exists so
    #: the extractor can fill ``document_type_label`` with a real printed title
    #: rather than, say, the "Bill" of a "Bill To:" heading.
    title_text: str | None = None


# -- cues -------------------------------------------------------------------
#
# (pattern, weight). Title cues are matched against the top of the document
# and, at a discount, against the whole text; body cues against the whole
# text. Weights are relative — what matters is which kind accumulates most.
# A weight of ``_DECISIVE`` or more is a title that settles the matter on
# its own ("TAX INVOICE"); lesser title cues are words that appear on other
# kinds too ("Invoice" on a proforma, "Bill" on an e-way bill).

_Cues = list[tuple[str, float]]
_DECISIVE = 9.0

#: Follows a title cue that must not be a *reference* to another document.
#: A tax invoice routinely prints "E-Way Bill No", "P.O. No", "Delivery Challan
#: No" and "Against Proforma Invoice No" in its own header; without this the
#: reference reads as this document's title and outranks the real one.
_REF = r"(?!\s*\.?\s*(?:(?:no|nos|number|num|dated?)\b|#))"

TITLE_CUES: dict[DocumentKind, _Cues] = {
    DocumentKind.CREDIT_NOTE: [(r"\bcredit\s*note\b" + _REF, 10), (r"\bcr\.?\s*note\b", 6)],
    DocumentKind.DEBIT_NOTE: [(r"\bdebit\s*note\b" + _REF, 10), (r"\bdr\.?\s*note\b", 6)],
    DocumentKind.PROFORMA_INVOICE: [
        # The optional "invoice" is part of the phrase, so "Against Proforma
        # Invoice No: PI-12" on a real tax invoice reads as the reference it is.
        # Possessive (``?+``): without it the engine gives the word back and
        # matches the bare "Proforma", which the guard then lets through.
        (r"\bpro\s*-?\s*forma\b(?:\s*invoice)?+" + _REF, 10),
        (r"\bquotation\b", 6),
        (r"\bestimate\b", 5),
    ],
    DocumentKind.BILL_OF_SUPPLY: [(r"\bbill\s*of\s*supply\b" + _REF, 10)],
    DocumentKind.PURCHASE_ORDER: [
        (r"\bpurchase\s*order\b" + _REF, 10),
        (r"^\s*p\.?o\.?\s*$", 7),
        (r"\bwork\s*order\b", 7),
    ],
    DocumentKind.DELIVERY_CHALLAN: [
        (r"\bdelivery\s*challan\b" + _REF, 10),
        (r"\bchallan\b" + _REF, 6),
        (r"\bdelivery\s*note\b", 7),
        (r"\bpacking\s*(?:list|slip)\b", 6),
    ],
    DocumentKind.RECEIPT: [
        (r"\bpayment\s*receipt\b", 10),
        (r"\breceipt\s*voucher\b", 8),
        (r"\bcash\s*receipt\b", 8),
        (r"\bmoney\s*receipt\b", 8),
    ],
    DocumentKind.EWAY_BILL: [(r"\be-?\s*way\s*bill\b" + _REF, 10)],
    # "Tax invoice" is decisive; a bare "invoice" is common on notes and
    # proformas too, so it weighs less than their own titles.
    DocumentKind.TAX_INVOICE: [
        (r"\btax\s*-?\s*invoice\b", 10),
        (r"\bgst\s*invoice\b", 9),
        (r"\binvoice\b", 4),
        (r"\bbill\b", 2),
    ],
}

BODY_CUES: dict[DocumentKind, _Cues] = {
    DocumentKind.CREDIT_NOTE: [
        (r"\bagainst\s*(?:tax\s*)?invoice\b", 3),
        (r"\boriginal\s*invoice\b", 3),
        (r"\breason\s*for\s*(?:credit|issue)\b", 3),
    ],
    DocumentKind.DEBIT_NOTE: [
        (r"\bagainst\s*(?:tax\s*)?invoice\b", 3),
        (r"\boriginal\s*invoice\b", 3),
        (r"\breason\s*for\s*(?:debit|issue)\b", 3),
    ],
    DocumentKind.PROFORMA_INVOICE: [
        (r"\bvalid(?:ity)?\s*(?:for|upto|until|till)\b", 3),
        (r"\badvance\s*payment\b", 2),
        (r"\bnot\s*a\s*tax\s*invoice\b", 6),
    ],
    DocumentKind.PURCHASE_ORDER: [
        (r"\bp\.?o\.?\s*(?:no|number|#)\b", 4),
        (r"\bdelivery\s*(?:date|schedule)\b", 2),
        (r"\bterms\s*of\s*delivery\b", 2),
        (r"\bplease\s*supply\b", 4),
        (r"\bvendor\s*code\b", 3),
    ],
    DocumentKind.DELIVERY_CHALLAN: [
        (r"\bchallan\s*(?:no|number)\b", 4),
        (r"\bvehicle\s*(?:no|number)\b", 2),
        (r"\bgoods\s*received\b", 3),
        (r"\breceived\s*in\s*good\s*condition\b", 4),
        (r"\bnot\s*for\s*sale\b", 4),
    ],
    DocumentKind.RECEIPT: [
        (r"\breceived\s*(?:with\s*thanks|from)\b", 5),
        (r"\bpaid\s*by\b", 2),
        (r"\bmode\s*of\s*payment\b", 3),
        (r"\bamount\s*received\b", 4),
    ],
    DocumentKind.EWAY_BILL: [
        (r"\bewb\s*(?:no|number)\b", 5),
        (r"\btransporter\s*id\b", 3),
        (r"\bvalid\s*(?:upto|until|till)\b", 3),
    ],
    DocumentKind.TAX_INVOICE: [
        (r"\bplace\s*of\s*supply\b", 2),
        (r"\breverse\s*charge\b", 2),
        (r"\birn\b", 3),
        (r"\back(?:nowledgement)?\s*no\b", 2),
        (r"\bhsn\b|\bsac\b", 2),
        (r"\b[cs]gst\b|\bigst\b", 2),
        (r"\btaxable\s*(?:value|amount)\b", 2),
    ],
}

#: A decisive title for the key kind means the value kind's *weak* title cues
#: are part of that title, not evidence of their own: "PROFORMA INVOICE" is a
#: proforma, "E-WAY BILL" is not a bill. The value kind is held below the key.
_TITLE_OVERRIDES: dict[DocumentKind, DocumentKind] = {
    DocumentKind.PROFORMA_INVOICE: DocumentKind.TAX_INVOICE,
    DocumentKind.EWAY_BILL: DocumentKind.TAX_INVOICE,
    DocumentKind.BILL_OF_SUPPLY: DocumentKind.TAX_INVOICE,
}

#: The top of a document, where its title lives. Cues here count in full.
_TITLE_REGION_LINES = 12
#: Whole-text title cues count for this fraction of their weight.
_TITLE_ELSEWHERE_FACTOR = 0.35
#: A win by less than this margin names the runner-up in the result.
_CLOSE_MARGIN = 3.0


@dataclass(slots=True)
class _Tally:
    """One kind's running score and what fed it.

    Attributes:
        score: Total weight.
        evidence: Human-readable cues, in the order they fired.
        title_hit: Any title cue matched in the title region.
        decisive_title: A title cue weighty enough to settle the kind on its own.
        title_text: The words that decisive title matched — the document's
            printed title, worth showing the reviewer. Weak cues are excluded:
            "Bill" from a "Bill To:" heading is not a title.
        weak_title_weight: Total weight of title cues below ``_DECISIVE`` —
            words this kind shares with others ("Invoice" on a proforma).
        cue_hit: A title or body cue fired. Structure alone never names a kind.
    """

    score: float = 0.0
    evidence: list[str] = field(default_factory=list)
    title_hit: bool = False
    decisive_title: bool = False
    title_text: str | None = None
    weak_title_weight: float = 0.0
    cue_hit: bool = False


def _matches(text: str, cues: _Cues) -> list[tuple[str, float]]:
    """Each cue's first match in ``text`` with its weight, in cue order."""
    found: list[tuple[str, float]] = []
    for pattern, weight in cues:
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if match:
            found.append((match.group(0).strip(), weight))
    return found


def _tally(kind: DocumentKind, title_region: str, whole: str) -> _Tally:
    tally = _Tally()
    title_cues = TITLE_CUES.get(kind, [])

    title_hits = _matches(title_region, title_cues)
    for text, weight in title_hits:
        tally.score += weight
        tally.evidence.append(f"title: {text}")
        tally.title_hit = True
        tally.cue_hit = True
        if weight >= _DECISIVE:
            tally.decisive_title = True
            tally.title_text = tally.title_text or text
        else:
            tally.weak_title_weight += weight

    # The same words elsewhere on the page still say something, just less.
    seen = {text.lower() for text, _ in title_hits}
    for text, weight in _matches(whole, title_cues):
        if text.lower() in seen:
            continue
        tally.score += weight * _TITLE_ELSEWHERE_FACTOR
        tally.evidence.append(f"mentions: {text}")

    for text, weight in _matches(whole, BODY_CUES.get(kind, [])):
        tally.score += weight
        tally.evidence.append(f"body: {text}")
        tally.cue_hit = True
    return tally


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def classify(
    text: str,
    *,
    gstins: int = 0,
    hsn_codes: int = 0,
    has_tax_totals: bool = False,
) -> Classification:
    """Sorts a document by the words on it and the structure it carries.

    Args:
        text: Full recognised text, one OCR line per line.
        gstins: Checksum-valid GSTINs found — a GST-document signal.
        hsn_codes: HSN/SAC codes found — a GST-document signal.
        has_tax_totals: Whether IGST/CGST/SGST or a taxable value was read.

    Returns:
        A :class:`Classification`. Never raises; an empty document is ``OTHER``.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    title_region = "\n".join(lines[:_TITLE_REGION_LINES])
    whole = "\n".join(lines)

    tallies = {
        kind: _tally(kind, title_region, whole)
        for kind in DocumentKind
        if kind is not DocumentKind.OTHER
    }

    # Structural signals. See _TAX_STRUCTURED for why they lift a whole group.
    structural: list[str] = []
    boost = 0.0
    if gstins:
        boost += 3 if gstins == 1 else 5
        structural.append(_plural(gstins, "GSTIN"))
    if hsn_codes:
        boost += 2
        structural.append(_plural(hsn_codes, "HSN/SAC code"))
    if has_tax_totals:
        boost += 3
        structural.append("tax totals")
    if boost:
        for kind in _TAX_STRUCTURED:
            tallies[kind].score += boost
            tallies[kind].evidence.append("structure: " + ", ".join(structural))

    # "PROFORMA INVOICE": the word "invoice" is part of the proforma's title, so
    # the tax invoice does not get to count it. Only that shared word is taken
    # back — clamping the whole score would throw away the structure and body
    # evidence too, and a tax invoice that merely mentions another document
    # would lose to it.
    for owner, shadowed in _TITLE_OVERRIDES.items():
        if not (tallies[owner].decisive_title and not tallies[shadowed].decisive_title):
            continue
        shared = tallies[shadowed].weak_title_weight
        if shared:
            tallies[shadowed].score -= shared
            tallies[shadowed].weak_title_weight = 0.0
            tallies[shadowed].title_hit = any(
                e.startswith("title: ") for e in tallies[shadowed].evidence[:0]
            )
            tallies[owner].evidence.append(
                f"the title reads {KIND_LABELS[owner].lower()}, so its wording is not "
                f"evidence of a {KIND_LABELS[shadowed].lower()}"
            )

    ranked = sorted(tallies.items(), key=lambda item: item[1].score, reverse=True)
    best_kind, best = ranked[0]
    second_kind, second = ranked[1]

    # Structure alone is not a verdict. The boost is applied identically to
    # every GST-document kind, so without a cue of its own the winner would be
    # decided by declaration order — a tax invoice would be announced as a
    # credit note, with "2 GSTINs, tax totals" as the only evidence.
    if best.score <= 0 or not best.cue_hit or (not best.title_hit and best.score < 4):
        return Classification(
            kind=DocumentKind.OTHER,
            label=KIND_LABELS[DocumentKind.OTHER],
            confidence=0.2 if best.score > 0 else 0.05,
            invoice_like=False,
            document_type=None,
            evidence=["no document title or tax structure recognised"],
        )

    margin = best.score - second.score
    # Ordinal confidence: a decisive title with a clear margin reads high; a
    # body-cue guess in the middle; a narrow win is marked down.
    confidence = 0.55
    if best.title_hit:
        confidence += 0.25
    confidence += min(margin, 10) / 10 * 0.2
    if margin < _CLOSE_MARGIN:
        confidence -= 0.15
    confidence = round(max(0.1, min(confidence, 0.98)), 2)

    return Classification(
        kind=best_kind,
        label=KIND_LABELS[best_kind],
        confidence=confidence,
        invoice_like=best_kind in INVOICE_LIKE,
        document_type=INVOICE_LIKE.get(best_kind),
        evidence=best.evidence,
        runner_up=second_kind if margin < _CLOSE_MARGIN and second.score > 0 else None,
        title_text=best.title_text,
    )


def gstin_count(text: str) -> int:
    """Checksum-valid GSTINs in the text, for the structural signal."""
    seen = set()
    for candidate in re.findall(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b", text.upper()):
        try:
            seen.add(gst.validate_gstin(candidate))
        except ValueError:
            continue
    return len(seen)
