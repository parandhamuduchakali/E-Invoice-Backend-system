"""Role-assigned extraction of the GST e-invoice field set.

:mod:`app.services.ocr_service` finds *what* is on the page — every GSTIN,
every date, every amount. This module answers the harder question: **whose**.
A GSTIN is worthless to an e-invoice until it is known to be the supplier's
rather than the buyer's or the consignee's, and getting that backwards puts a
wrong tax identity on a filed document.

How the role is decided
-----------------------
Invoices are laid out in blocks under headings — "Bill To", "Ship To",
"Dispatch From" — and on a GST invoice those blocks usually sit **side by
side**, so reading order alone is not enough: "Details of Customer (Bill to)"
and "Details of Consignee (Ship to)" are on the same line. When box positions
are available every value is therefore assigned to the heading whose *column
band* it falls under; without them the extractor falls back to reading order.

Everything else follows from the block: within the recipient's block the GSTIN
is the recipient's, the six-digit number is their pincode, the first
substantial line is their legal name.

What it does not do
-------------------
It does not guess. A field with no evidence comes back ``None`` rather than
being filled from the nearest plausible value, because a confidently wrong
supplier address is worse for the person reviewing it than an empty one — an
empty field is visibly missing, a wrong one is not.

Label vocabulary is treated as open. Every field carries a list of aliases and
they are matched after normalising case, punctuation and spacing, so "Inv. No.",
"INVOICE NO", "Invoice #" and "Bill Number" are one label. The lists here are
what has been seen, not a claim about what exists.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from app.core import gst

if TYPE_CHECKING:  # pragma: no cover - import cycle at runtime, types only
    from app.services.ocr_service import OcrPage

logger = logging.getLogger(__name__)


# -- the four parties a document can name ----------------------------------


@dataclass(slots=True)
class PartyDetails:
    """One party on the invoice, with whatever the document said about it.

    Attributes:
        legal_name: Registered name as printed.
        trade_name: Trading name where the document prints one separately.
        gstin: Checksum-valid GSTIN, or None.
        address: Address lines joined with ", ".
        place: City / town / village.
        state: State name as printed.
        state_code: Two-digit GST state code, derived from the GSTIN when the
            document does not print one.
        pincode: Six-digit postal code.
    """

    legal_name: str | None = None
    trade_name: str | None = None
    gstin: str | None = None
    address: str | None = None
    place: str | None = None
    state: str | None = None
    state_code: str | None = None
    pincode: str | None = None

    def is_empty(self) -> bool:
        """True when the document said nothing about this party."""
        return not any(
            (self.legal_name, self.trade_name, self.gstin, self.address, self.place, self.pincode)
        )


@dataclass(slots=True)
class DocumentDetails:
    """The document's own identity and the transaction it describes.

    Attributes:
        document_type: ``INV`` / ``CRN`` / ``DBN`` where determinable.
        document_type_label: The words the document used ("Tax Invoice").
        document_number: The supplier's own document number.
        document_date: Issue date, ``YYYY-MM-DD``.
        preceding_invoice_number: Original document a note amends.
        preceding_invoice_date: That document's date, ``YYYY-MM-DD``.
        irn: 64-hex Invoice Reference Number.
        ack_no: IRP acknowledgement number.
        ack_date: IRP acknowledgement timestamp, as printed.
        supply_type: ``B2B`` / ``B2C`` / ``SEZWP`` / ``EXPWP`` …
        is_service: True when the document says the supply is a service.
        place_of_supply: Place of supply as printed.
        place_of_supply_code: Two-digit state code for it.
        reverse_charge: True/False when a reverse-charge label carries Yes/No.
        currency: Currency code where printed.
    """

    document_type: str | None = None
    document_type_label: str | None = None
    document_number: str | None = None
    document_date: str | None = None
    preceding_invoice_number: str | None = None
    preceding_invoice_date: str | None = None
    irn: str | None = None
    ack_no: str | None = None
    ack_date: str | None = None
    supply_type: str | None = None
    is_service: bool | None = None
    place_of_supply: str | None = None
    place_of_supply_code: str | None = None
    reverse_charge: bool | None = None
    currency: str | None = None


@dataclass(slots=True)
class TaxTotals:
    """Document-level money, as printed.

    Attributes:
        assessable_value: Total taxable value before GST.
        igst_value: Total IGST.
        cgst_value: Total CGST.
        sgst_value: Total SGST / UTGST.
        total_invoice_value: Final payable including tax.
        round_off: Rounding adjustment where printed.
    """

    assessable_value: float | None = None
    igst_value: float | None = None
    cgst_value: float | None = None
    sgst_value: float | None = None
    total_invoice_value: float | None = None
    round_off: float | None = None


@dataclass(slots=True)
class StructuredInvoice:
    """The e-invoice field set, with every value attributed to its role.

    Attributes:
        document: The document's identity and transaction type.
        supplier: The issuing party.
        recipient: The billed party ("Bill To").
        shipping: The consignee ("Ship To"), when different from the recipient.
        dispatch: The dispatch location, when different from the supplier.
        totals: Document-level money.
        warnings: Cross-field checks that did not hold — a GSTIN whose state
            prefix contradicts the printed state code, tax that does not add up
            to the total. Present so a reviewer looks, not so the value is
            discarded.
        evidence: One :class:`FieldEvidence` per field that was filled, saying
            which label matched, how it was found and how far to trust it.
    """

    document: DocumentDetails = field(default_factory=DocumentDetails)
    supplier: PartyDetails = field(default_factory=PartyDetails)
    recipient: PartyDetails = field(default_factory=PartyDetails)
    shipping: PartyDetails = field(default_factory=PartyDetails)
    dispatch: PartyDetails = field(default_factory=PartyDetails)
    totals: TaxTotals = field(default_factory=TaxTotals)
    warnings: list[str] = field(default_factory=list)
    evidence: list[FieldEvidence] = field(default_factory=list)


# -- label vocabulary -------------------------------------------------------
#
# Open lists, matched after normalisation, so punctuation and spacing do not
# matter. Ordered most specific first wherever two could both match.

SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    # "Bill to" wins over a bare "customer" because a document that prints both
    # means the first one.
    "recipient": (
        r"bill(?:ed)?\s*to", r"details?\s*of\s*(?:customer|buyer|recipient)", r"buyer",
        r"recipient", r"customer\s*(?:details?|name)?", r"invoice\s*to", r"sold\s*to",
        r"party\s*(?:details?|name)", r"bill\s*to\s*party",
    ),
    "shipping": (
        r"ship(?:ped|ping)?\s*to", r"details?\s*of\s*consignee", r"consignee",
        r"deliver(?:y|ed)?\s*(?:to|address)", r"delivery\s*location",
    ),
    # "warehouse" and "godown" are anchored: they are heading words only when
    # they *are* the heading. "Bharat Traders Warehouse" is a consignee's name.
    "dispatch": (
        r"dispatch(?:ed)?\s*(?:from|address|details)", r"ship(?:ped)?\s*from",
        r"from\s*location", r"^warehouse$", r"^godown$", r"warehouse\s*address",
        r"pick\s*up\s*(?:from|location)",
    ),
    # Never a bare "supply": "Place of Supply" is a field on every GST invoice
    # and is not a heading introducing the supplier's address block.
    "supplier": (
        r"sold\s*by", r"supplier", r"details?\s*of\s*supplier", r"supply\s*from",
        r"seller", r"vendor", r"bill(?:ed)?\s*from", r"issued\s*by",
    ),
}

DOCUMENT_NUMBER_ALIASES = (
    r"(?:tax\s*)?invoice\s*(?:serial\s*)?(?:no|number|#|num)",
    r"(?:credit|debit)\s*note\s*(?:no|number|#)",
    r"inv\s*(?:no|number|#)", r"bill\s*(?:no|number|#)",
    r"doc(?:ument)?\s*(?:no|number|#)", r"voucher\s*(?:no|number)",
    r"challan\s*(?:no|number)",
)

DOCUMENT_DATE_ALIASES = (
    r"(?:tax\s*)?invoice\s*date", r"inv\s*date", r"date\s*of\s*(?:invoice|issue|supply)",
    r"doc(?:ument)?\s*date", r"bill\s*date", r"(?:credit|debit)\s*note\s*date", r"^date$",
)

PRECEDING_NUMBER_ALIASES = (
    r"orig(?:inal)?\s*(?:tax\s*)?inv(?:oice)?\s*(?:no|number|#)?",
    r"against\s*(?:invoice|inv|bill)\s*(?:no|number|#)?",
    r"ref(?:erence)?\s*invoice\s*(?:no|number|#)?",
    r"prev(?:ious)?\s*invoice\s*(?:no|number|#)?",
    r"revised\s*invoice\s*(?:no|number|#)?",
    r"preceding\s*(?:doc(?:ument)?|invoice)\s*(?:no|number|#)?",
)

PRECEDING_DATE_ALIASES = (
    r"orig(?:inal)?\s*(?:tax\s*)?inv(?:oice)?\s*date",
    r"against\s*(?:invoice|bill)\s*date", r"ref(?:erence)?\s*invoice\s*date",
    r"prev(?:ious)?\s*invoice\s*date", r"preceding\s*(?:doc(?:ument)?|invoice)\s*date",
)

GSTIN_ALIASES = (
    r"gstin\s*(?:/\s*uin)?", r"gst\s*(?:reg(?:istration)?\s*)?(?:no|number|id)",
    r"gst\s*in", r"tax\s*id",
)
PINCODE_ALIASES = (r"pin\s*(?:code)?", r"postal\s*code", r"zip\s*(?:code)?")
STATE_CODE_ALIASES = (r"state\s*code", r"st\s*cd", r"state\s*/\s*code")
STATE_ALIASES = (r"^state$", r"state\s*name")
PLACE_ALIASES = (r"^place$", r"^city$", r"town", r"village", r"location")
PLACE_OF_SUPPLY_ALIASES = (
    r"place\s*of\s*supply", r"^pos$", r"state\s*of\s*supply", r"supply\s*state",
)
LEGAL_NAME_ALIASES = (r"legal\s*name", r"^name$", r"trade\s*name", r"business\s*name")
ADDRESS_ALIASES = (r"^address$", r"addr", r"reg(?:istered)?\s*(?:office|address)")

IRN_ALIASES = (r"^irn$", r"invoice\s*reference\s*(?:no|number)", r"irn\s*(?:no|number)")
ACK_NO_ALIASES = (r"ack(?:nowledgement)?\s*(?:no|number)", r"^ack\s*no$")
ACK_DATE_ALIASES = (r"ack(?:nowledgement)?\s*date", r"^ack\s*date$")

SUPPLY_TYPE_ALIASES = (r"suppl(?:y)?\s*type", r"nature\s*of\s*supply", r"transaction\s*type", r"category\s*of\s*supply")
SERVICE_ALIASES = (r"is\s*service", r"^service$", r"^srv$", r"service\s*indicator", r"goods\s*/\s*service")
REVERSE_CHARGE_ALIASES = (r"reverse\s*charge", r"tax\s*(?:is\s*)?payable\s*on\s*reverse", r"^rcm$")
CURRENCY_ALIASES = (r"^currency$", r"curr(?:ency)?\s*code")

TOTAL_ALIASES = (
    r"total\s*invoice\s*value", r"grand\s*total", r"invoice\s*total", r"net\s*payable",
    r"amount\s*payable", r"total\s*amount\s*(?:payable|due)?", r"total\s*value",
    r"balance\s*due",
)
ASSESSABLE_ALIASES = (
    r"total\s*(?:assessable|taxable)\s*(?:value|amount)", r"(?:assessable|taxable)\s*(?:value|amount)",
    r"net\s*taxable", r"sub\s*-?\s*total", r"taxable\s*amt",
)
IGST_ALIASES = (r"(?:total\s*)?igst\s*(?:value|amount|amt)?", r"integrated\s*(?:gst|tax)")
CGST_ALIASES = (r"(?:total\s*)?cgst\s*(?:value|amount|amt)?", r"central\s*(?:gst|tax)")
SGST_ALIASES = (r"(?:total\s*)?(?:sgst|utgst)\s*(?:value|amount|amt)?", r"state\s*(?:gst|tax)")
ROUND_OFF_ALIASES = (r"round(?:ing)?\s*off", r"round(?:ed)?\s*")

DOCUMENT_TYPE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("CRN", r"credit\s*note"),
    ("DBN", r"debit\s*note"),
    ("INV", r"tax\s*invoice|^invoice$|bill\s*of\s*supply|^invoice\b"),
)

SUPPLY_TYPE_CODES = ("SEZWOP", "SEZWP", "EXPWOP", "EXPWP", "DEXP", "B2B", "B2C")

_PINCODE_RE = re.compile(r"\b([1-9][0-9]{5})\b")
#: A run of hex long enough to be part of an IRN rather than a house number.
_HEX_RUN_RE = re.compile(r"^[0-9a-f]{20,}$", re.IGNORECASE)
_NUMBER_RE = re.compile(r"-?[\d,]*\d(?:\.\d+)?")
_YES_RE = re.compile(r"\b(y|yes|true)\b", re.IGNORECASE)
_NO_RE = re.compile(r"\b(n|no|false)\b", re.IGNORECASE)


def normalise_label(text: str) -> str:
    """Case, punctuation and spacing folded away, so aliases can be short.

    ``"Inv. No.:"``, ``"INVOICE NO"`` and ``"Invoice  #"`` all normalise to
    something the same alias matches, which is what lets the vocabulary stay
    readable instead of turning into one unmaintainable regex per field.
    """
    lowered = text.lower().replace("&", " and ")
    stripped = re.sub(r"[^a-z0-9#/%]+", " ", lowered)
    return re.sub(r"\s+", " ", stripped).strip()


def matches_any(text: str, aliases: tuple[str, ...]) -> bool:
    """True when the normalised text matches one of the aliases."""
    label = normalise_label(text)
    if not label:
        return False
    return any(re.search(alias, label) for alias in aliases)


# -- section detection ------------------------------------------------------


@dataclass(slots=True)
class _Fragment:
    """A piece of text with enough position to place it under a heading."""

    text: str
    x0: float = 0.0
    x1: float = 0.0
    y: float = 0.0
    #: Reading-order index, the fallback when there are no boxes.
    order: int = 0


@dataclass(slots=True)
class _Section:
    """A party heading and the fragments that fall under it."""

    role: str
    x0: float
    x1: float
    y: float
    order: int
    fragments: list[_Fragment] = field(default_factory=list)

    def text(self) -> str:
        return "\n".join(f.text for f in self.fragments)


def _classify_heading(text: str) -> str | None:
    """The party role a line introduces, or None when it introduces nothing.

    Headings are short. A sentence that happens to contain "customer" is prose,
    not a block heading, and treating it as one would drag the whole rest of the
    document into the wrong party.
    """
    label = normalise_label(text)
    if not label or len(label) > 60:
        return None
    for role, aliases in SECTION_ALIASES.items():
        if any(re.search(alias, label) for alias in aliases):
            return role
    return None


def _fragments_from_pages(pages: list[OcrPage]) -> list[_Fragment]:
    """Every recognised line, with the geometry needed to place it."""
    fragments: list[_Fragment] = []
    order = 0
    for page in pages:
        for line in page.lines:
            text = (line.text or "").strip()
            if not text:
                continue
            xs = [point[0] for point in line.box] if line.box else [0.0]
            ys = [point[1] for point in line.box] if line.box else [float(order)]
            fragments.append(
                _Fragment(text=text, x0=min(xs), x1=max(xs), y=min(ys), order=order)
            )
            order += 1
    # Reading order: down the page, then across. OCR returns boxes unsorted.
    fragments.sort(key=lambda f: (round(f.y, 1), f.x0))
    for index, fragment in enumerate(fragments):
        fragment.order = index
    return fragments


def _fragments_from_text(text: str) -> list[_Fragment]:
    """Fallback when there are no boxes: reading order only."""
    return [
        _Fragment(text=line.strip(), order=index)
        for index, line in enumerate(text.splitlines())
        if line.strip()
    ]


def _overlaps(a0: float, a1: float, b0: float, b1: float) -> float:
    """Width shared by two horizontal spans."""
    return max(0.0, min(a1, b1) - max(a0, b0))


def split_into_sections(
    fragments: list[_Fragment], *, positioned: bool, floor_y: float | None = None,
    max_fragments: int = 14,
) -> dict[str, _Section]:
    """Groups fragments under the party heading each belongs to.

    With positions, a fragment belongs to the nearest heading **above it in its
    own column band** — which is what makes side-by-side "Bill To" and "Ship To"
    blocks separable at all. Without positions the nearest preceding heading in
    reading order is used, which is right for stacked layouts and wrong for
    side-by-side ones; that is the cost of having no geometry.

    Anything before the first heading is the supplier's: an invoice's own
    letterhead is not labelled "supplier", it is simply at the top.

    Args:
        fragments: The document, in reading order.
        positioned: Whether the fragments carry usable box positions.
        floor_y: Nothing at or below this line belongs to a party block. Pass
            the top of the item table: the columns underneath it are the
            invoice's goods, not the consignee's address.
        max_fragments: A party block is a name and an address, not a page.
    """
    headings: list[_Section] = []
    for fragment in fragments:
        role = _classify_heading(fragment.text)
        if role is not None:
            headings.append(
                _Section(role=role, x0=fragment.x0, x1=fragment.x1, y=fragment.y, order=fragment.order)
            )

    sections: dict[str, _Section] = {}
    preamble = _Section(role="supplier", x0=0.0, x1=0.0, y=0.0, order=-1)

    for fragment in fragments:
        if _classify_heading(fragment.text) is not None:
            continue
        if floor_y is not None and fragment.y >= floor_y:
            continue

        owner: _Section | None = None
        if positioned:
            # The nearest heading above this fragment whose column band it sits
            # under. A heading box is often narrower than its block, so a
            # generous overlap test is used and ties are broken by distance.
            candidates = [
                h
                for h in headings
                if h.y <= fragment.y
                and _overlaps(h.x0, h.x1 + (h.x1 - h.x0), fragment.x0, fragment.x1) > 0
            ]
            owner = max(candidates, key=lambda h: h.y) if candidates else None
        else:
            earlier = [h for h in headings if h.order < fragment.order]
            owner = earlier[-1] if earlier else None

        target = owner or preamble
        if target is preamble:
            preamble.fragments.append(fragment)
            continue
        section = sections.setdefault(
            target.role, _Section(role=target.role, x0=target.x0, x1=target.x1, y=target.y, order=target.order)
        )
        if len(section.fragments) < max_fragments:
            section.fragments.append(fragment)

    # The letterhead is the supplier only when no explicit supplier block said
    # otherwise; "Sold By" beats "whatever was at the top".
    if "supplier" not in sections and preamble.fragments:
        sections["supplier"] = preamble
    return sections


# -- evidence ---------------------------------------------------------------

#: How a value was found. Recorded per field so a reviewer can tell a value
#: read straight off a label from one inferred out of the layout.
METHOD_LABEL = "label"          # a label alias matched and the value sat with it
METHOD_LAYOUT = "layout"        # the label was elsewhere; position tied them together
METHOD_PATTERN = "pattern"      # the value's own structure identified it (GSTIN, IRN, PIN)
METHOD_FUZZY = "fuzzy"          # the label only approximately matched an alias
METHOD_DERIVED = "derived"      # computed from another field (state code from a GSTIN)
METHOD_CONTEXT = "context"      # position in the document implied it (letterhead = supplier)


@dataclass(slots=True)
class FieldEvidence:
    """Why a field holds the value it does.

    Attributes:
        field_name: Canonical name, e.g. ``supplier_gstin``.
        value: The value as extracted.
        matched_label: The document text that identified it, where a label did.
        method: One of the ``METHOD_*`` constants.
        confidence: 0-1. These are ordinal, not calibrated probabilities: they
            rank "read off an explicit label" above "inferred from position"
            above "guessed from a fuzzy label match", which is what a reviewer
            needs to decide where to look first. Do not treat 0.8 as "right 4
            times in 5".
        section: Which block it came from — ``supplier``, ``recipient``,
            ``shipping``, ``dispatch`` or ``document``.
    """

    field_name: str
    value: Any
    matched_label: str | None = None
    method: str = METHOD_LABEL
    confidence: float = 0.5
    section: str = "document"


_METHOD_CONFIDENCE = {
    METHOD_LABEL: 0.95,
    METHOD_PATTERN: 0.9,
    METHOD_LAYOUT: 0.8,
    METHOD_DERIVED: 0.75,
    METHOD_CONTEXT: 0.6,
    METHOD_FUZZY: 0.55,
}

# Two fragments are on the same visual line when their tops are within this
# fraction of the page height. OCR baselines wobble; a strict equality test
# would split every "Label:    value" pair.
_SAME_LINE_TOLERANCE = 12.0
_FUZZY_THRESHOLD = 0.82

#: Every label alias in this module, for deciding whether a candidate *value*
#: is really the next label along.
_ALL_LABEL_ALIASES: tuple[str, ...] = (
    DOCUMENT_NUMBER_ALIASES + DOCUMENT_DATE_ALIASES + PRECEDING_NUMBER_ALIASES
    + PRECEDING_DATE_ALIASES + GSTIN_ALIASES + PINCODE_ALIASES + STATE_CODE_ALIASES
    + STATE_ALIASES + PLACE_ALIASES + PLACE_OF_SUPPLY_ALIASES + LEGAL_NAME_ALIASES
    + ADDRESS_ALIASES + IRN_ALIASES + ACK_NO_ALIASES + ACK_DATE_ALIASES
    + SUPPLY_TYPE_ALIASES + SERVICE_ALIASES + REVERSE_CHARGE_ALIASES + CURRENCY_ALIASES
    + TOTAL_ALIASES + ASSESSABLE_ALIASES + IGST_ALIASES + CGST_ALIASES + SGST_ALIASES
)


def is_label_only(text: str) -> bool:
    """Whether a fragment is a label waiting for a value rather than a value.

    A block of "Name:" / "Address:" / "State:" stacked above their values is a
    common layout, and without this check each label is read as the one above
    it's value.
    """
    stripped = text.strip()
    if not stripped:
        return True
    if stripped.endswith((":", "：")):
        return True
    return matches_any(stripped, _ALL_LABEL_ALIASES) or _classify_heading(stripped) is not None


def _split_label_value(text: str) -> tuple[str, str] | None:
    """Splits ``"Invoice No: INV-1"`` into its label and value.

    Accepts the separators invoices actually use — colon, en/em dash, a run of
    two or more spaces — because a single space is just as likely to be part of
    the label ("Invoice Serial Number").
    """
    for pattern in (r"^(.{2,60}?)\s*[:：]\s*(.+)$", r"^(.{2,60}?)\s*[–—-]\s+(.+)$", r"^(.{2,60}?)\s{2,}(.+)$"):
        match = re.match(pattern, text.strip())
        if match:
            label, value = match.group(1).strip(), match.group(2).strip()
            if label and value:
                return label, value
    return None


def _fuzzy_matches(label: str, aliases: tuple[str, ...]) -> bool:
    """Whether a label is a near-miss for an alias.

    OCR turns "Invoice" into "lnvoice" and drops characters; a label that is
    almost an alias is more likely a misread than a different field. Compared
    on the alias's literal words, since a regex is not a string.
    """
    from difflib import SequenceMatcher

    normalised = normalise_label(label)
    if not normalised:
        return False
    for alias in aliases:
        for literal in alias_literals(alias):
            if SequenceMatcher(None, normalised, literal).ratio() >= _FUZZY_THRESHOLD:
                return True
    return False


def alias_literals(alias: str) -> list[str]:
    r"""The readable phrases an alias regex stands for.

    Fuzzy matching needs words to compare against, and a regex is not words.
    ``r"(?:tax\s*)?invoice\s*(?:no|number|#)"`` yields "tax invoice no",
    "invoice number" and so on — enough for an edit-distance comparison to see
    that "lnvoice Nurnber" is a misread of one of them.
    """
    expanded = [alias]
    # Expand optional and alternation groups into their branches.
    for _ in range(4):
        grown: list[str] = []
        for pattern in expanded:
            match = re.search(r"\(\?:([^()]*)\)(\?)?", pattern)
            if match is None:
                grown.append(pattern)
                continue
            branches = match.group(1).split("|")
            if match.group(2):  # the whole group was optional
                branches.append("")
            grown.extend(pattern[: match.start()] + branch + pattern[match.end() :] for branch in branches)
        expanded = grown

    literals: list[str] = []
    for pattern in expanded:
        for branch in pattern.split("|"):
            text = re.sub(r"\\s[*+?]|\\b|\^|\$|\\", " ", branch)
            text = re.sub(r"[()\[\]{}?*+.]", " ", text)
            text = re.sub(r"\s+", " ", text).strip()
            if len(text) >= 3:
                literals.append(text)
    return literals


def find_labelled(
    fragments: list[_Fragment], aliases: tuple[str, ...], *, positioned: bool
) -> tuple[str, str, str] | None:
    """The value carried by the first fragment whose label matches an alias.

    Returns:
        ``(value, matched_label, method)``, or None when nothing matched.
    """
    return next(iter(find_all_labelled(fragments, aliases, positioned=positioned)), None)


def find_all_labelled(
    fragments: list[_Fragment], aliases: tuple[str, ...], *, positioned: bool
) -> list[tuple[str, str, str]]:
    """Every value a matching label points at, best evidence first.

    A document can print the same words twice — "Taxable Value" as an item
    column header and again on the totals line — and the first one is not
    necessarily the one carrying a number. Callers that need a particular kind
    of value take the first candidate that parses as one.

    Candidates are ordered by how much they can be trusted: the value beside
    the label on the same fragment, then the fragment to its right on the same
    visual line, then the one directly below in the same column; exact label
    matches before fuzzy ones.
    """
    found: list[tuple[str, str, str]] = []
    for fuzzy in (False, True):
        for index, fragment in enumerate(fragments):
            pair = _split_label_value(fragment.text)
            label = pair[0] if pair else fragment.text
            if fuzzy:
                # A label that exactly names some *other* field is not a misread
                # of this one. Without this guard "IGST Value" fuzzy-matches
                # CGST and SGST — one character apart, three different taxes —
                # and one amount is recorded as all three.
                if not matches_any(label, aliases) and matches_any(label, _ALL_LABEL_ALIASES):
                    continue
                hit = _fuzzy_matches(label, aliases)
            else:
                hit = matches_any(label, aliases)
            if not hit:
                continue

            method = METHOD_FUZZY if fuzzy else METHOD_LABEL
            if pair and pair[1]:
                found.append((pair[1], pair[0], method))
                continue

            if positioned:
                same_line = [
                    f
                    for f in fragments
                    if f is not fragment
                    and abs(f.y - fragment.y) <= _SAME_LINE_TOLERANCE
                    and f.x0 >= fragment.x1 - 1
                    and f.text.strip()
                ]
                same_line = [f for f in same_line if not is_label_only(f.text)]
                if same_line:
                    nearest = min(same_line, key=lambda f: f.x0)
                    found.append((nearest.text.strip(), label, METHOD_FUZZY if fuzzy else METHOD_LAYOUT))
                    continue

                below = [
                    f
                    for f in fragments
                    if f.y > fragment.y + _SAME_LINE_TOLERANCE
                    and _overlaps(fragment.x0, fragment.x1, f.x0, f.x1) > 0
                    and f.text.strip()
                    and _split_label_value(f.text) is None
                    and not is_label_only(f.text)
                ]
                if below:
                    nearest = min(below, key=lambda f: f.y)
                    found.append((nearest.text.strip(), label, METHOD_FUZZY if fuzzy else METHOD_LAYOUT))
            elif index + 1 < len(fragments):
                candidate = fragments[index + 1].text.strip()
                if candidate and _split_label_value(candidate) is None and not is_label_only(candidate):
                    found.append((candidate, label, METHOD_FUZZY if fuzzy else METHOD_LAYOUT))
    return found


# -- per-party extraction ---------------------------------------------------

# Lines that are never a party's name: they are labels, boilerplate, or the
# document's own title sitting in the letterhead block.
_NOT_A_NAME = re.compile(
    r"^(?:tax\s*invoice|invoice|credit\s*note|debit\s*note|bill\s*of\s*supply|original|duplicate"
    r"|triplicate|for\s+recipient|for\s+supplier|for\s+transporter|e-?\s*invoice|logo|gstin|state"
    r"|address|pin|tel|phone|ph|email|e-?mail|cin|pan|www\.|http)",
    re.IGNORECASE,
)


def _looks_like_name(text: str) -> bool:
    """Whether a line could be a party's legal name.

    A name has letters, is not mostly digits, and is not one of the words every
    invoice prints regardless of who the parties are.
    """
    stripped = text.strip(" .,:-")
    if len(stripped) < 3 or len(stripped) > 120:
        return False
    if _HEX_RUN_RE.match(stripped):
        return False
    if _NOT_A_NAME.match(stripped):
        return False
    if stripped.lower() in {name.lower() for name in gst.GST_STATE_CODES.values()}:
        return False  # "Karnataka" is where a party is, not who they are
    if is_label_only(stripped):
        return False
    letters = sum(c.isalpha() for c in stripped)
    return letters >= 3 and letters >= len(stripped) * 0.4


def extract_party(
    section: _Section | None, *, role: str, positioned: bool
) -> tuple[PartyDetails, list[FieldEvidence]]:
    """Reads one party's details out of its block.

    Within a block the role is already settled, so a GSTIN found here is this
    party's GSTIN — no further disambiguation is needed, which is the whole
    reason for splitting into sections first.

    Args:
        section: The block, or None when the document has no such block.
        role: ``supplier`` / ``recipient`` / ``shipping`` / ``dispatch``.
        positioned: Whether the fragments carry usable box positions.

    Returns:
        The party, and one :class:`FieldEvidence` per field that was filled.
    """
    party = PartyDetails()
    evidence: list[FieldEvidence] = []
    if section is None or not section.fragments:
        return party, evidence

    fragments = section.fragments
    text = section.text()

    def record(name: str, value: Any, label: str | None, method: str) -> None:
        evidence.append(
            FieldEvidence(
                field_name=f"{role}_{name}",
                value=value,
                matched_label=label,
                method=method,
                confidence=_METHOD_CONFIDENCE.get(method, 0.5),
                section=role,
            )
        )

    # -- GSTIN: its own structure identifies it, so no label is needed -------
    from app.services.ocr_service import _GSTIN_RE  # local: avoids an import cycle

    for candidate in _GSTIN_RE.findall(text.upper()):
        try:
            party.gstin = gst.validate_gstin(candidate)
        except ValueError:
            continue
        record("gstin", party.gstin, None, METHOD_PATTERN)
        break

    # -- explicit labels ----------------------------------------------------
    for name, aliases in (
        ("legal_name", LEGAL_NAME_ALIASES),
        ("address", ADDRESS_ALIASES),
        ("place", PLACE_ALIASES),
        ("state", STATE_ALIASES),
        ("state_code", STATE_CODE_ALIASES),
        ("pincode", PINCODE_ALIASES),
    ):
        found = find_labelled(fragments, aliases, positioned=positioned)
        if found is None:
            continue
        value, label, method = found
        if name == "pincode":
            match = _PINCODE_RE.search(value)
            if match:
                party.pincode = match.group(1)
                record("pincode", party.pincode, label, method)
        elif name == "state_code":
            digits = re.sub(r"\D", "", value)[:2]
            if digits in gst.GST_STATE_CODES:
                party.state_code = digits
                record("state_code", digits, label, method)
        else:
            cleaned = value.strip(" .,:-") or None
            if cleaned and name in {"legal_name", "place"} and not _looks_like_name(cleaned):
                continue  # the label pointed at something that is not a name
            setattr(party, name, cleaned)
            if getattr(party, name):
                record(name, getattr(party, name), label, method)

    # -- fall back on structure where no label said it ----------------------
    if party.pincode is None:
        match = _PINCODE_RE.search(text)
        if match:
            party.pincode = match.group(1)
            record("pincode", party.pincode, None, METHOD_PATTERN)

    if party.state is None:
        for name in gst.GST_STATE_CODES.values():
            if re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE):
                party.state = name
                record("state", name, None, METHOD_PATTERN)
                break

    if party.state_code is None:
        # The GSTIN carries the state in its first two digits, so a document
        # that prints a GSTIN has already told us the state code.
        if party.gstin:
            party.state_code = gst.gstin_state_code(party.gstin)
            record("state_code", party.state_code, None, METHOD_DERIVED)
        elif party.state:
            code = next(
                (c for c, n in gst.GST_STATE_CODES.items() if n.lower() == party.state.lower()), None
            )
            if code:
                party.state_code = code
                record("state_code", code, None, METHOD_DERIVED)

    if party.legal_name is None:
        # The first line of a block that reads like a name. On a letterhead
        # that is the supplier; under "Bill To" it is the customer.
        for fragment in fragments:
            candidate = fragment.text.strip(" .,:-")
            if _looks_like_name(candidate) and _split_label_value(fragment.text) is None:
                party.legal_name = candidate
                record("legal_name", candidate, None, METHOD_CONTEXT)
                break

    if party.address is None:
        # Everything in the block that is not the name and not a label, in
        # order — which is what an address is on an invoice.
        lines = [
            f.text.strip(" .,")
            for f in fragments
            if f.text.strip()
            and f.text.strip(" .,:-") != party.legal_name
            and _split_label_value(f.text) is None
            and not _GSTIN_RE.search(f.text.upper())
            and not _HEX_RUN_RE.match(f.text.strip())
        ]
        joined = ", ".join(dict.fromkeys(line for line in lines if len(line) > 2))
        if joined:
            party.address = joined[:500]
            record("address", party.address, None, METHOD_CONTEXT)

    if party.place is None and party.address:
        # The town is conventionally the segment just before the PIN code.
        segments = [s.strip() for s in party.address.split(",") if s.strip()]
        for index, segment in enumerate(segments):
            if _PINCODE_RE.search(segment) and index:
                candidate = re.sub(r"[\d,]+", "", segments[index - 1]).strip()
                if _looks_like_name(candidate):
                    party.place = candidate
                    record("place", candidate, None, METHOD_CONTEXT)
                break

    return party, evidence


# -- document-level extraction ---------------------------------------------


def _first_date(text: str) -> str | None:
    """The first date in a string, normalised to ``YYYY-MM-DD``."""
    from app.services.ocr_service import _DATE_RES, _normalise_date

    for index, pattern in enumerate(_DATE_RES):
        match = pattern.search(text)
        if match:
            normalised = _normalise_date(match, index)
            if normalised:
                return normalised
    return None


def _amount(text: str) -> float | None:
    """The first number in a string, currency symbols and separators ignored."""
    match = _NUMBER_RE.search(text.replace(" ", ""))
    if match is None:
        return None
    try:
        return round(float(match.group(0).replace(",", "")), 2)
    except ValueError:
        return None


def extract_document(
    fragments: list[_Fragment], *, positioned: bool
) -> tuple[DocumentDetails, TaxTotals, list[FieldEvidence]]:
    """Reads the document's own fields and its money.

    These are not tied to a party, so the whole document is searched. Where two
    labels could both match — "Invoice Date" and a bare "Date" — the more
    specific alias is listed first and wins.
    """
    document = DocumentDetails()
    totals = TaxTotals()
    evidence: list[FieldEvidence] = []
    text = "\n".join(f.text for f in fragments)

    def record(name: str, value: Any, label: str | None, method: str) -> None:
        evidence.append(
            FieldEvidence(
                field_name=name,
                value=value,
                matched_label=label,
                method=method,
                confidence=_METHOD_CONFIDENCE.get(method, 0.5),
                section="document",
            )
        )

    def labelled(aliases: tuple[str, ...]) -> tuple[str, str, str] | None:
        return find_labelled(fragments, aliases, positioned=positioned)

    # -- identity -----------------------------------------------------------
    for code, pattern in DOCUMENT_TYPE_PATTERNS:
        # The title is at the top of the page, not in the footer's boilerplate.
        for fragment in fragments[:40]:
            label = normalise_label(fragment.text)
            if label and re.search(pattern, label):
                document.document_type = code
                document.document_type_label = fragment.text.strip()
                record("document_type", code, fragment.text.strip(), METHOD_LABEL)
                break
        if document.document_type:
            break

    found = labelled(DOCUMENT_NUMBER_ALIASES)
    if found:
        # No format is assumed: any token carrying a digit is a candidate,
        # because supplier numbering runs from "7" to "GST/2026-27/BLR/00123".
        value = found[0].strip()
        candidate = next((t for t in value.split() if re.search(r"\d", t)), value)
        if re.search(r"\d", candidate):
            document.document_number = candidate.strip(" .,:;")[:64]
            record("document_number", document.document_number, found[1], found[2])

    found = labelled(DOCUMENT_DATE_ALIASES)
    if found:
        document.document_date = _first_date(found[0])
        if document.document_date:
            record("document_date", document.document_date, found[1], found[2])

    found = labelled(PRECEDING_NUMBER_ALIASES)
    if found and re.search(r"\d", found[0]):
        document.preceding_invoice_number = found[0].split()[0].strip(" .,:;")[:64]
        record("preceding_invoice_number", document.preceding_invoice_number, found[1], found[2])
        # Documents often print "Original Invoice: INV-7 dated 01/09/2026".
        document.preceding_invoice_date = _first_date(found[0])

    found = labelled(PRECEDING_DATE_ALIASES)
    if found:
        document.preceding_invoice_date = _first_date(found[0]) or document.preceding_invoice_date
    if document.preceding_invoice_date:
        record("preceding_invoice_date", document.preceding_invoice_date, None, METHOD_LABEL)

    # -- IRP ----------------------------------------------------------------
    from app.services.ocr_service import _find_irn

    document.irn = _find_irn(text)
    if document.irn:
        record("irn", document.irn, None, METHOD_PATTERN)

    found = labelled(ACK_NO_ALIASES)
    if found and re.search(r"\d", found[0]):
        document.ack_no = found[0].split()[0].strip(" .,:;")[:50]
        record("ack_no", document.ack_no, found[1], found[2])

    found = labelled(ACK_DATE_ALIASES)
    if found:
        document.ack_date = found[0].strip()[:30]
        record("ack_date", document.ack_date, found[1], found[2])

    # -- transaction --------------------------------------------------------
    found = labelled(SUPPLY_TYPE_ALIASES)
    if found:
        upper = found[0].upper()
        document.supply_type = next((c for c in SUPPLY_TYPE_CODES if c in upper), None)
        if document.supply_type:
            record("supply_type", document.supply_type, found[1], found[2])
    if document.supply_type is None:
        # The code often appears alone in a box with no label at all.
        upper = text.upper()
        for code in SUPPLY_TYPE_CODES:
            if re.search(rf"\b{code}\b", upper):
                document.supply_type = code
                record("supply_type", code, None, METHOD_PATTERN)
                break

    for name, aliases in (("is_service", SERVICE_ALIASES), ("reverse_charge", REVERSE_CHARGE_ALIASES)):
        found = labelled(aliases)
        if found is None:
            continue
        if _YES_RE.search(found[0]):
            setattr(document, name, True)
        elif _NO_RE.search(found[0]):
            setattr(document, name, False)
        if getattr(document, name) is not None:
            record(name, getattr(document, name), found[1], found[2])

    found = labelled(PLACE_OF_SUPPLY_ALIASES)
    if found:
        document.place_of_supply = found[0].strip(" .,:-")[:100]
        record("place_of_supply", document.place_of_supply, found[1], found[2])
        raw = document.place_of_supply
        digits = re.sub(r"\D", "", raw)[:2]
        if digits in gst.GST_STATE_CODES:
            document.place_of_supply_code = digits
        else:
            for code, name in gst.GST_STATE_CODES.items():
                if re.search(rf"\b{re.escape(name)}\b", raw, re.IGNORECASE):
                    document.place_of_supply_code = code
                    break
        if document.place_of_supply_code:
            record("place_of_supply_code", document.place_of_supply_code, found[1], METHOD_DERIVED)

    found = labelled(CURRENCY_ALIASES)
    if found:
        code = re.sub(r"[^A-Za-z]", "", found[0]).upper()[:3]
        if len(code) == 3:
            document.currency = code
            record("currency", code, found[1], found[2])

    # -- money --------------------------------------------------------------
    for name, aliases in (
        ("total_invoice_value", TOTAL_ALIASES),
        ("assessable_value", ASSESSABLE_ALIASES),
        ("igst_value", IGST_ALIASES),
        ("cgst_value", CGST_ALIASES),
        ("sgst_value", SGST_ALIASES),
        ("round_off", ROUND_OFF_ALIASES),
    ):
        for candidate, label, method in find_all_labelled(fragments, aliases, positioned=positioned):
            value = _amount(candidate)
            if value is None:
                continue  # e.g. the item table's own "Taxable Value" header
            setattr(totals, name, value)
            record(name, value, label, method)
            break

    return document, totals, evidence


# -- cross-field validation -------------------------------------------------

# Tax that adds up to within this much of the printed total is treated as
# reconciling; invoices round per line and print the sum.
_TOTAL_TOLERANCE_ABS = 2.0
_TOTAL_TOLERANCE_REL = 0.01


def validate(invoice: StructuredInvoice) -> list[str]:
    """Checks the extracted fields against each other.

    A field can be individually plausible and still be wrong — a GSTIN read off
    the wrong block, a total that no combination of the printed tax reaches.
    Relationships catch that, and are reported rather than acted on: the value
    may well be right and the *other* one misread.
    """
    warnings: list[str] = []

    for role in ("supplier", "recipient", "shipping", "dispatch"):
        party: PartyDetails = getattr(invoice, role)
        if party.gstin and party.state_code:
            prefix = gst.gstin_state_code(party.gstin)
            if prefix != party.state_code:
                warnings.append(
                    f"The {role}'s GSTIN starts with state {prefix} "
                    f"({gst.GST_STATE_CODES.get(prefix, '?')}) but the state code reads "
                    f"{party.state_code} ({gst.GST_STATE_CODES.get(party.state_code, '?')})."
                )

    if invoice.supplier.gstin and invoice.recipient.gstin and invoice.supplier.gstin == invoice.recipient.gstin:
        warnings.append(
            "The supplier and recipient GSTINs are identical — one block's details were "
            "probably read into both."
        )

    totals = invoice.totals
    parts = [totals.assessable_value, totals.igst_value, totals.cgst_value, totals.sgst_value]
    if totals.total_invoice_value is not None and totals.assessable_value is not None:
        computed = sum(p for p in parts if p is not None) + (totals.round_off or 0.0)
        tolerance = max(_TOTAL_TOLERANCE_ABS, abs(totals.total_invoice_value) * _TOTAL_TOLERANCE_REL)
        if abs(computed - totals.total_invoice_value) > tolerance:
            warnings.append(
                f"Taxable value plus tax comes to {round(computed, 2)}, but the invoice total "
                f"reads {totals.total_invoice_value}."
            )

    if invoice.document.place_of_supply_code and invoice.recipient.state_code:
        if invoice.document.place_of_supply_code != invoice.recipient.state_code:
            warnings.append(
                f"Place of supply is state {invoice.document.place_of_supply_code} but the "
                f"recipient's state code is {invoice.recipient.state_code}. That is legitimate "
                "for a bill-to/ship-to supply — check which applies."
            )

    if invoice.document.document_type in {"CRN", "DBN"} and not invoice.document.preceding_invoice_number:
        warnings.append(
            f"This is a {invoice.document.document_type} but no preceding invoice reference was "
            "found; the IRP requires one."
        )

    return warnings


def _item_table_top(fragments: list[_Fragment]) -> float | None:
    """The y of the item table's header row, or None when there is no table.

    Party blocks sit above the goods, so this is the floor for section
    assignment — without it a "Ship To" heading claims the whole rest of the
    page, item columns included.

    Works from the fragments rather than the reconstructed grid because the
    grid drops the geometry, and geometry is the entire question here.
    """
    from app.services.ocr_service import map_header_columns

    bands: dict[float, list[_Fragment]] = {}
    for fragment in fragments:
        key = round(fragment.y / _SAME_LINE_TOLERANCE)
        bands.setdefault(key, []).append(fragment)

    for key in sorted(bands):
        row = sorted(bands[key], key=lambda f: f.x0)
        if len(row) >= 3 and map_header_columns([f.text for f in row]):
            return min(f.y for f in row)
    return None


# -- entry point ------------------------------------------------------------


def extract_structured(text: str, pages: list[OcrPage] | None = None) -> StructuredInvoice:
    """Extracts the GST e-invoice field set with every value attributed.

    Args:
        text: Full recognised text, one OCR line per line.
        pages: Recognised pages with box positions. Strongly preferred — a
            GST invoice puts "Bill To" and "Ship To" side by side, and without
            geometry the two blocks cannot be told apart.

    Returns:
        A :class:`StructuredInvoice`. Fields with no evidence are None; nothing
        is inferred from a plausible-looking neighbour.
    """
    positioned = bool(pages) and any(line.box for page in pages or [] for line in page.lines)
    fragments = _fragments_from_pages(pages) if positioned else _fragments_from_text(text)
    if not fragments:
        return StructuredInvoice()

    sections = split_into_sections(fragments, positioned=positioned, floor_y=_item_table_top(fragments) if positioned else None)
    invoice = StructuredInvoice()

    document, totals, evidence = extract_document(fragments, positioned=positioned)
    invoice.document = document
    invoice.totals = totals
    all_evidence = list(evidence)

    for role in ("supplier", "recipient", "shipping", "dispatch"):
        party, party_evidence = extract_party(sections.get(role), role=role, positioned=positioned)
        setattr(invoice, role, party)
        all_evidence.extend(party_evidence)

    # A consignee block that repeats the buyer is not a separate party; the
    # e-invoice schema omits ShipDtls in that case, so drop it here too.
    if (
        not invoice.shipping.is_empty()
        and invoice.shipping.gstin
        and invoice.shipping.gstin == invoice.recipient.gstin
        and invoice.shipping.address == invoice.recipient.address
    ):
        invoice.shipping = PartyDetails()
        all_evidence = [e for e in all_evidence if e.section != "shipping"]

    invoice.warnings = validate(invoice)
    invoice.evidence = all_evidence
    logger.info(
        "Structured extraction: %d field(s) with evidence, %d warning(s).",
        len(all_evidence), len(invoice.warnings),
    )
    return invoice
