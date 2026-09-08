"""From the model's JSON to the same :class:`ExtractedInvoiceFields` the rules produce.

The model is good at reading; it is not to be trusted about *what it read*.
So this module does what a careful clerk would do with a colleague's
transcription:

* **Ground every identifier.** A GSTIN, invoice number, IRN, HSN code or
  PIN the model returns must appear in the OCR text (ignoring case, spaces
  and punctuation). One that does not is dropped and the reviewer is told.
  Names and addresses must mostly consist of words that are on the page.
* **Re-check what can be checked.** GSTIN check digits, ISO dates, state
  codes, GST slabs — the same checks the rule-based path applies.
* **Cross-validate.** The same :func:`invoice_fields.validate` runs: tax
  that does not add up, a GSTIN whose state disagrees with the printed code,
  a note without its preceding invoice.
* **Say where each value came from.** Every filled field carries evidence
  with method ``llm``, so the UI shows it the way it shows a label match,
  and the reviewer knows it was read by a model.
* **Classify twice.** The model names the document kind; the cue classifier
  reads the same text. Agreement raises confidence; disagreement is shown.

The output is deliberately the *same shape* as the rule-based result, so the
frontend, the draft mapper and the eval harness need no second code path.
"""

from __future__ import annotations

import logging
import re
from datetime import date
from typing import Any

from app.core import gst
from app.services import invoice_fields as inv
from app.services.document_classifier import (
    INVOICE_LIKE,
    KIND_LABELS,
    Classification,
    DocumentKind,
    classify,
)
from app.services.ocr_service import (
    ExtractedInvoiceFields,
    ExtractedLineItem,
    OcrDocument,
    validate_line_item,
)

logger = logging.getLogger(__name__)

METHOD_LLM = "llm"
#: Ordinal, like the rule-based methods: below a label match, above a fuzzy one.
LLM_CONFIDENCE = 0.7

_PARTY_KEYS = (
    ("supplier", "supplier"),
    ("buyer", "recipient"),
    ("ship_to", "shipping"),
    ("dispatch_from", "dispatch"),
)
_MODEL_KIND_ALIASES = {
    "invoice": DocumentKind.TAX_INVOICE,
    "tax_invoice": DocumentKind.TAX_INVOICE,
    "gst_invoice": DocumentKind.TAX_INVOICE,
    "credit_note": DocumentKind.CREDIT_NOTE,
    "debit_note": DocumentKind.DEBIT_NOTE,
    "bill_of_supply": DocumentKind.BILL_OF_SUPPLY,
    "proforma": DocumentKind.PROFORMA_INVOICE,
    "proforma_invoice": DocumentKind.PROFORMA_INVOICE,
    "quotation": DocumentKind.PROFORMA_INVOICE,
    "purchase_order": DocumentKind.PURCHASE_ORDER,
    "delivery_challan": DocumentKind.DELIVERY_CHALLAN,
    "challan": DocumentKind.DELIVERY_CHALLAN,
    "receipt": DocumentKind.RECEIPT,
    "payment_receipt": DocumentKind.RECEIPT,
    "eway_bill": DocumentKind.EWAY_BILL,
    "e_way_bill": DocumentKind.EWAY_BILL,
    "other": DocumentKind.OTHER,
}
_STATE_NAME_TO_CODE = {name.lower(): code for code, name in gst.GST_STATE_CODES.items()}


# -- grounding -----------------------------------------------------------------


class Grounder:
    """Answers "is this actually printed on the page?"."""

    #: Below this length an identifier must match a whole token. "9401" would
    #: otherwise be "found" inside the "94011050" of an unrelated column, and
    #: the check would confirm anything the model cared to invent.
    _TOKEN_MATCH_BELOW = 6

    def __init__(self, text: str) -> None:
        self._compact = re.sub(r"[^A-Z0-9]", "", text.upper())
        self._words = set(re.findall(r"[a-z0-9]{3,}", text.lower()))
        self._tokens = {
            re.sub(r"[^A-Z0-9]", "", token)
            for token in re.split(r"\s+", text.upper())
            if token.strip()
        }
        self._tokens.discard("")
        # Values, not digit strings: "5,000.00" and "5000" are the same number,
        # and a substring search over compacted text would happily find "1050"
        # in the "10  500.00" of a table row that never printed it.
        self._numbers: set[float] = set()
        for token in re.findall(r"[\d,]*\d(?:\.\d+)?", text):
            try:
                self._numbers.add(round(float(token.replace(",", "")), 2))
            except ValueError:
                continue

    def has_identifier(self, value: str) -> bool:
        """Whether the identifier is printed, ignoring case, spaces and punctuation.

        Long codes (a GSTIN, an IRN) may be split across lines by OCR, so those
        are matched against the whole compacted text. Short ones must be a token
        of their own — see :attr:`_TOKEN_MATCH_BELOW`.
        """
        key = re.sub(r"[^A-Z0-9]", "", str(value).upper())
        if not key:
            return False
        if len(key) < self._TOKEN_MATCH_BELOW:
            return key in self._tokens
        return key in self._compact

    def has_long_identifier_in_part(self, value: str, *, window: int = 32) -> bool:
        """A long code (an IRN) whose pieces are on the page even if OCR split it.

        A 64-character IRN is routinely printed wrapped, and OCR reading order
        can put the tail of it lines away from the head. The model re-joins
        the pieces — which is right — so the test is "does a long run of it
        appear", not "does all of it appear contiguously".
        """
        key = re.sub(r"[^A-Z0-9]", "", str(value).upper())
        if len(key) < window:
            return self.has_identifier(key)
        return any(key[i : i + window] in self._compact for i in range(0, len(key) - window + 1, 8))

    def has_number(self, value: float) -> bool:
        """The amount appears on the page, however it was punctuated."""
        try:
            target = float(value)
        except (TypeError, ValueError):
            return False
        return any(abs(printed - target) < 0.005 for printed in self._numbers)

    def mostly_on_page(self, phrase: str, threshold: float = 0.6) -> bool:
        """Most of the phrase's words (3+ chars) are on the page."""
        words = re.findall(r"[a-z0-9]{3,}", phrase.lower())
        if not words:
            return True
        hits = sum(1 for w in words if w in self._words)
        return hits / len(words) >= threshold


# -- helpers -------------------------------------------------------------------


def _str(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return round(float(value), 2)
    text = re.sub(r"[^\d.\-]", "", str(value))
    if not text or text in {".", "-", "-."}:
        return None
    try:
        return round(float(text), 2)
    except ValueError:
        return None


def _bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"yes", "y", "true", "1"}:
        return True
    if text in {"no", "n", "false", "0"}:
        return False
    return None


def _iso_date(value: Any) -> str | None:
    text = _str(value)
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10]).isoformat()
    except ValueError:
        pass
    # The model was told ISO; tolerate the two Indian forms anyway.
    match = re.match(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})$", text)
    if match:
        day, month, year = (int(g) for g in match.groups())
        if year < 100:
            year += 2000
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            return None
    return None


def _state_code(value: Any) -> str | None:
    """The two-digit GST state code in ``value``, or None.

    Only a standalone two-digit token counts. Taking the first two digits of any
    number would read "New Delhi 110001" as state 11 (Sikkim) and then warn that
    the place of supply contradicts the recipient's state.
    """
    text = _str(value)
    if not text:
        return None
    for token in re.findall(r"\b(\d{2})\b", text):
        if token in gst.GST_STATE_CODES:
            return token
    named = _STATE_NAME_TO_CODE.get(text.lower())
    if named:
        return named
    # "07 - Delhi", "Delhi (07)": the name is there even when the code was not
    # printed as a bare token.
    letters = re.sub(r"[^a-z ]", " ", text.lower()).strip()
    return _STATE_NAME_TO_CODE.get(re.sub(r"\s+", " ", letters))


class _Builder:
    """Accumulates fields, evidence and notes while the payload is walked."""

    def __init__(self, text: str) -> None:
        self.fields = ExtractedInvoiceFields()
        self.ground = Grounder(text)
        self.notes: list[str] = []

    def evidence(self, section: str, name: str, value: Any) -> None:
        self.fields.structured.evidence.append(
            inv.FieldEvidence(
                field_name=f"{section}_{name}" if section != "document" else name,
                value=value,
                matched_label=None,
                method=METHOD_LLM,
                confidence=LLM_CONFIDENCE,
                section=section,
            )
        )

    def dropped(self, section: str, name: str, value: Any, why: str) -> None:
        self.notes.append(f"Dropped {section} {name.replace('_', ' ')} '{value}': {why}.")

    # -- parties ---------------------------------------------------------------

    def party(self, raw: Any, target: inv.PartyDetails, section: str) -> None:
        if not isinstance(raw, dict):
            return
        name = _str(raw.get("name") or raw.get("legal_name"))
        if name:
            if self.ground.mostly_on_page(name):
                target.legal_name = name
                self.evidence(section, "legal_name", name)
            else:
                self.dropped(section, "name", name, "not found in the recognised text")
        trade = _str(raw.get("trade_name"))
        if trade and trade != name and self.ground.mostly_on_page(trade):
            target.trade_name = trade
            self.evidence(section, "trade_name", trade)

        gstin = _str(raw.get("gstin"))
        if gstin:
            gstin = re.sub(r"\s+", "", gstin).upper()
            if len(gstin) != 15:
                # Redacted, torn, or only half-read: a fragment is not a GSTIN and
                # must not be reported as a misread one.
                self.notes.append(
                    f"The {section} GSTIN is printed incomplete or unclear ('{gstin}'); read it off the document."
                )
            elif not self.ground.has_identifier(gstin):
                self.dropped(section, "gstin", gstin, "not found in the recognised text")
            else:
                try:
                    target.gstin = gst.validate_gstin(gstin)
                    self.evidence(section, "gstin", target.gstin)
                except ValueError:
                    self.fields.invalid_gstins.append(gstin)
                    self.notes.append(f"The {section} GSTIN {gstin} fails its check digit; read it off the document.")

        address = _str(raw.get("address"))
        if address:
            if self.ground.mostly_on_page(address, threshold=0.5):
                target.address = address
                self.evidence(section, "address", address)
            else:
                self.dropped(section, "address", address, "mostly not in the recognised text")
        for key in ("place", "state"):
            value = _str(raw.get(key))
            if value and self.ground.mostly_on_page(value, threshold=0.5):
                setattr(target, key, value)
                self.evidence(section, key, value)

        code = _state_code(raw.get("state_code"))
        if code:
            target.state_code = code
            self.evidence(section, "state_code", code)
        elif target.gstin:
            target.state_code = gst.gstin_state_code(target.gstin)
            self.fields.structured.evidence.append(
                inv.FieldEvidence(
                    field_name=f"{section}_state_code", value=target.state_code, method=inv.METHOD_DERIVED,
                    confidence=0.75, section=section,
                )
            )
        elif target.state and _state_code(target.state):
            target.state_code = _state_code(target.state)

        pin = _str(raw.get("pincode"))
        if pin:
            digits = re.sub(r"\D", "", pin)
            if len(digits) == 6 and self.ground.has_identifier(digits):
                target.pincode = digits
                self.evidence(section, "pincode", digits)
            else:
                self.dropped(section, "pincode", pin, "not a six-digit PIN printed on the page")

    # -- document ----------------------------------------------------------------

    def document(self, raw: Any) -> DocumentKind | None:
        doc = self.fields.structured.document
        if not isinstance(raw, dict):
            return None

        number = _str(raw.get("invoice_number") or raw.get("document_number"))
        if number:
            if self.ground.has_identifier(number):
                doc.document_number = number
                self.fields.invoice_numbers.append(number)
                self.evidence("document", "document_number", number)
            else:
                self.dropped("document", "invoice_number", number, "not found in the recognised text")

        when = _iso_date(raw.get("invoice_date") or raw.get("document_date"))
        if when:
            doc.document_date = when
            self.fields.dates.append(when)
            self.evidence("document", "document_date", when)
        elif raw.get("invoice_date"):
            self.dropped("document", "invoice_date", raw.get("invoice_date"), "not a real date")

        irn = _str(raw.get("irn"))
        if irn:
            irn = re.sub(r"\s+", "", irn).lower()
            if not re.fullmatch(r"[0-9a-f]{64}", irn):
                self.dropped("document", "irn", irn, "not a 64-character hex IRN")
            elif self.ground.has_identifier(irn) or self.ground.has_long_identifier_in_part(irn):
                doc.irn = irn
                self.fields.irn = irn
                self.evidence("document", "irn", irn)
                if not self.ground.has_identifier(irn):
                    self.notes.append("The IRN was printed wrapped across lines; the pieces were matched on the page and re-joined.")
            else:
                self.dropped("document", "irn", irn, "not printed on the page")

        ack = _str(raw.get("ack_no"))
        if ack and self.ground.has_identifier(ack):
            doc.ack_no = ack
            self.evidence("document", "ack_no", ack)
        ack_date = _str(raw.get("ack_date"))
        if ack_date:
            doc.ack_date = ack_date

        supply = _str(raw.get("supply_type"))
        if supply and supply.upper() in inv.SUPPLY_TYPE_CODES:
            doc.supply_type = supply.upper()
            self.evidence("document", "supply_type", doc.supply_type)

        pos = _str(raw.get("place_of_supply"))
        if pos:
            doc.place_of_supply = pos
            doc.place_of_supply_code = _state_code(pos)
            self.fields.place_of_supply = pos
            self.fields.place_of_supply_code = doc.place_of_supply_code
            self.evidence("document", "place_of_supply", pos)

        rc = _bool(raw.get("reverse_charge"))
        if rc is not None:
            doc.reverse_charge = rc
            self.fields.reverse_charge = rc
            self.evidence("document", "reverse_charge", rc)

        currency = _str(raw.get("currency"))
        if currency and re.fullmatch(r"[A-Za-z]{3}", currency):
            doc.currency = currency.upper()
            self.fields.currency = doc.currency
            self.evidence("document", "currency", doc.currency)

        preceding = _str(raw.get("preceding_invoice_number"))
        if preceding:
            if self.ground.has_identifier(preceding):
                doc.preceding_invoice_number = preceding
                self.evidence("document", "preceding_invoice_number", preceding)
            else:
                self.dropped("document", "preceding_invoice_number", preceding, "not found in the recognised text")
        preceding_date = _iso_date(raw.get("preceding_invoice_date"))
        if preceding_date:
            doc.preceding_invoice_date = preceding_date
            self.fields.dates.append(preceding_date)
            self.evidence("document", "preceding_invoice_date", preceding_date)

        label = _str(raw.get("document_type_label"))
        if label and self.ground.mostly_on_page(label):
            doc.document_type_label = label

        kind_text = _str(raw.get("document_type"))
        kind = _MODEL_KIND_ALIASES.get(re.sub(r"[\s\-]+", "_", kind_text.lower())) if kind_text else None
        if kind is not None and kind in INVOICE_LIKE:
            doc.document_type = INVOICE_LIKE[kind]
            self.evidence("document", "document_type", doc.document_type)
        return kind

    # -- line items ----------------------------------------------------------------

    def line_items(self, raw: Any) -> None:
        if not isinstance(raw, list):
            return
        for index, row in enumerate(raw, start=1):
            if not isinstance(row, dict):
                continue
            description = _str(row.get("description")) or ""
            hsn = _str(row.get("hsn_sac") or row.get("hsn_code") or row.get("hsn"))
            hsn_digits = re.sub(r"\D", "", hsn) if hsn else ""
            hsn_code = hsn_digits if 4 <= len(hsn_digits) <= 8 else None
            if hsn_code and not self.ground.has_identifier(hsn_code):
                self.notes.append(f"Row {index}: HSN {hsn_code} is not printed on the page; dropped.")
                hsn_code = None
            # The rules path is careful to keep a tax-inclusive total out of the
            # assessable amount, because that is what the IRP charges tax on.
            # Preferring line_total here would have quietly done the opposite.
            taxable = _num(row.get("taxable_value"))
            inclusive = _num(row.get("line_total"))
            amount = taxable if taxable is not None else inclusive
            item = ExtractedLineItem(
                description=description or (f"HSN {hsn_code}" if hsn_code else f"Item {index}"),
                hsn_code=hsn_code,
                quantity=_num(row.get("quantity")),
                unit=_str(row.get("unit")),
                unit_price=_num(row.get("unit_price") or row.get("rate")),
                discount=_num(row.get("discount")),
                gst_rate=_num(row.get("gst_rate")),
                amount=amount,
                confidence=LLM_CONFIDENCE,
            )
            if not description and item.amount is None and item.quantity is None:
                continue
            item.warnings = validate_line_item(item)
            if taxable is None and inclusive is not None:
                item.warnings.append(
                    f"Only a line total of {inclusive} was printed; if it includes tax, the taxable value is lower."
                )
            if item.amount is not None and not self.ground.has_number(item.amount):
                item.warnings.append(f"Row amount {item.amount} is not printed on the page as such — the model may have computed it.")
            self.fields.line_items.append(item)
            if hsn_code and hsn_code not in self.fields.hsn_codes:
                self.fields.hsn_codes.append(hsn_code)
            if item.gst_rate is not None and item.gst_rate not in self.fields.gst_rates:
                self.fields.gst_rates.append(item.gst_rate)

    # -- totals ----------------------------------------------------------------------

    def totals(self, raw: Any) -> None:
        if not isinstance(raw, dict):
            return
        totals = self.fields.structured.totals
        mapping = (
            ("taxable_amount", "assessable_value"),
            ("cgst", "cgst_value"),
            ("sgst", "sgst_value"),
            ("igst", "igst_value"),
            ("round_off", "round_off"),
            ("total_invoice_value", "total_invoice_value"),
        )
        for key, attr in mapping:
            value = _num(raw.get(key))
            if value is None:
                continue
            setattr(totals, attr, value)
            self.fields.amounts.append(value)
            self.evidence("document", attr, value)
            if not self.ground.has_number(value):
                self.notes.append(f"Total '{key.replace('_', ' ')}' {value} is not printed as such — the model may have computed it.")
        for key in ("cess", "other_charges", "discount"):
            value = _num(raw.get(key))
            if value:
                self.notes.append(f"The document prints {key.replace('_', ' ')} {value}; the invoice form has no field for it.")
        if totals.total_invoice_value is not None:
            self.fields.total_amount = totals.total_invoice_value


# -- entry points ------------------------------------------------------------------


def from_payload(payload: dict[str, Any], text: str) -> ExtractedInvoiceFields:
    """Maps the model's JSON onto :class:`ExtractedInvoiceFields`, checking as it goes.

    Args:
        payload: The parsed JSON object the model returned.
        text: The OCR text it was given — the ground truth for every check.
    """
    builder = _Builder(text)
    fields = builder.fields
    structured = fields.structured

    for key, attr in _PARTY_KEYS:
        builder.party(payload.get(key), getattr(structured, attr), attr)
    model_kind = builder.document(payload.get("document"))
    builder.line_items(payload.get("line_items"))
    builder.totals(payload.get("totals"))

    # Everything else in the payload is isinstance-guarded; notes were not, and
    # a bare string iterates character by character while a number raises.
    raw_notes = payload.get("notes")
    if isinstance(raw_notes, str):
        raw_notes = [raw_notes]
    elif not isinstance(raw_notes, list):
        raw_notes = []
    for note in raw_notes:
        text_note = _str(note)
        if text_note:
            builder.notes.append(f"Model note: {text_note}")

    # Flat lists the reviewer scans, derived from what survived grounding.
    for party in (structured.supplier, structured.recipient, structured.shipping, structured.dispatch):
        if party.gstin and party.gstin not in fields.gstins:
            fields.gstins.append(party.gstin)
        if party.state_code and party.state_code not in fields.state_codes:
            fields.state_codes.append(party.state_code)
    if structured.document.place_of_supply_code and structured.document.place_of_supply_code not in fields.state_codes:
        fields.state_codes.append(structured.document.place_of_supply_code)

    structured.warnings = inv.validate(structured)
    fields.classification = _classify(model_kind, text, fields)
    fields.extraction_method = "ai"
    fields.extraction_notes = builder.notes
    return fields


def _classify(model_kind: DocumentKind | None, text: str, fields: ExtractedInvoiceFields) -> Classification:
    """The model's kind, cross-checked against the cue classifier."""
    totals = fields.structured.totals
    cues = classify(
        text,
        gstins=len(fields.gstins),
        hsn_codes=len(fields.hsn_codes),
        has_tax_totals=any(v is not None for v in (totals.assessable_value, totals.cgst_value, totals.sgst_value, totals.igst_value)),
    )
    if model_kind is None:
        cues.evidence.insert(0, "model: gave no document type; cue classifier decided")
        return cues

    evidence = [f"model: {KIND_LABELS[model_kind].lower()}"]
    if cues.kind == model_kind:
        evidence.append("cue classifier agrees")
        evidence.extend(cues.evidence)
        confidence = max(cues.confidence, 0.85)
        runner_up = None
    elif cues.kind is DocumentKind.OTHER:
        evidence.append("cue classifier found no title of its own")
        confidence = 0.7
        runner_up = None
    else:
        evidence.append(f"cue classifier read it as {KIND_LABELS[cues.kind].lower()} ({'; '.join(cues.evidence[:3])})")
        confidence = 0.55
        runner_up = cues.kind
    return Classification(
        kind=model_kind,
        label=KIND_LABELS[model_kind],
        confidence=round(confidence, 2),
        invoice_like=model_kind in INVOICE_LIKE,
        document_type=INVOICE_LIKE.get(model_kind),
        evidence=evidence,
        runner_up=runner_up,
    )


def extract(result: OcrDocument, llm: Any) -> ExtractedInvoiceFields:
    """Runs the model on an OCR result and grounds its answer.

    Args:
        result: The OCR output (text and, when available, positioned pages).
        llm: An :class:`~app.core.llm_extractor.AzureOpenAIExtractor`.

    Raises:
        Whatever the extractor raises — the caller decides whether to fall
        back to the rules.
    """
    text = result.full_text
    answer = llm.extract(text, filename=result.filename)
    fields = from_payload(answer.payload, text)
    fields.extraction_notes.insert(
        0,
        f"Read by {result.engine}; fields extracted by Azure OpenAI ({answer.model or getattr(llm, 'deployment', 'model')}), "
        f"{answer.prompt_tokens} tokens in / {answer.completion_tokens} out. Every identifier was checked against the OCR text.",
    )
    logger.info(
        "AI extraction for %s: %d evidence entries, %d line items, %d notes.",
        result.filename, len(fields.structured.evidence), len(fields.line_items), len(fields.extraction_notes),
    )
    return fields
