"""Tests for role-assigned extraction of the e-invoice field set.

The question this module exists to answer is *whose* — is a GSTIN the
supplier's or the buyer's — so most of these tests build a page with the
bill-to and ship-to blocks **side by side**, which is how a GST invoice is
actually laid out and the case reading order cannot solve.
"""

from __future__ import annotations

import pytest

from app.core.ocr_engine import OcrLine
from app.services import invoice_fields as fields
from app.services.ocr_service import OcrPage

PAGE_WIDTH, PAGE_HEIGHT = 1000, 900

SUPPLIER_GSTIN = "27AAPFU0939F1ZV"  # Maharashtra
BUYER_GSTIN = "29AAACR5055K1Z3"  # Karnataka
CONSIGNEE_GSTIN = "07AAACR5055K1Z9"  # Delhi


def line(text: str, x0: int, y: int, width: int = 260, height: int = 18) -> OcrLine:
    """One recognised line, positioned."""
    return OcrLine(
        text=text,
        confidence=0.95,
        box=[[x0, y], [x0 + width, y], [x0 + width, y + height], [x0, y + height]],
    )


def page(lines: list[OcrLine]) -> OcrPage:
    """A page whose lines are handed over out of order, as OCR does."""
    return OcrPage(
        page_number=1,
        width=PAGE_WIDTH,
        height=PAGE_HEIGHT,
        skew_degrees=0.0,
        lines=list(reversed(lines)),
    )


def gst_invoice() -> OcrPage:
    """A well-formed GST invoice: letterhead, side-by-side parties, item table."""
    left, right = 40, 540
    return page(
        [
            # Letterhead — the supplier, unlabelled, as every invoice does it.
            line("TAX INVOICE", 400, 20, width=200),
            line("Acme Supplies Private Limited", left, 60),
            line("12 Industrial Estate, Andheri East", left, 80),
            line("Mumbai", left, 100),
            line("State: Maharashtra", left, 120),
            line(f"GSTIN: {SUPPLIER_GSTIN}", left, 140),
            line("PIN Code: 400001", left, 160),
            # Document identity.
            line("Invoice No.: INV/2026-27/BLR/00123", right, 60, width=380),
            line("Invoice Date: 01/09/2026", right, 80),
            line("Place of Supply: Karnataka", right, 100),
            line("Reverse Charge: No", right, 120),
            line("Supply Type: B2B", right, 140),
            # The two party blocks, side by side.
            line("Bill To", left, 220, width=120),
            line("Bharat Traders LLP", left, 245),
            line("5 MG Road", left, 265),
            line("Bengaluru", left, 285),
            line(f"GSTIN: {BUYER_GSTIN}", left, 305),
            line("PIN: 560001", left, 325),
            line("Ship To", right, 220, width=120),
            line("Bharat Traders Warehouse", right, 245),
            line("Plot 9, Okhla Phase II", right, 265),
            line("New Delhi", right, 285),
            line(f"GSTIN: {CONSIGNEE_GSTIN}", right, 305),
            line("PIN: 110020", right, 325),
            # Item table — its header is the floor for the party blocks.
            line("Description", 40, 420, width=200),
            line("HSN/SAC", 260, 420, width=90),
            line("Qty", 380, 420, width=60),
            line("Rate", 470, 420, width=80),
            line("Taxable Value", 580, 420, width=140),
            line("GST %", 750, 420, width=70),
            line("Amount", 860, 420, width=90),
            line("Office chair", 40, 450, width=200),
            line("9401", 260, 450, width=90),
            line("2", 380, 450, width=60),
            line("500", 470, 450, width=80),
            line("1000", 580, 450, width=140),
            line("18", 750, 450, width=70),
            line("1180", 860, 450, width=90),
            # Totals.
            line("Total Taxable Value: 1000.00", 580, 520, width=380),
            line("IGST Value: 180.00", 580, 545, width=380),
            line("Total Invoice Value: 1180.00", 580, 570, width=380),
        ]
    )


@pytest.fixture()
def extracted() -> fields.StructuredInvoice:
    doc = gst_invoice()
    return fields.extract_structured("\n".join(line.text for line in doc.lines), [doc])


# -- the point of the module ------------------------------------------------


def test_each_gstin_is_attributed_to_the_right_party(extracted: fields.StructuredInvoice) -> None:
    """Three GSTINs on one page; getting them the wrong way round files a
    document against the wrong taxpayer."""
    assert extracted.supplier.gstin == SUPPLIER_GSTIN
    assert extracted.recipient.gstin == BUYER_GSTIN
    assert extracted.shipping.gstin == CONSIGNEE_GSTIN


def test_side_by_side_blocks_do_not_bleed_into_each_other(extracted: fields.StructuredInvoice) -> None:
    """Bill-to and ship-to sit on the same lines, so only geometry separates them."""
    assert extracted.recipient.legal_name == "Bharat Traders LLP"
    assert extracted.recipient.pincode == "560001"
    assert extracted.shipping.legal_name == "Bharat Traders Warehouse"
    assert extracted.shipping.pincode == "110020"
    assert "Okhla" not in (extracted.recipient.address or "")
    assert "MG Road" not in (extracted.shipping.address or "")


def test_the_letterhead_is_the_supplier(extracted: fields.StructuredInvoice) -> None:
    """No invoice labels its own letterhead "supplier"; it is simply at the top."""
    assert extracted.supplier.legal_name == "Acme Supplies Private Limited"
    assert extracted.supplier.pincode == "400001"
    assert extracted.supplier.state == "Maharashtra"


def test_state_codes_are_derived_from_the_gstin_when_not_printed(
    extracted: fields.StructuredInvoice,
) -> None:
    """The first two digits of a GSTIN *are* the state code."""
    assert extracted.supplier.state_code == "27"
    assert extracted.recipient.state_code == "29"
    assert extracted.shipping.state_code == "07"


def test_the_item_table_is_not_read_as_an_address(extracted: fields.StructuredInvoice) -> None:
    """A block heading owns the lines under it, not the rest of the page."""
    for role in ("supplier", "recipient", "shipping"):
        address = getattr(extracted, role).address or ""
        assert "Office chair" not in address
        assert "HSN" not in address


# -- document-level fields --------------------------------------------------


def test_document_identity(extracted: fields.StructuredInvoice) -> None:
    assert extracted.document.document_type == "INV"
    assert extracted.document.document_number == "INV/2026-27/BLR/00123"
    assert extracted.document.document_date == "2026-09-01"
    assert extracted.document.supply_type == "B2B"
    assert extracted.document.reverse_charge is False
    assert extracted.document.place_of_supply_code == "29"


def test_totals(extracted: fields.StructuredInvoice) -> None:
    assert extracted.totals.assessable_value == 1000.0
    assert extracted.totals.igst_value == 180.0
    assert extracted.totals.total_invoice_value == 1180.0
    # 1000 + 180 = 1180, so nothing to complain about.
    assert not any("invoice total" in w for w in extracted.warnings)


def test_every_extracted_field_carries_its_evidence(extracted: fields.StructuredInvoice) -> None:
    """The spec asks for the matched label, the method and a confidence."""
    by_name = {e.field_name: e for e in extracted.evidence}

    number = by_name["document_number"]
    assert number.matched_label.lower().startswith("invoice no")
    assert number.method == fields.METHOD_LABEL
    assert number.confidence >= 0.9
    assert number.section == "document"

    # A GSTIN needs no label — its own structure identifies it.
    assert by_name["recipient_gstin"].method == fields.METHOD_PATTERN
    assert by_name["recipient_gstin"].section == "recipient"
    # A state code nobody printed is derived, and says so.
    assert by_name["supplier_state_code"].method == fields.METHOD_DERIVED


# -- label vocabulary -------------------------------------------------------


@pytest.mark.parametrize(
    "label",
    [
        "Invoice No", "Invoice Number", "Inv No", "Inv. No.", "Invoice #", "INVOICE NO.",
        "Bill No", "Bill Number", "Document No", "Doc. No.", "Tax Invoice No",
        "Credit Note No", "Voucher No",
    ],
)
def test_document_number_labels(label: str) -> None:
    """One field, many labels — the whole point of normalising before matching."""
    fragments = [fields._Fragment(text=f"{label}: ABC-1", order=0)]
    found = fields.find_labelled(fragments, fields.DOCUMENT_NUMBER_ALIASES, positioned=False)
    assert found is not None, label
    assert found[0] == "ABC-1"


@pytest.mark.parametrize(
    ("label", "aliases"),
    [
        ("GSTIN/UIN", fields.GSTIN_ALIASES),
        ("GST Registration No", fields.GSTIN_ALIASES),
        ("Ship To", fields.SECTION_ALIASES["shipping"]),
        ("Consignee", fields.SECTION_ALIASES["shipping"]),
        ("Details of Consignee (Ship to)", fields.SECTION_ALIASES["shipping"]),
        ("Billed To", fields.SECTION_ALIASES["recipient"]),
        ("Dispatch From", fields.SECTION_ALIASES["dispatch"]),
        ("Grand Total", fields.TOTAL_ALIASES),
        ("Net Payable", fields.TOTAL_ALIASES),
        ("Taxable Amt", fields.ASSESSABLE_ALIASES),
    ],
)
def test_alias_vocabulary(label: str, aliases: tuple[str, ...]) -> None:
    assert fields.matches_any(label, aliases), label


def test_place_of_supply_is_not_a_supplier_heading() -> None:
    """Every GST invoice prints "Place of Supply"; treating it as the start of
    the supplier's address block hands it the rest of the document."""
    assert fields._classify_heading("Place of Supply") is None
    assert fields._classify_heading("Sold By") == "supplier"


def test_a_label_is_not_the_previous_label_s_value() -> None:
    """Stacked "Name:" / "Address:" / "State:" is a common layout."""
    fragments = [
        fields._Fragment(text="Name:", order=0),
        fields._Fragment(text="Address:", order=1),
        fields._Fragment(text="Bharat Traders", order=2),
    ]
    found = fields.find_labelled(fragments, fields.LEGAL_NAME_ALIASES, positioned=False)
    assert found is None or found[0] != "Address:"


def test_labels_survive_ocr_damage() -> None:
    """"lnvoice" with an l is a misread, not a different field."""
    fragments = [fields._Fragment(text="lnvoice Nurnber : X-9", order=0)]
    found = fields.find_labelled(fragments, fields.DOCUMENT_NUMBER_ALIASES, positioned=False)
    assert found is not None
    assert found[0] == "X-9"
    assert found[2] == fields.METHOD_FUZZY


def test_normalisation_folds_punctuation_and_case() -> None:
    assert fields.normalise_label("Inv.  No.:") == fields.normalise_label("INV NO")
    assert fields.normalise_label("Ship-To") == fields.normalise_label("ship to")


# -- cross-field validation -------------------------------------------------


def test_a_gstin_contradicting_its_state_code_is_reported() -> None:
    invoice = fields.StructuredInvoice()
    invoice.supplier = fields.PartyDetails(gstin=SUPPLIER_GSTIN, state_code="29")
    warnings = fields.validate(invoice)
    assert any("supplier" in w and "27" in w and "29" in w for w in warnings)


def test_tax_that_does_not_reach_the_total_is_reported() -> None:
    invoice = fields.StructuredInvoice()
    invoice.totals = fields.TaxTotals(assessable_value=1000.0, igst_value=180.0, total_invoice_value=5000.0)
    assert any("invoice total" in w for w in fields.validate(invoice))


def test_the_same_gstin_on_both_sides_is_reported() -> None:
    invoice = fields.StructuredInvoice()
    invoice.supplier = fields.PartyDetails(gstin=SUPPLIER_GSTIN)
    invoice.recipient = fields.PartyDetails(gstin=SUPPLIER_GSTIN)
    assert any("identical" in w for w in fields.validate(invoice))


def test_a_credit_note_without_its_original_is_reported() -> None:
    invoice = fields.StructuredInvoice()
    invoice.document = fields.DocumentDetails(document_type="CRN")
    assert any("preceding invoice" in w for w in fields.validate(invoice))


# -- it must not invent -----------------------------------------------------


def test_an_empty_document_yields_nothing() -> None:
    invoice = fields.extract_structured("", None)
    assert invoice.supplier.is_empty()
    assert invoice.document.document_number is None
    assert invoice.evidence == []


def test_absent_fields_are_none_not_guessed() -> None:
    """A document with one line must not have an address invented for it."""
    invoice = fields.extract_structured("Invoice No: A-1", None)
    assert invoice.document.document_number == "A-1"
    assert invoice.recipient.gstin is None
    assert invoice.recipient.pincode is None
    assert invoice.totals.total_invoice_value is None


def test_the_redacted_reference_document_invents_no_gstin() -> None:
    """The real scan's GSTINs are blacked out. Assembling one from the
    fragments left behind would put a wrong tax identity on a filed invoice."""
    from app.eval import dataset

    doc = dataset.load("sample_invoice")
    if not doc.pages:
        pytest.skip("reference document has no recognised pages")

    invoice = fields.extract_structured(doc.full_text, doc.pages)
    for role in ("supplier", "recipient", "shipping", "dispatch"):
        assert getattr(invoice, role).gstin is None

    # What it *can* read off that document, it does.
    assert invoice.document.document_number == "234694KF48"
    assert invoice.document.document_date == "2020-07-02"
    assert invoice.document.document_type == "INV"
    assert invoice.supplier.pincode == "560023"
