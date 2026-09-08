"""Tests for sorting an upload by document kind before extracting from it.

The failure this guards against is specific: the invoice extractor, given a
purchase order or a delivery challan, produces a confident-looking invoice
draft. The classifier's job is to say what the document is first, so the UI
can stop, and to route credit and debit notes to their own path.
"""

from __future__ import annotations

import pytest

from app.services.document_classifier import DocumentKind, classify

GSTIN = "27AAPFU0939F1ZV"


def test_a_tax_invoice_by_title_and_structure() -> None:
    result = classify(
        "TAX INVOICE\nAcme Supplies Pvt Ltd\nGSTIN: 27AAPFU0939F1ZV\nInvoice No: INV-1\n"
        "HSN 9401  Taxable Value 1000  CGST 90  SGST 90\nPlace of Supply: Maharashtra",
        gstins=1,
        hsn_codes=1,
        has_tax_totals=True,
    )
    assert result.kind is DocumentKind.TAX_INVOICE
    assert result.invoice_like and result.document_type == "INV"
    assert result.confidence >= 0.8
    assert any(e.startswith("title: TAX INVOICE") for e in result.evidence)
    assert "structure:" in " ".join(result.evidence)


def test_a_credit_note_routes_to_crn() -> None:
    result = classify(
        "CREDIT NOTE\nAcme Supplies\nAgainst Invoice INV-77 dated 01/08/2026\nReason for credit: goods returned\n"
        "Taxable Value 500 CGST 45 SGST 45",
        gstins=2,
        hsn_codes=1,
        has_tax_totals=True,
    )
    assert result.kind is DocumentKind.CREDIT_NOTE
    assert result.invoice_like and result.document_type == "CRN"


def test_a_debit_note_routes_to_dbn() -> None:
    result = classify(
        "DEBIT NOTE\nOriginal Invoice: INV-9\nTaxable value 100", gstins=1, has_tax_totals=True
    )
    assert result.kind is DocumentKind.DEBIT_NOTE and result.document_type == "DBN"


def test_a_purchase_order_is_not_an_invoice() -> None:
    """The case that used to produce a confident wrong draft."""
    result = classify(
        "PURCHASE ORDER\nPO No: PO/2026/0042\nVendor code: V-118\nPlease supply the following items\n"
        "Delivery date: 30/09/2026\nItem  Qty  Rate  Amount\nOffice chair 10 500 5000",
        gstins=1,
    )
    assert result.kind is DocumentKind.PURCHASE_ORDER
    assert not result.invoice_like and result.document_type is None
    assert "title: PURCHASE ORDER" in result.evidence


def test_a_delivery_challan_is_not_an_invoice() -> None:
    result = classify(
        "DELIVERY CHALLAN\nChallan No: DC-15\nVehicle No: MH12AB1234\nGoods received in good condition\n"
        "Not for sale",
        gstins=1,
        hsn_codes=1,
    )
    assert result.kind is DocumentKind.DELIVERY_CHALLAN and not result.invoice_like


def test_a_proforma_is_reviewed_not_imported() -> None:
    """A proforma looks exactly like an invoice and is not one."""
    result = classify(
        "PROFORMA INVOICE\nAcme Supplies\nGSTIN 27AAPFU0939F1ZV\nHSN 9401 Taxable 1000 CGST 90 SGST 90",
        gstins=1,
        hsn_codes=1,
        has_tax_totals=True,
    )
    assert result.kind is DocumentKind.PROFORMA_INVOICE
    assert not result.invoice_like


def test_a_payment_receipt() -> None:
    result = classify(
        "PAYMENT RECEIPT\nReceived with thanks from Bharat Traders\nAmount received: 1180\nMode of payment: NEFT"
    )
    assert result.kind is DocumentKind.RECEIPT and not result.invoice_like


def test_an_eway_bill() -> None:
    result = classify(
        "E-WAY BILL\nEWB No: 1234 5678 9012\nTransporter ID: 27AAAAA0000A1Z5\nValid upto 10/09/2026",
        gstins=1,
    )
    assert result.kind is DocumentKind.EWAY_BILL and not result.invoice_like


def test_bill_of_supply_is_an_invoice_record() -> None:
    result = classify(
        "BILL OF SUPPLY\nComposition taxable person, not eligible to collect tax\nGSTIN 27AAPFU0939F1ZV",
        gstins=1,
    )
    assert result.kind is DocumentKind.BILL_OF_SUPPLY and result.document_type == "INV"


def test_a_bare_invoice_title_with_tax_structure_is_an_invoice() -> None:
    """Plenty of suppliers print just "Invoice"; the GSTINs and HSN codes settle it."""
    result = classify(
        "INVOICE\nGSTIN 27AAPFU0939F1ZV\nHSN 998311  IGST 180",
        gstins=2,
        hsn_codes=1,
        has_tax_totals=True,
    )
    assert result.kind is DocumentKind.TAX_INVOICE and result.invoice_like


def test_unrelated_text_is_other_at_low_confidence() -> None:
    """Never silently an invoice."""
    result = classify("Minutes of the quarterly review meeting\nAttendees: five\nActions: three")
    assert result.kind is DocumentKind.OTHER
    assert not result.invoice_like
    assert result.confidence <= 0.2


def test_empty_text_is_other() -> None:
    result = classify("")
    assert result.kind is DocumentKind.OTHER and result.confidence < 0.1


def test_a_close_call_names_the_runner_up() -> None:
    """ "Credit Note" and "Tax Invoice" both on the page: the reviewer should see both."""
    result = classify("TAX INVOICE / CREDIT NOTE\nAgainst invoice INV-3", gstins=1)
    assert result.runner_up is not None
    assert {result.kind, result.runner_up} <= {DocumentKind.TAX_INVOICE, DocumentKind.CREDIT_NOTE}
    assert result.confidence < 0.8


@pytest.mark.parametrize("title", ["Tax Invoice", "TAX  INVOICE", "tax-invoice", "GST Invoice"])
def test_title_spelling_variants(title: str) -> None:
    assert classify(f"{title}\nGSTIN 27AAPFU0939F1ZV", gstins=1).kind is DocumentKind.TAX_INVOICE


def test_the_reference_document_is_a_tax_invoice() -> None:
    from app.eval import dataset
    from app.services.ocr_service import extract_invoice_fields

    doc = dataset.load("sample_invoice")
    if not doc.pages:
        pytest.skip("reference document has no recognised pages")
    fields = extract_invoice_fields(doc.full_text, pages=doc.pages)
    assert fields.classification.kind is DocumentKind.TAX_INVOICE
    assert fields.classification.invoice_like
