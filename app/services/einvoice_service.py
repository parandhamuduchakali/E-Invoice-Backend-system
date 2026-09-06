"""GST e-invoice (INV-01) payload generation and readiness validation.

The IRP (Invoice Registration Portal) accepts a JSON document following the
e-invoice schema version 1.1.  This module maps the application's ORM
objects onto that structure and reports which mandatory fields are missing
before a submission is attempted.

Pure functions only — no database access.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from app.core import gst
from app.models.client import Client
from app.models.invoice import (
    EXPORT_SUPPLY_TYPES,
    DocumentType,
    Invoice,
    InvoiceStatus,
    LineItem,
    SupplyType,
)
from app.models.user import User

SCHEMA_VERSION = "1.1"
TAX_SCHEME = "GST"

_GSTIN_OPTIONAL_SUPPLY_TYPES = EXPORT_SUPPLY_TYPES | {SupplyType.B2C}


# ── Helpers ────────────────────────────────────────────────────────────────


def resolve_place_of_supply(invoice: Invoice, client: Client) -> str | None:
    """Returns the effective place-of-supply state code for an invoice.

    Priority: explicit value on the invoice, then the client's
    ``place_of_supply``, then the client's ``state_code``.  Exports always
    use the "Other Country" code.
    """
    if invoice.supply_type in EXPORT_SUPPLY_TYPES:
        return gst.EXPORT_STATE_CODE
    return invoice.place_of_supply or client.place_of_supply or client.state_code


def is_intra_state(invoice: Invoice, seller: User, place_of_supply: str | None) -> bool:
    """Decides whether CGST+SGST (intra-state) or IGST (inter-state) applies.

    Supplies to SEZ units and exports are always inter-state.  Otherwise the
    supply is intra-state when the seller's state matches the place of supply
    and the ``igst_on_intra`` override is not set.
    """
    if invoice.supply_type in (
        SupplyType.SEZWP,
        SupplyType.SEZWOP,
        SupplyType.EXPWP,
        SupplyType.EXPWOP,
    ):
        return False
    if invoice.igst_on_intra:
        return False
    if not seller.state_code or not place_of_supply:
        return False
    return seller.state_code == place_of_supply


def _unit_for(item: LineItem) -> str:
    """Returns the unit code, defaulting to OTH for services and NOS for goods."""
    if item.unit:
        return item.unit
    return "OTH" if item.is_service else "NOS"


def _num(value: Decimal | float | None) -> float | None:
    """Renders an exact amount as a JSON number.

    Amounts are :class:`~decimal.Decimal` in the database, but the IRP schema
    expects numbers, and Pydantic would serialise a Decimal as a string.
    """
    return None if value is None else float(value)


def _prune(block: dict[str, Any]) -> dict[str, Any]:
    """Removes keys whose value is None so optional fields are omitted."""
    return {k: v for k, v in block.items() if v is not None}


# ── Readiness ──────────────────────────────────────────────────────────────


def readiness_errors(invoice: Invoice, seller: User, client: Client) -> list[str]:
    """Lists every reason an invoice cannot yet be submitted to the IRP.

    Args:
        invoice: The invoice with ``line_items`` loaded.
        seller: The owning user (``SellerDtls``).
        client: The billed client (``BuyerDtls``).

    Returns:
        Human-readable error strings; empty when the invoice is ready.
    """
    errors: list[str] = []

    # ── Document state ────────────────────────────────────────────────
    if invoice.irn:
        errors.append("Invoice already has an IRN and cannot be registered again.")
    if invoice.status == InvoiceStatus.CANCELLED:
        errors.append("Cancelled invoices cannot be registered.")
    if len(invoice.invoice_number) > gst.MAX_DOCUMENT_NUMBER_LENGTH:
        errors.append("Invoice number exceeds 16 characters.")
    if invoice.document_type in (DocumentType.CRN, DocumentType.DBN) and not (
        invoice.preceding_invoice_number and invoice.preceding_invoice_date
    ):
        errors.append("Credit and debit notes require preceding invoice number and date.")

    # ── Seller ────────────────────────────────────────────────────────
    seller_required = {
        "gstin": seller.gstin,
        "legal_name": seller.legal_name,
        "address1": seller.address1,
        "location": seller.location,
        "pincode": seller.pincode,
        "state_code": seller.state_code,
    }
    for field, value in seller_required.items():
        if not value:
            errors.append(f"Seller profile is missing '{field}' (update via PATCH /users/me).")
    if seller.gstin and seller.state_code:
        if gst.gstin_state_code(seller.gstin) != seller.state_code:
            errors.append("Seller GSTIN state code does not match seller state_code.")

    # ── Buyer ─────────────────────────────────────────────────────────
    is_export = invoice.supply_type in EXPORT_SUPPLY_TYPES
    place_of_supply = resolve_place_of_supply(invoice, client)

    if not place_of_supply:
        errors.append("Place of supply is not set on the invoice or the client.")

    if invoice.supply_type not in _GSTIN_OPTIONAL_SUPPLY_TYPES and not client.gstin:
        errors.append(
            f"Client GSTIN is required for supply type '{invoice.supply_type.value}'."
        )
    legal_name = client.legal_name or client.name
    if len(legal_name) > gst.MAX_LEGAL_NAME_LENGTH:
        errors.append("Client legal name exceeds 100 characters.")
    if not client.address:
        errors.append("Client is missing 'address'.")
    elif len(client.address) > gst.MAX_ADDRESS_LENGTH:
        errors.append("Client address exceeds 100 characters.")
    if not client.city:
        errors.append("Client is missing 'city'.")

    if not is_export:
        if not client.state_code:
            errors.append("Client is missing 'state_code'.")
        if not client.zip_code:
            errors.append("Client is missing 'zip_code' (6-digit pincode).")
        else:
            try:
                gst.validate_pincode(client.zip_code)
            except ValueError:
                errors.append("Client zip_code is not a valid 6-digit pincode.")
        if client.gstin and client.state_code:
            if gst.gstin_state_code(client.gstin) != client.state_code:
                errors.append("Client GSTIN state code does not match client state_code.")

    # ── Items ─────────────────────────────────────────────────────────
    if not invoice.line_items:
        errors.append("Invoice has no line items.")
    if len(invoice.line_items) > gst.MAX_LINE_ITEMS:
        errors.append("Invoice exceeds 1000 line items.")
    for index, item in enumerate(invoice.line_items, start=1):
        if not item.hsn_code:
            errors.append(f"Line item {index} is missing 'hsn_code'.")
        if len(item.description) > gst.MAX_ITEM_DESCRIPTION_LENGTH:
            errors.append(f"Line item {index} description exceeds 300 characters.")

    return errors


# ── Payload ────────────────────────────────────────────────────────────────


def build_einvoice_payload(invoice: Invoice, seller: User, client: Client) -> dict[str, Any]:
    """Builds the e-invoice schema v1.1 JSON for submission to the IRP.

    The caller should run :func:`readiness_errors` first; this function does
    not re-validate and will emit whatever data is present.

    Args:
        invoice: The invoice with ``line_items`` loaded.
        seller: The owning user (``SellerDtls``).
        client: The billed client (``BuyerDtls``).

    Returns:
        A dict matching the IRP's expected structure.
    """
    is_export = invoice.supply_type in EXPORT_SUPPLY_TYPES
    place_of_supply = resolve_place_of_supply(invoice, client)

    seller_block = _prune({
        "Gstin": seller.gstin,
        "LglNm": seller.legal_name,
        "TrdNm": seller.trade_name,
        "Addr1": seller.address1,
        "Addr2": seller.address2,
        "Loc": seller.location,
        "Pin": int(seller.pincode) if seller.pincode else None,
        "Stcd": seller.state_code,
        "Ph": seller.phone,
        "Em": seller.email,
    })

    buyer_block = _prune({
        "Gstin": gst.UNREGISTERED_GSTIN if is_export or not client.gstin else client.gstin,
        "LglNm": client.legal_name or client.name,
        "TrdNm": client.trade_name,
        "Pos": place_of_supply,
        "Addr1": client.address,
        "Loc": client.city,
        "Pin": int(gst.EXPORT_PINCODE) if is_export else _int_or_none(client.zip_code),
        "Stcd": gst.EXPORT_STATE_CODE if is_export else client.state_code,
        "Ph": _digits_or_none(client.phone),
        "Em": client.email,
    })

    items = [
        _prune({
            "SlNo": str(index),
            "PrdDesc": item.description,
            "IsServc": gst.yes_no(item.is_service),
            "HsnCd": item.hsn_code,
            "Qty": _num(item.quantity),
            "Unit": _unit_for(item),
            "UnitPrice": _num(item.unit_price),
            "TotAmt": _num(item.amount),
            "Discount": _num(item.discount),
            "AssAmt": _num(item.taxable_value),
            "GstRt": item.gst_rate if item.gst_rate is not None else invoice.tax_rate,
            "IgstAmt": _num(item.igst_amount),
            "CgstAmt": _num(item.cgst_amount),
            "SgstAmt": _num(item.sgst_amount),
            "TotItemVal": _num(item.total_amount),
        })
        for index, item in enumerate(invoice.line_items, start=1)
    ]

    payload: dict[str, Any] = {
        "Version": SCHEMA_VERSION,
        "TranDtls": {
            "TaxSch": TAX_SCHEME,
            "SupTyp": invoice.supply_type.value,
            "RegRev": gst.yes_no(invoice.reverse_charge),
            "IgstOnIntra": gst.yes_no(invoice.igst_on_intra),
        },
        "DocDtls": {
            "Typ": invoice.document_type.value,
            "No": invoice.invoice_number,
            "Dt": gst.to_irp_date(invoice.issue_date),
        },
        "SellerDtls": seller_block,
        "BuyerDtls": buyer_block,
        "ItemList": items,
        "ValDtls": {
            "AssVal": _num(sum((i.taxable_value for i in invoice.line_items), Decimal("0.00"))),
            "CgstVal": _num(invoice.cgst_amount),
            "SgstVal": _num(invoice.sgst_amount),
            "IgstVal": _num(invoice.igst_amount),
            "Discount": _num(invoice.discount),
            "TotInvVal": _num(invoice.total),
        },
    }

    if invoice.dispatch_from:
        d = invoice.dispatch_from
        payload["DispDtls"] = _prune({
            "Nm": d.get("name"),
            "Addr1": d.get("address1"),
            "Addr2": d.get("address2"),
            "Loc": d.get("location"),
            "Pin": _int_or_none(d.get("pincode")),
            "Stcd": d.get("state_code"),
        })

    if invoice.ship_to:
        s = invoice.ship_to
        payload["ShipDtls"] = _prune({
            "Gstin": s.get("gstin"),
            "LglNm": s.get("legal_name"),
            "TrdNm": s.get("trade_name"),
            "Addr1": s.get("address1"),
            "Addr2": s.get("address2"),
            "Loc": s.get("location"),
            "Pin": _int_or_none(s.get("pincode")),
            "Stcd": s.get("state_code"),
        })

    if invoice.preceding_invoice_number and invoice.preceding_invoice_date:
        payload["PrecDocDtls"] = [
            {
                "InvNo": invoice.preceding_invoice_number,
                "InvDt": gst.to_irp_date(invoice.preceding_invoice_date),
            }
        ]

    return payload


def _int_or_none(value: str | None) -> int | None:
    """Converts a numeric string to int, returning None for blanks or non-digits."""
    if value and value.strip().isdigit():
        return int(value.strip())
    return None


def _digits_or_none(value: str | None) -> str | None:
    """Keeps only digits from a phone number; None when nothing remains."""
    if not value:
        return None
    digits = "".join(ch for ch in value if ch.isdigit())
    return digits or None
