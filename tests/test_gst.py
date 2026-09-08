"""Tests for GST e-invoice fields, validators, tax split, payload, and IRN flow."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from app.core import gst

CLIENTS_URL = "/api/v1/clients/"
INVOICES_URL = "/api/v1/invoices/"
ME_URL = "/api/v1/auth/me"          # read profile
PROFILE_URL = "/api/v1/users/me"    # update profile

# Published, checksum-valid GSTINs.
SELLER_GSTIN = "27AAPFU0939F1ZV"  # Maharashtra (27)
BUYER_INTRA_GSTIN = "27AAACR5055K1Z7"  # Maharashtra (27)
BUYER_INTER_GSTIN = "07AAGFF2194N1Z1"  # Delhi (07)

SELLER_PROFILE = {
    "legal_name": "Acme Supplies Private Limited",
    "trade_name": "Acme",
    "gstin": SELLER_GSTIN,
    "address1": "12 Industrial Estate",
    "location": "Mumbai",
    "pincode": "400001",
    "state_code": "27",
    "phone": "9820012345",
}

VALID_IRN = "a" * 64

def irn_for(invoice: dict, seller_gstin: str) -> str:
    """The IRN the portal would issue for this document.

    An IRN is a SHA-256 over the seller GSTIN, financial year, document type and
    document number, so the API can check a manually entered one rather than
    trust it. Tests therefore have to supply the real value, exactly as a user
    copying it from the portal would.
    """
    return gst.compute_irn(
        seller_gstin,
        gst.financial_year(invoice["issue_date"]),
        invoice.get("document_type", "INV"),
        invoice["invoice_number"],
    )



def buyer_payload(gstin: str | None, state_code: str, **overrides: object) -> dict[str, object]:
    """Builds a GST-complete client payload."""
    payload: dict[str, object] = {
        "name": "Buyer Ltd",
        "email": f"buyer{state_code}@example.com",
        "address": "5 Market Road",
        "city": "Pune" if state_code == "27" else "New Delhi",
        "zip_code": "411001" if state_code == "27" else "110001",
        "state_code": state_code,
        "gstin": gstin,
        "legal_name": "Buyer Limited",
    }
    payload.update(overrides)
    return payload


def invoice_payload(client_id: int, **overrides: object) -> dict[str, object]:
    """Builds a GST-complete invoice payload."""
    payload: dict[str, object] = {
        "client_id": client_id,
        "issue_date": "2026-01-15",
        "due_date": "2026-02-15",
        "tax_rate": 10,
        "line_items": [
            {"description": "Consulting", "hsn_code": "998311", "is_service": True,
             "quantity": 2, "unit_price": 100.0},
            {"description": "Widget", "hsn_code": "84719000", "unit": "NOS",
             "quantity": 1, "unit_price": 50.0},
        ],
    }
    payload.update(overrides)
    return payload


async def setup_seller(ac: AsyncClient, headers: dict[str, str]) -> None:
    """Populates the seller GST profile for the default user."""
    response = await ac.patch(PROFILE_URL, json=SELLER_PROFILE, headers=headers)
    assert response.status_code == 200, response.text


async def create_buyer(ac: AsyncClient, headers: dict[str, str], gstin: str | None, state: str) -> int:
    response = await ac.post(CLIENTS_URL, json=buyer_payload(gstin, state), headers=headers)
    assert response.status_code == 201, response.text
    return response.json()["id"]


# ── Validators (unit) ──────────────────────────────────────────────────────


@pytest.mark.parametrize("gstin", [SELLER_GSTIN, BUYER_INTRA_GSTIN, BUYER_INTER_GSTIN])
def test_validate_gstin_accepts_real_numbers(gstin: str) -> None:
    assert gst.validate_gstin(gstin.lower()) == gstin


@pytest.mark.parametrize(
    "gstin",
    ["27AAPFU0939F1ZX", "99AAPFU0939F1ZV", "27AAPFU0939F1Y", "ABCDEFGHIJKLMNO", ""],
)
def test_validate_gstin_rejects_bad_numbers(gstin: str) -> None:
    with pytest.raises(ValueError):
        gst.validate_gstin(gstin)


def test_pincode_and_state_and_hsn_validators() -> None:
    assert gst.validate_pincode("400001") == "400001"
    with pytest.raises(ValueError):
        gst.validate_pincode("040001")
    with pytest.raises(ValueError):
        gst.validate_pincode("4000")

    assert gst.validate_state_code("27") == "27"
    with pytest.raises(ValueError):
        gst.validate_state_code("28")  # not a GST state code

    assert gst.validate_hsn_code("9983") == "9983"
    assert gst.validate_hsn_code("84719000") == "84719000"
    with pytest.raises(ValueError):
        gst.validate_hsn_code("123")


def test_to_irp_date() -> None:
    assert gst.to_irp_date("2026-01-15") == "15/01/2026"


# ── Seller profile ─────────────────────────────────────────────────────────


async def test_seller_profile_update(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    await setup_seller(client, auth_headers)
    me = await client.get(ME_URL, headers=auth_headers)
    body = me.json()
    assert body["gstin"] == SELLER_GSTIN
    assert body["state_code"] == "27"
    assert body["legal_name"] == SELLER_PROFILE["legal_name"]


async def test_seller_profile_rejects_bad_gstin_and_mismatched_state(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    bad = await client.patch(PROFILE_URL, json={"gstin": "27AAPFU0939F1ZX"}, headers=auth_headers)
    assert bad.status_code == 422

    mismatch = await client.patch(
        PROFILE_URL, json={"gstin": SELLER_GSTIN, "state_code": "07"}, headers=auth_headers
    )
    assert mismatch.status_code == 422


# ── Buyer (client) GST fields ──────────────────────────────────────────────


async def test_client_gst_fields_roundtrip(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    created = await client.post(
        CLIENTS_URL, json=buyer_payload(BUYER_INTRA_GSTIN, "27"), headers=auth_headers
    )
    assert created.status_code == 201
    body = created.json()
    assert body["gstin"] == BUYER_INTRA_GSTIN
    assert body["state_code"] == "27"
    assert body["legal_name"] == "Buyer Limited"


async def test_client_rejects_invalid_gstin(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    response = await client.post(
        CLIENTS_URL, json=buyer_payload("27AAPFU0939F1ZX", "27"), headers=auth_headers
    )
    assert response.status_code == 422


# ── Tax split ──────────────────────────────────────────────────────────────


async def test_intra_state_splits_into_cgst_and_sgst(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    await setup_seller(client, auth_headers)
    buyer = await create_buyer(client, auth_headers, BUYER_INTRA_GSTIN, "27")

    response = await client.post(INVOICES_URL, json=invoice_payload(buyer), headers=auth_headers)
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["place_of_supply"] == "27"
    assert body["subtotal"] == 250.0
    assert body["cgst_amount"] == 12.5
    assert body["sgst_amount"] == 12.5
    assert body["igst_amount"] == 0.0
    assert body["tax_amount"] == 25.0
    assert body["total"] == 275.0

    first, second = body["line_items"]
    assert first["taxable_value"] == 200.0 and first["cgst_amount"] == 10.0 and first["sgst_amount"] == 10.0
    assert second["taxable_value"] == 50.0 and second["total_amount"] == 55.0


async def test_inter_state_uses_igst(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    await setup_seller(client, auth_headers)
    buyer = await create_buyer(client, auth_headers, BUYER_INTER_GSTIN, "07")

    response = await client.post(INVOICES_URL, json=invoice_payload(buyer), headers=auth_headers)
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["place_of_supply"] == "07"
    assert body["igst_amount"] == 25.0
    assert body["cgst_amount"] == 0.0 and body["sgst_amount"] == 0.0
    assert body["total"] == 275.0


async def test_item_level_rate_and_discount(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    await setup_seller(client, auth_headers)
    buyer = await create_buyer(client, auth_headers, BUYER_INTER_GSTIN, "07")

    payload = invoice_payload(
        buyer,
        line_items=[
            {"description": "Taxed at 18", "hsn_code": "998311", "quantity": 1,
             "unit_price": 100.0, "gst_rate": 18},
            {"description": "Default rate, discounted", "hsn_code": "84719000",
             "quantity": 1, "unit_price": 100.0, "discount": 10},
        ],
    )
    response = await client.post(INVOICES_URL, json=payload, headers=auth_headers)
    assert response.status_code == 201, response.text
    body = response.json()
    first, second = body["line_items"]
    assert first["gst_rate"] == 18 and first["igst_amount"] == 18.0 and first["total_amount"] == 118.0
    assert second["taxable_value"] == 90.0 and second["igst_amount"] == 9.0 and second["total_amount"] == 99.0
    assert body["subtotal"] == 200.0
    assert body["tax_amount"] == 27.0
    assert body["total"] == 190.0 + 27.0


async def test_igst_on_intra_override(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    await setup_seller(client, auth_headers)
    buyer = await create_buyer(client, auth_headers, BUYER_INTRA_GSTIN, "27")
    response = await client.post(
        INVOICES_URL, json=invoice_payload(buyer, igst_on_intra=True), headers=auth_headers
    )
    body = response.json()
    assert body["igst_amount"] == 25.0 and body["cgst_amount"] == 0.0


async def test_line_item_discount_cannot_exceed_amount(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    buyer = await create_buyer(client, auth_headers, BUYER_INTRA_GSTIN, "27")
    payload = invoice_payload(
        buyer,
        line_items=[{"description": "x", "quantity": 1, "unit_price": 10, "discount": 20}],
    )
    response = await client.post(INVOICES_URL, json=payload, headers=auth_headers)
    assert response.status_code == 422


# ── Document type rules ────────────────────────────────────────────────────


async def test_credit_note_requires_preceding_invoice(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    buyer = await create_buyer(client, auth_headers, BUYER_INTRA_GSTIN, "27")
    missing = await client.post(
        INVOICES_URL, json=invoice_payload(buyer, document_type="CRN"), headers=auth_headers
    )
    assert missing.status_code == 422

    ok = await client.post(
        INVOICES_URL,
        json=invoice_payload(
            buyer,
            document_type="CRN",
            preceding_invoice_number="INV-2025-0009",
            preceding_invoice_date="2025-12-01",
        ),
        headers=auth_headers,
    )
    assert ok.status_code == 201, ok.text
    assert ok.json()["document_type"] == "CRN"


# ── Readiness and payload ──────────────────────────────────────────────────


async def test_readiness_lists_missing_fields(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    """Without a seller profile, HSN codes, or buyer GSTIN the invoice is not ready."""
    bare_client = await client.post(
        CLIENTS_URL, json={"name": "Bare", "email": "bare@example.com"}, headers=auth_headers
    )
    payload = invoice_payload(
        bare_client.json()["id"],
        line_items=[{"description": "No HSN", "quantity": 1, "unit_price": 10}],
    )
    created = await client.post(INVOICES_URL, json=payload, headers=auth_headers)
    assert created.status_code == 201

    readiness = await client.get(
        f"{INVOICES_URL}{created.json()['id']}/einvoice/readiness", headers=auth_headers
    )
    assert readiness.status_code == 200
    body = readiness.json()
    assert body["ready"] is False
    joined = " ".join(body["errors"])
    assert "Seller profile is missing 'gstin'" in joined
    assert "Client GSTIN is required" in joined
    assert "Line item 1 is missing 'hsn_code'" in joined
    assert "Place of supply" in joined

    payload_response = await client.get(
        f"{INVOICES_URL}{created.json()['id']}/einvoice", headers=auth_headers
    )
    assert payload_response.status_code == 422
    assert payload_response.json()["error"] == "BUSINESS_RULE_VIOLATION"


async def test_einvoice_payload_matches_schema(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    await setup_seller(client, auth_headers)
    buyer = await create_buyer(client, auth_headers, BUYER_INTRA_GSTIN, "27")
    created = await client.post(
        INVOICES_URL,
        json=invoice_payload(
            buyer,
            reverse_charge=False,
            ship_to={
                "legal_name": "Buyer Warehouse",
                "address1": "Plot 9",
                "location": "Nashik",
                "pincode": "422001",
                "state_code": "27",
            },
        ),
        headers=auth_headers,
    )
    assert created.status_code == 201, created.text
    invoice_id = created.json()["id"]

    readiness = await client.get(f"{INVOICES_URL}{invoice_id}/einvoice/readiness", headers=auth_headers)
    assert readiness.json() == {"ready": True, "errors": []}

    response = await client.get(f"{INVOICES_URL}{invoice_id}/einvoice", headers=auth_headers)
    assert response.status_code == 200, response.text
    doc = response.json()

    assert doc["Version"] == "1.1"
    assert doc["TranDtls"] == {"TaxSch": "GST", "SupTyp": "B2B", "RegRev": "N", "IgstOnIntra": "N"}
    assert doc["DocDtls"] == {"Typ": "INV", "No": created.json()["invoice_number"], "Dt": "15/01/2026"}
    assert len(doc["DocDtls"]["No"]) <= 16

    seller = doc["SellerDtls"]
    assert seller["Gstin"] == SELLER_GSTIN
    assert seller["LglNm"] == SELLER_PROFILE["legal_name"]
    assert seller["Pin"] == 400001 and seller["Stcd"] == "27"

    buyer_block = doc["BuyerDtls"]
    assert buyer_block["Gstin"] == BUYER_INTRA_GSTIN
    assert buyer_block["Pos"] == "27" and buyer_block["Pin"] == 411001

    assert doc["ShipDtls"]["LglNm"] == "Buyer Warehouse" and doc["ShipDtls"]["Pin"] == 422001

    items = doc["ItemList"]
    assert [i["SlNo"] for i in items] == ["1", "2"]
    assert items[0]["IsServc"] == "Y" and items[0]["HsnCd"] == "998311" and items[0]["Unit"] == "OTH"
    assert items[1]["IsServc"] == "N" and items[1]["Unit"] == "NOS"
    assert items[0]["AssAmt"] == 200.0 and items[0]["CgstAmt"] == 10.0 and items[0]["SgstAmt"] == 10.0
    assert items[0]["TotItemVal"] == 220.0

    assert doc["ValDtls"] == {
        "AssVal": 250.0, "CgstVal": 12.5, "SgstVal": 12.5, "IgstVal": 0.0,
        "Discount": 0.0, "TotInvVal": 275.0,
    }
    assert "PrecDocDtls" not in doc and "DispDtls" not in doc


async def test_export_invoice_uses_urp_and_other_country(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    await setup_seller(client, auth_headers)
    foreign = await client.post(
        CLIENTS_URL,
        json={"name": "Overseas GmbH", "email": "ov@example.de", "address": "1 Strasse",
              "city": "Berlin", "country": "Germany"},
        headers=auth_headers,
    )
    created = await client.post(
        INVOICES_URL, json=invoice_payload(foreign.json()["id"], supply_type="EXPWOP", tax_rate=0),
        headers=auth_headers,
    )
    assert created.status_code == 201, created.text
    assert created.json()["place_of_supply"] == "96"

    doc = (await client.get(f"{INVOICES_URL}{created.json()['id']}/einvoice", headers=auth_headers)).json()
    assert doc["TranDtls"]["SupTyp"] == "EXPWOP"
    assert doc["BuyerDtls"]["Gstin"] == "URP"
    assert doc["BuyerDtls"]["Pos"] == "96" and doc["BuyerDtls"]["Stcd"] == "96"
    assert doc["BuyerDtls"]["Pin"] == 999999


# ── IRN recording ──────────────────────────────────────────────────────────


async def test_record_irn_and_lock(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    await setup_seller(client, auth_headers)
    buyer = await create_buyer(client, auth_headers, BUYER_INTRA_GSTIN, "27")
    created = await client.post(INVOICES_URL, json=invoice_payload(buyer), headers=auth_headers)
    invoice_id = created.json()["id"]

    issued_irn = irn_for(created.json(), SELLER_GSTIN)
    irn_payload = {"irn": issued_irn, "ack_no": "112010036563322", "ack_date": "2026-01-15 10:30:00"}
    recorded = await client.post(f"{INVOICES_URL}{invoice_id}/irn", json=irn_payload, headers=auth_headers)
    assert recorded.status_code == 200, recorded.text
    body = recorded.json()
    assert body["irn"] == issued_irn
    assert body["ack_no"] == "112010036563322"
    assert body["status"] == "sent"

    # Financial fields are locked; notes may still change.
    locked = await client.patch(f"{INVOICES_URL}{invoice_id}", json={"tax_rate": 5}, headers=auth_headers)
    assert locked.status_code == 422
    notes = await client.patch(f"{INVOICES_URL}{invoice_id}", json={"notes": "Thanks"}, headers=auth_headers)
    assert notes.status_code == 200

    # Cannot delete a registered invoice; cannot register twice.
    assert (await client.delete(f"{INVOICES_URL}{invoice_id}", headers=auth_headers)).status_code == 422
    again = await client.post(f"{INVOICES_URL}{invoice_id}/irn", json=irn_payload, headers=auth_headers)
    assert again.status_code == 422

    # An IRN belongs to one document. Presenting this one against a different
    # invoice is refused on its derivation, before the uniqueness constraint is
    # ever reached — the reviewer is told *why* it is the wrong IRN.
    second = await client.post(INVOICES_URL, json=invoice_payload(buyer), headers=auth_headers)
    dup = await client.post(
        f"{INVOICES_URL}{second.json()['id']}/irn", json=irn_payload, headers=auth_headers
    )
    assert dup.status_code == 422
    assert "does not belong to invoice" in dup.json()["detail"]


async def test_record_irn_rejects_unready_invoice_and_bad_irn(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    buyer = await create_buyer(client, auth_headers, BUYER_INTRA_GSTIN, "27")
    created = await client.post(INVOICES_URL, json=invoice_payload(buyer), headers=auth_headers)
    invoice_id = created.json()["id"]

    unready = await client.post(
        f"{INVOICES_URL}{invoice_id}/irn",
        json={"irn": VALID_IRN, "ack_no": "1", "ack_date": "2026-01-15"},
        headers=auth_headers,
    )
    assert unready.status_code == 422
    assert "Seller profile" in unready.json()["detail"]

    bad_irn = await client.post(
        f"{INVOICES_URL}{invoice_id}/irn",
        json={"irn": "xyz", "ack_no": "1", "ack_date": "2026-01-15"},
        headers=auth_headers,
    )
    assert bad_irn.status_code == 422


# ── Reference endpoints ────────────────────────────────────────────────────


async def test_state_codes_endpoint(client: AsyncClient) -> None:
    response = await client.get("/api/v1/gst/state-codes")
    assert response.status_code == 200
    codes = {row["code"]: row["name"] for row in response.json()}
    assert codes["27"] == "Maharashtra" and codes["07"] == "Delhi" and "96" in codes


async def test_validate_gstin_endpoint(client: AsyncClient) -> None:
    ok = await client.get(f"/api/v1/gst/validate-gstin?gstin={SELLER_GSTIN.lower()}")
    assert ok.json() == {
        "gstin": SELLER_GSTIN, "valid": True, "state_code": "27",
        "state_name": "Maharashtra", "error": None,
    }
    bad = await client.get("/api/v1/gst/validate-gstin?gstin=27AAPFU0939F1ZX")
    assert bad.json()["valid"] is False and "check character" in bad.json()["error"]
