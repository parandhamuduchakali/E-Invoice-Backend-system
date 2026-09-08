"""Regressions for the end-to-end review.

Each test here stands for a specific way the system could go wrong that nothing
caught before: a reset link pointed at an attacker's host, a workspace owner
locked out by their own manager, a registered invoice cancelled only in our
ledger, an IRN belonging to another document, a queue outage that abandons an
upload, a model answer believed without checking. The comments say what the
failure looked like, because the assertion alone does not.
"""

from __future__ import annotations

from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from httpx import AsyncClient

from app.config import Settings, get_settings
from app.core import gst
from app.services import llm_fields
from app.services.document_classifier import DocumentKind, classify

AUTH = "/api/v1/auth"
USERS = "/api/v1/users/"
INVOICES = "/api/v1/invoices/"
CLIENTS = "/api/v1/clients/"

SELLER_GSTIN = "27AAPFU0939F1ZV"
BUYER_GSTIN = "27AAACR5055K1Z7"
STRONG_SECRET = "x" * 64


def _pem() -> str:
    """A real RSA public key, so the credential check is about the GSTIN."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo).decode()


async def _sign_in(ac: AsyncClient, email: str, password: str) -> dict[str, str]:
    response = await ac.post(f"{AUTH}/login", json={"email": email, "password": password})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


# ── Password-reset links ─────────────────────────────────────────────────────


async def test_reset_link_ignores_an_unknown_origin(client: AsyncClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """The host in a reset email must not come from whoever called the endpoint.

    ``/forgot-password`` is unauthenticated, so anyone could once send
    ``Origin: https://evil.example`` and have the victim's own reset link — with
    a working single-use token — point at their server.
    """
    sent: list[str] = []
    from app.services import password_reset_service

    async def capture(db: Any, email: str, base_url: str) -> None:
        sent.append(base_url)

    monkeypatch.setattr(password_reset_service, "request_reset", capture)
    monkeypatch.setattr(get_settings(), "frontend_url", "")

    await client.post(
        f"{AUTH}/forgot-password",
        json={"email": "nobody@example.com"},
        headers={"Origin": "https://evil.example"},
    )
    assert sent, "the reset request never reached the service"
    assert "evil.example" not in sent[0]


async def test_reset_link_uses_a_configured_frontend_url(client: AsyncClient, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[str] = []
    from app.services import password_reset_service

    async def capture(db: Any, email: str, base_url: str) -> None:
        sent.append(base_url)

    monkeypatch.setattr(password_reset_service, "request_reset", capture)
    monkeypatch.setattr(get_settings(), "frontend_url", "https://app.example.com/")

    await client.post(
        f"{AUTH}/forgot-password",
        json={"email": "nobody@example.com"},
        headers={"Origin": "https://evil.example"},
    )
    assert sent == ["https://app.example.com"]


def test_console_mail_is_refused_outside_development() -> None:
    """A reset that only reaches the log is not a reset, and nobody finds out."""
    from app.exceptions import ServiceUnavailableError
    from app.services.password_reset_service import _delivery_is_real

    _delivery_is_real(Settings(environment="development", email_backend="console"))
    staging = Settings(environment="staging", secret_key=STRONG_SECRET, email_backend="console")
    with pytest.raises(ServiceUnavailableError, match="EMAIL_BACKEND"):
        _delivery_is_real(staging)


def test_a_wildcard_origin_is_refused_in_production() -> None:
    """``ALLOWED_ORIGINS=[*]`` looks like a wildcard and matches nothing at all."""
    base = dict(
        environment="production", secret_key="x" * 64, redis_url="redis://r:6379/0",
        storage_backend="s3", allowed_hosts="api.example.com", s3_bucket="b",
        s3_endpoint_url="https://s3", s3_access_key="k", s3_secret_key="s",
    )
    with pytest.raises(ValueError, match="ALLOWED_ORIGINS"):
        Settings(allowed_origins="[*]", **base)
    with pytest.raises(ValueError, match="ALLOWED_ORIGINS"):
        Settings(allowed_origins="*", **base)
    assert Settings(allowed_origins="https://app.example.com", **base).origins_list == ["https://app.example.com"]


def test_a_placeholder_secret_is_refused_outside_development() -> None:
    """It is long enough to pass the length check and it is in the public repo."""
    with pytest.raises(ValueError, match="placeholder"):
        Settings(environment="staging", secret_key="change-me-generate-a-real-secret-key-min-64-chars")
    assert Settings(environment="staging", secret_key=STRONG_SECRET).secret_key == STRONG_SECRET


# ── Workspace ownership ──────────────────────────────────────────────────────


async def test_a_member_manager_cannot_deactivate_the_workspace_owner(client: AsyncClient) -> None:
    """The owner is a member of their own workspace, so the visibility check passes.

    Without an explicit rule a second manager could deactivate or demote them,
    and nobody short of a platform admin could undo it.
    """
    from tests.conftest import register_and_login

    owner = await register_and_login(client, "owner@example.com")
    me = (await client.get(f"{AUTH}/me", headers=owner)).json()

    created = await client.post(
        USERS,
        json={"email": "second@example.com", "password": "another-strong-phrase-2026",
              "full_name": "Second Manager", "role": "manager"},
        headers=owner,
    )
    assert created.status_code == 201, created.text
    member = await _sign_in(client, "second@example.com", "another-strong-phrase-2026")

    deactivate = await client.patch(f"{USERS}{me['id']}", json={"is_active": False}, headers=member)
    assert deactivate.status_code == 403
    demote = await client.patch(f"{USERS}{me['id']}", json={"role": "engineer"}, headers=member)
    assert demote.status_code == 403

    # The owner is untouched: same role, still able to sign in.
    still = (await client.get(f"{AUTH}/me", headers=owner)).json()
    assert still["is_active"] is True and still["role"] == me["role"]


# ── Invoices and the IRP ─────────────────────────────────────────────────────


async def _registered_invoice(client: AsyncClient, headers: dict[str, str]) -> dict:
    await client.patch(
        "/api/v1/users/me",
        json={"gstin": SELLER_GSTIN, "legal_name": "Acme Supplies Private Limited",
              "trade_name": "Acme", "address1": "12 Industrial Estate", "location": "Mumbai",
              "pincode": "400001", "state_code": "27", "phone": "9820012345"},
        headers=headers,
    )
    buyer = (await client.post(
        CLIENTS,
        json={"name": "Buyer", "email": "b@x.com", "gstin": BUYER_GSTIN, "legal_name": "Buyer Ltd",
              "address": "2 Road", "city": "Pune", "zip_code": "411001", "state_code": "27"},
        headers=headers,
    )).json()
    invoice = (await client.post(
        INVOICES,
        json={"client_id": buyer["id"], "issue_date": "2026-01-01", "due_date": "2026-02-01", "tax_rate": 18,
              "line_items": [{"description": "Chair", "hsn_code": "9401", "quantity": 1, "unit_price": 1000}]},
        headers=headers,
    )).json()
    return invoice


def _irn_for(invoice: dict) -> str:
    return gst.compute_irn(
        SELLER_GSTIN,
        gst.financial_year(invoice["issue_date"]),
        invoice.get("document_type", "INV"),
        invoice["invoice_number"],
    )


async def test_another_documents_irn_is_refused(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    """An IRN is derived, so it can be checked instead of trusted.

    Pasting the one from the wrong browser tab used to lock the invoice — no
    edits, no deletion — under a different document's identity.
    """
    invoice = await _registered_invoice(client, auth_headers)
    wrong = await client.post(
        f"{INVOICES}{invoice['id']}/irn",
        json={"irn": "a" * 64, "ack_no": "1", "ack_date": "2026-01-02 10:00:00"},
        headers=auth_headers,
    )
    assert wrong.status_code == 422
    assert "does not belong to invoice" in wrong.json()["detail"]

    right = await client.post(
        f"{INVOICES}{invoice['id']}/irn",
        json={"irn": _irn_for(invoice), "ack_no": "1", "ack_date": "2026-01-02 10:00:00"},
        headers=auth_headers,
    )
    assert right.status_code == 200, right.text


async def test_a_registered_invoice_cannot_be_cancelled_locally(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    """Cancelling here would leave the IRN live at the portal and the books wrong."""
    invoice = await _registered_invoice(client, auth_headers)
    await client.post(
        f"{INVOICES}{invoice['id']}/irn",
        json={"irn": _irn_for(invoice), "ack_no": "1", "ack_date": "2026-01-02 10:00:00"},
        headers=auth_headers,
    )
    await client.patch(f"{INVOICES}{invoice['id']}", json={"status": "sent"}, headers=auth_headers)

    cancelled = await client.patch(
        f"{INVOICES}{invoice['id']}", json={"status": "cancelled"}, headers=auth_headers
    )
    assert cancelled.status_code == 422
    assert "einvoice/cancel" in cancelled.json()["detail"]


async def test_update_is_held_to_the_same_cross_field_rules_as_create(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    """PATCH sees one field at a time; the rules are about the whole document."""
    invoice = await _registered_invoice(client, auth_headers)

    note = await client.patch(
        f"{INVOICES}{invoice['id']}", json={"document_type": "CRN"}, headers=auth_headers
    )
    assert note.status_code == 422
    assert "amends" in note.json()["detail"]

    backwards = await client.patch(
        f"{INVOICES}{invoice['id']}", json={"due_date": "2025-12-01"}, headers=auth_headers
    )
    assert backwards.status_code == 422
    assert "due date" in backwards.json()["detail"]


async def test_irp_credentials_must_match_the_seller_gstin(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    """Credentials for another taxpayer fail every submission with 2148, while
    the status endpoint keeps reporting the workspace as live."""
    await client.patch("/api/v1/users/me", json={"gstin": SELLER_GSTIN}, headers=auth_headers)
    response = await client.put(
        f"{INVOICES}irp/credentials",
        json={
            "base_url": "https://einvoice.example", "client_id": "c", "client_secret": "s",
            "username": "u", "password": "p", "gstin": "07AAGFF2194N1Z1",
            "public_key_pem": _pem(),
        },
        headers=auth_headers,
    )
    assert response.status_code == 422
    assert "seller profile" in response.json()["detail"]


# ── Clients ──────────────────────────────────────────────────────────────────


async def test_a_client_with_portal_users_cannot_be_deleted(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    """Their whole view is scoped to that client; deleting it strands them."""
    created = (await client.post(
        CLIENTS, json={"name": "Portal Buyer", "email": "p@x.com"}, headers=auth_headers
    )).json()
    made = await client.post(
        USERS,
        json={"email": "buyer-login@example.com", "password": "a-quiet-strong-passphrase-2026",
              "full_name": "Portal User", "role": "client", "client_id": created["id"]},
        headers=auth_headers,
    )
    assert made.status_code == 201, made.text

    deleted = await client.delete(f"{CLIENTS}{created['id']}", headers=auth_headers)
    assert deleted.status_code == 409
    assert "portal user" in deleted.json()["detail"]


# ── Grounding the model ──────────────────────────────────────────────────────

PAGE = """TAX INVOICE
Acme Supplies Pvt Ltd
GSTIN: 27AAPFU0939F1ZV
Invoice No: INV-2026-0042    Date: 02/09/2026
Bill To: Bharat Traders, Connaught Place, New Delhi 110001
Place of Supply: 07 - Delhi
Sl  Description     HSN    Qty  Rate     Amount
1   Office chair    9401   10   500.00   5,000.00
Taxable Value: 5,000.00
IGST @ 18%: 900.00
Total Invoice Value: 5,900.00
"""


def _payload(**document: Any) -> dict[str, Any]:
    base = {
        "document": {"document_type": "tax_invoice", "invoice_number": "INV-2026-0042",
                     "invoice_date": "2026-09-02", **document},
        "supplier": {"name": "Acme Supplies Pvt Ltd", "gstin": SELLER_GSTIN},
        "buyer": {"name": "Bharat Traders"},
        "line_items": [],
        "totals": {},
        "notes": [],
    }
    return base


def test_a_number_assembled_from_neighbouring_columns_is_not_grounded() -> None:
    """"10" and "500.00" sit side by side in the item row.

    A substring search over the compacted page found "1050" inside them, so a
    total the model had computed rather than read passed the check silently.
    """
    ground = llm_fields.Grounder(PAGE)
    assert ground.has_number(5000) and ground.has_number(5900) and ground.has_number(500)
    assert not ground.has_number(1050)
    assert not ground.has_number(10500)


def test_a_short_identifier_must_be_a_token_of_its_own() -> None:
    ground = llm_fields.Grounder(PAGE)
    assert ground.has_identifier("9401")
    assert not ground.has_identifier("9405")
    # A GSTIN is long enough that OCR line breaks matter more than boundaries.
    assert ground.has_identifier("27AAPFU0939F1ZV")


def test_a_pincode_is_not_a_state_code() -> None:
    """"New Delhi 110001" read as state 11 (Sikkim) and then warned that the
    place of supply contradicted the recipient's state."""
    fields = llm_fields.from_payload(_payload(place_of_supply="New Delhi 110001"), PAGE)
    assert fields.structured.document.place_of_supply_code != "11"
    fields = llm_fields.from_payload(_payload(place_of_supply="07 - Delhi"), PAGE)
    assert fields.structured.document.place_of_supply_code == "07"


def test_the_taxable_value_is_the_basis_not_the_tax_inclusive_total() -> None:
    """The rules path keeps an inclusive total out of the assessable amount; so
    must this one, or the IRP is asked to charge tax on tax."""
    payload = _payload()
    payload["line_items"] = [
        {"description": "Office chair", "hsn_sac": "9401", "quantity": 10,
         "unit_price": 500, "taxable_value": 5000, "line_total": 5900}
    ]
    fields = llm_fields.from_payload(payload, PAGE)
    assert fields.line_items[0].amount == 5000


def test_a_line_total_without_a_taxable_value_is_flagged() -> None:
    payload = _payload()
    payload["line_items"] = [
        {"description": "Office chair", "hsn_sac": "9401", "quantity": 10, "unit_price": 500, "line_total": 5900}
    ]
    fields = llm_fields.from_payload(payload, PAGE)
    assert fields.line_items[0].amount == 5900
    assert any("includes tax" in w for w in fields.line_items[0].warnings)


@pytest.mark.parametrize("notes", [5, "one note", {"a": 1}, None])
def test_a_notes_field_of_the_wrong_shape_is_data_not_a_crash(notes: Any) -> None:
    """``notes: 5`` raised TypeError, which failed the document and made the
    worker retry it; ``notes: "text"`` produced one note per character."""
    payload = _payload()
    payload["notes"] = notes
    fields = llm_fields.from_payload(payload, PAGE)
    if notes == "one note":
        assert fields.extraction_notes == ["Model note: one note"]
    else:
        assert all(len(note) > 15 for note in fields.extraction_notes)


# ── Classification ───────────────────────────────────────────────────────────


def test_an_invoice_that_references_another_document_is_still_an_invoice() -> None:
    """A GST invoice routinely prints "E-Way Bill No" and "P.O. No" in its header.

    Read as titles, those outranked the real one: the document came back as an
    e-way bill, or — once the structural boost tied the tax kinds — as a credit
    note whose only evidence was "2 GSTINs, tax totals".
    """
    for reference in ("E-Way Bill No: 1234 5678 9012", "P.O. No: PO/2026/42",
                      "Against Proforma Invoice No: PI-12", "Delivery Challan No: DC-9"):
        result = classify(
            f"INVOICE\nAcme Supplies\n{reference}\nGSTIN 27AAPFU0939F1ZV\nHSN 9401 CGST 90 SGST 90",
            gstins=2, hsn_codes=1, has_tax_totals=True,
        )
        assert result.kind is DocumentKind.TAX_INVOICE, f"{reference} → {result.kind} ({result.evidence})"
        assert result.invoice_like


def test_structure_alone_never_names_a_kind() -> None:
    """The boost lifts every GST kind equally, so with no cue the winner was
    decided by declaration order — announcing a scan as a credit note."""
    result = classify("just some scanned text with no title", gstins=2, hsn_codes=1, has_tax_totals=True)
    assert result.kind is DocumentKind.OTHER
    assert not result.invoice_like


def test_the_printed_title_is_a_title_not_any_matched_word() -> None:
    """"Bill" matched the "Bill To:" heading every invoice carries, and was
    then stored and shown as the document's own title."""
    result = classify(
        "Acme Supplies Pvt Ltd\nBill To: Bharat Traders\nGSTIN 27AAPFU0939F1ZV\nHSN 9401 CGST 90",
        gstins=2, hsn_codes=1, has_tax_totals=True,
    )
    assert result.title_text != "Bill"
    assert classify("TAX INVOICE\nGSTIN 27AAPFU0939F1ZV", gstins=1).title_text == "TAX INVOICE"


# ── Documents stored before a field existed ──────────────────────────────────


def test_an_old_extraction_result_gains_the_fields_added_since() -> None:
    """``extracted_fields`` is JSON written by whichever extractor ran that day
    and re-served for as long as the document exists."""
    from app.schemas.ocr import normalise_extracted_fields

    legacy = {"gstins": ["27AAPFU0939F1ZV"], "invoice_numbers": ["INV-1"], "total_amount": 100.0}
    filled = normalise_extracted_fields(legacy)
    assert filled is not None
    assert filled["classification"]["kind"] == DocumentKind.OTHER
    assert filled["extraction_method"] == "rules"
    assert filled["line_items"] == [] and filled["structured"]["document"]["document_type"] is None
    assert filled["gstins"] == ["27AAPFU0939F1ZV"]
    assert normalise_extracted_fields(None) is None
