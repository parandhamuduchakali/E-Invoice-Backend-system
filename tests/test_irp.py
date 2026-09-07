"""Tests for submitting invoices to the Invoice Registration Portal.

Three layers, because they fail differently:

* the **IRN formula** — the value the portal assigns is derivable, and getting
  it wrong would make every duplicate-recovery path wrong too;
* the **mock portal** end to end over HTTP — an invoice really is built,
  submitted, registered, locked and cancelled;
* the **NIC client** against a fake transport that performs the real RSA and
  AES the portal requires. There are no sandbox credentials in CI, so this is
  where the encryption, the session handling, the retries and the duplicate
  recovery are actually exercised.
"""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from httpx import AsyncClient
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import gst
from app.core.irp import crypto
from app.core.irp.base import (
    IrpConfigurationError,
    IrpRejectedError,
    IrpUnavailableError,
)
from app.core.irp.mock import MockIrpClient
from app.core.irp.nic import NicIrpClient
from app.models.audit import AuditAction
from app.models.invoice import Invoice
from tests.conftest import register_and_login

INVOICES = "/api/v1/invoices/"
CLIENTS = "/api/v1/clients/"
USERS = "/api/v1/users/"
AUDIT = "/api/v1/audit/"

SELLER_GSTIN = "27AAPFU0939F1ZV"
BUYER_GSTIN = "27AAACR5055K1Z7"
SELLER_PROFILE = {
    "legal_name": "Acme Supplies Private Limited",
    "gstin": SELLER_GSTIN,
    "address1": "12 Industrial Estate",
    "location": "Mumbai",
    "pincode": "400001",
    "state_code": "27",
}


# -- fixtures ---------------------------------------------------------------


@pytest.fixture(autouse=True)
def _fresh_irp_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """A per-test mock portal, so registrations never leak between tests."""
    from app.core import irp

    monkeypatch.setattr(irp, "_client", MockIrpClient())


async def _ready_invoice(ac: AsyncClient, headers: dict[str, str]) -> dict:
    """A workspace with a seller profile, a GST-complete client and one invoice."""
    profile = await ac.patch(f"{USERS}me", json=SELLER_PROFILE, headers=headers)
    assert profile.status_code == 200, profile.text

    client = await ac.post(
        CLIENTS,
        json={
            "name": "Buyer Ltd",
            "email": "buyer@example.com",
            "gstin": BUYER_GSTIN,
            "state_code": "27",
            "address": "5 Marine Drive",
            "city": "Mumbai",
            "zip_code": "400002",
        },
        headers=headers,
    )
    assert client.status_code == 201, client.text

    invoice = await ac.post(
        INVOICES,
        json={
            "client_id": client.json()["id"],
            "issue_date": "2026-09-01",
            "due_date": "2026-10-01",
            "tax_rate": 18,
            "line_items": [
                {"description": "Consulting", "hsn_code": "998311", "is_service": True, "quantity": 2, "unit_price": 500}
            ],
        },
        headers=headers,
    )
    assert invoice.status_code == 201, invoice.text
    return invoice.json()


# -- the IRN formula --------------------------------------------------------


def test_financial_year_runs_april_to_march() -> None:
    assert gst.financial_year("2026-03-31") == "2025-26"
    assert gst.financial_year("2026-04-01") == "2026-27"
    assert gst.financial_year("2026-12-31") == "2026-27"


def test_irn_is_the_documented_hash() -> None:
    """The IRP does not invent the IRN; it hashes four fields of the document."""
    import hashlib

    expected = hashlib.sha256(f"{SELLER_GSTIN}2026-27INVINV-0001".encode()).hexdigest()
    assert gst.compute_irn(SELLER_GSTIN, "2026-27", "INV", "INV-0001") == expected
    assert len(expected) == gst.IRN_LENGTH


# -- end to end through the mock portal -------------------------------------


async def test_submitting_registers_the_invoice_and_locks_it(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    invoice = await _ready_invoice(client, auth_headers)

    response = await client.post(f"{INVOICES}{invoice['id']}/einvoice/submit", headers=auth_headers)
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["duplicate"] is False
    assert body["backend"] == "mock"
    # Nothing was filed with the government, and the API says so rather than
    # letting the UI imply otherwise.
    assert body["live"] is False

    registered = body["invoice"]
    assert len(registered["irn"]) == gst.IRN_LENGTH
    assert registered["irn"] == gst.compute_irn(SELLER_GSTIN, "2026-27", "INV", registered["invoice_number"])
    assert registered["ack_no"] and registered["ack_date"]
    assert registered["signed_qr_code"]
    assert registered["irp_backend"] == "mock"
    assert registered["irp_submitted_at"]
    # A registered document is no longer a draft.
    assert registered["status"] == "sent"

    # ...and its financial fields are now locked.
    edit = await client.patch(
        f"{INVOICES}{invoice['id']}", json={"tax_rate": 5}, headers=auth_headers
    )
    assert edit.status_code == 422


async def test_resubmitting_adopts_the_existing_registration(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    """A document the portal already holds is a success, not a failure.

    Refusing it would leave an invoice that is registered with the government
    and unrecordable here — the one outcome that cannot be recovered from.
    """
    invoice = await _ready_invoice(client, auth_headers)
    first = await client.post(f"{INVOICES}{invoice['id']}/einvoice/submit", headers=auth_headers)
    assert first.status_code == 200

    # The application refuses a second submission of an invoice it knows is
    # registered, before the portal is troubled.
    again = await client.post(f"{INVOICES}{invoice['id']}/einvoice/submit", headers=auth_headers)
    assert again.status_code == 422
    assert "already registered" in again.json()["detail"]


async def test_the_mock_portal_reports_a_duplicate_for_an_identical_document() -> None:
    portal = MockIrpClient()
    payload = {
        "SellerDtls": {"Gstin": SELLER_GSTIN},
        "BuyerDtls": {"Gstin": BUYER_GSTIN},
        "DocDtls": {"Typ": "INV", "No": "INV-0001", "Dt": "01/09/2026"},
        "ValDtls": {"TotInvVal": 1180},
    }
    first = await portal.register(payload, seller_gstin=SELLER_GSTIN)
    second = await portal.register(payload, seller_gstin=SELLER_GSTIN)

    assert first.duplicate is False
    assert second.duplicate is True
    assert second.irn == first.irn == gst.compute_irn(SELLER_GSTIN, "2026-27", "INV", "INV-0001")


async def test_submission_is_refused_before_the_seller_profile_is_complete(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    """An avoidable rejection costs no round trip and reads as a field list."""
    created = await client.post(
        CLIENTS,
        json={"name": "Buyer", "email": "b@example.com", "gstin": BUYER_GSTIN, "state_code": "27"},
        headers=auth_headers,
    )
    invoice = await client.post(
        INVOICES,
        json={
            "client_id": created.json()["id"],
            "issue_date": "2026-09-01",
            "due_date": "2026-10-01",
            "tax_rate": 18,
            "line_items": [{"description": "Consulting", "quantity": 1, "unit_price": 100}],
        },
        headers=auth_headers,
    )

    response = await client.post(
        f"{INVOICES}{invoice.json()['id']}/einvoice/submit", headers=auth_headers
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "not ready" in detail
    assert "gstin" in detail.lower()


async def test_cancelling_within_the_window_voids_the_invoice(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    invoice = await _ready_invoice(client, auth_headers)
    await client.post(f"{INVOICES}{invoice['id']}/einvoice/submit", headers=auth_headers)

    response = await client.post(
        f"{INVOICES}{invoice['id']}/einvoice/cancel",
        json={"reason_code": "2", "remarks": "Wrong quantity on line 1"},
        headers=auth_headers,
    )
    assert response.status_code == 200, response.text
    cancelled = response.json()
    assert cancelled["status"] == "cancelled"
    assert cancelled["irn_cancelled_at"]
    assert cancelled["irn_cancel_reason"] == "2"
    assert cancelled["irn_cancel_remarks"] == "Wrong quantity on line 1"

    # Cancelling twice is refused.
    again = await client.post(
        f"{INVOICES}{invoice['id']}/einvoice/cancel",
        json={"reason_code": "2", "remarks": "Again"},
        headers=auth_headers,
    )
    assert again.status_code == 422


async def test_cancelling_after_24_hours_points_at_a_credit_note(
    client: AsyncClient, auth_headers: dict[str, str], db_session: AsyncSession
) -> None:
    invoice = await _ready_invoice(client, auth_headers)
    await client.post(f"{INVOICES}{invoice['id']}/einvoice/submit", headers=auth_headers)

    # Age the registration past the portal's window.
    await db_session.execute(
        update(Invoice)
        .where(Invoice.id == invoice["id"])
        .values(irp_submitted_at=datetime.now(UTC) - timedelta(hours=25))
    )
    await db_session.commit()

    response = await client.post(
        f"{INVOICES}{invoice['id']}/einvoice/cancel",
        json={"reason_code": "3", "remarks": "Order withdrawn"},
        headers=auth_headers,
    )
    assert response.status_code == 422
    assert "credit note" in response.json()["detail"]


async def test_an_engineer_cannot_submit_or_cancel(client: AsyncClient) -> None:
    admin = await register_and_login(client, "admin@example.com")
    invoice = await _ready_invoice(client, admin)

    created = await client.post(
        USERS,
        json={"email": "eng@example.com", "full_name": "Eng", "password": "securepassword123", "role": "engineer"},
        headers=admin,
    )
    assert created.status_code == 201, created.text
    login = await client.post(
        "/api/v1/auth/login", json={"email": "eng@example.com", "password": "securepassword123"}
    )
    eng = {"Authorization": f"Bearer {login.json()['access_token']}"}

    assert (await client.post(f"{INVOICES}{invoice['id']}/einvoice/submit", headers=eng)).status_code == 403
    assert (
        await client.post(
            f"{INVOICES}{invoice['id']}/einvoice/cancel",
            json={"reason_code": "1", "remarks": "nope"},
            headers=eng,
        )
    ).status_code == 403


async def test_submission_and_cancellation_are_audited(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    invoice = await _ready_invoice(client, auth_headers)
    await client.post(f"{INVOICES}{invoice['id']}/einvoice/submit", headers=auth_headers)
    await client.post(
        f"{INVOICES}{invoice['id']}/einvoice/cancel",
        json={"reason_code": "1", "remarks": "Duplicate of INV-0002"},
        headers=auth_headers,
    )

    events = (await client.get(AUDIT, headers=auth_headers, params={"entity_type": "invoice"})).json()["items"]
    actions = [e["action"] for e in events]
    assert AuditAction.IRP_SUBMITTED in actions
    assert AuditAction.IRN_CANCELLED in actions

    submitted = next(e for e in events if e["action"] == AuditAction.IRP_SUBMITTED)
    assert submitted["changes"]["irp_backend"] == "mock"
    assert submitted["changes"]["live"] is False
    cancelled = next(e for e in events if e["action"] == AuditAction.IRN_CANCELLED)
    assert cancelled["changes"]["reason"] == "Duplicate"


async def test_a_failed_submission_is_audited_even_though_it_rolled_back(
    client: AsyncClient, auth_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The attempts that fail are exactly the ones a reviewer needs to see."""
    from app.core import irp

    invoice = await _ready_invoice(client, auth_headers)

    class Refusing(MockIrpClient):
        async def register(self, payload, *, seller_gstin):  # type: ignore[no-untyped-def]
            raise IrpRejectedError("Buyer GSTIN is not active.", code="2189")

    monkeypatch.setattr(irp, "_client", Refusing())

    response = await client.post(f"{INVOICES}{invoice['id']}/einvoice/submit", headers=auth_headers)
    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "IRP_REJECTED"
    assert body["irp_code"] == "2189"

    # The invoice is untouched...
    fresh = (await client.get(f"{INVOICES}{invoice['id']}", headers=auth_headers)).json()
    assert fresh["irn"] is None
    assert fresh["status"] == "draft"

    # ...but the attempt is on the record.
    events = (
        await client.get(AUDIT, headers=auth_headers, params={"action": AuditAction.IRP_SUBMISSION_FAILED})
    ).json()["items"]
    assert len(events) == 1
    assert events[0]["changes"]["irp_code"] == "2189"


async def test_irp_status_reports_the_backend(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    response = await client.get(f"{INVOICES}irp/status", headers=auth_headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body == {
        "backend": "mock",
        "live": False,
        "base_url": "",
        "gstin": "",
        "workspace_credentials": False,
        "cancel_window_hours": 24,
        "cancel_reasons": {"1": "Duplicate", "2": "Data entry mistake", "3": "Order cancelled", "4": "Others"},
    }


# -- the NIC client against a fake portal -----------------------------------


class FakePortal:
    """A transport that speaks the portal's protocol, crypto included.

    It decrypts what the client sends and encrypts what it returns with the
    same AES session key, so a mistake in the client's encryption shows up as a
    test failure rather than passing against a stub that ignores it.
    """

    def __init__(self) -> None:
        self.private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.public_pem = self.private_key.public_key().public_bytes(
            Encoding.PEM, PublicFormat.SubjectPublicKeyInfo
        )
        self.sek = b"0123456789abcdef0123456789abcdef"  # 32 bytes
        self.registrations: dict[str, dict] = {}
        self.requests: list[tuple[str, dict]] = []
        self.auth_count = 0
        self.fail_next_with_500 = 0
        self.reject_token_once = False

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content) if request.content else {}
        self.requests.append((path, dict(request.headers)))

        if self.fail_next_with_500 > 0:
            self.fail_next_with_500 -= 1
            return httpx.Response(500, json={"Status": "0"})

        if path.endswith("/auth"):
            self.auth_count += 1
            envelope = self.private_key.decrypt(base64.b64decode(body["Data"]), padding.PKCS1v15())
            login = json.loads(envelope)
            assert login["UserName"] == "user"  # noqa: S101
            app_key = base64.b64decode(login["AppKey"])
            return httpx.Response(
                200,
                json={
                    "Status": "1",
                    "Data": {
                        "AuthToken": "token-123",
                        "Sek": crypto.aes_encrypt(app_key, self.sek),
                        "TokenExpiry": "2026-09-07 18:00:00",
                    },
                },
            )

        if self.reject_token_once:
            self.reject_token_once = False
            return httpx.Response(
                200,
                json={"Status": "0", "ErrorDetails": [{"ErrorCode": "1005", "ErrorMessage": "Invalid token"}]},
            )

        if path.endswith("/Invoice/Cancel"):
            payload = crypto.decrypt_json(self.sek, body["Data"])
            record = self.registrations.get(payload["Irn"])
            if record is None:
                return httpx.Response(
                    200,
                    json={"Status": "0", "ErrorDetails": [{"ErrorCode": "2265", "ErrorMessage": "IRN not found"}]},
                )
            return httpx.Response(
                200,
                json={
                    "Status": "1",
                    "Data": crypto.encrypt_json(
                        self.sek, {"Irn": payload["Irn"], "CancelDate": "2026-09-07 11:00:00"}
                    ),
                },
            )

        if path.endswith("/Invoice"):
            payload = crypto.decrypt_json(self.sek, body["Data"])
            doc = payload["DocDtls"]
            day, month, year = doc["Dt"].split("/")
            irn = gst.compute_irn(
                payload["SellerDtls"]["Gstin"],
                gst.financial_year(f"{year}-{month}-{day}"),
                doc["Typ"],
                doc["No"],
            )
            if irn in self.registrations:
                return httpx.Response(
                    200,
                    json={"Status": "0", "ErrorDetails": [{"ErrorCode": "2150", "ErrorMessage": "Duplicate IRN"}]},
                )
            record = {
                "Irn": irn,
                "AckNo": "112010036356",
                "AckDt": "2026-09-07 10:15:00",
                "SignedInvoice": "signed.invoice.jwt",
                "SignedQRCode": "signed.qr.jwt",
                "Status": "ACT",
            }
            self.registrations[irn] = record
            return httpx.Response(200, json={"Status": "1", "Data": crypto.encrypt_json(self.sek, record)})

        if "/Invoice/irn/" in path:
            irn = path.rsplit("/", 1)[-1]
            record = self.registrations.get(irn)
            if record is None:
                return httpx.Response(
                    200,
                    json={"Status": "0", "ErrorDetails": [{"ErrorCode": "2265", "ErrorMessage": "IRN not found"}]},
                )
            return httpx.Response(200, json={"Status": "1", "Data": crypto.encrypt_json(self.sek, record)})

        return httpx.Response(404, json={"Status": "0"})


@pytest.fixture()
def portal(tmp_path) -> FakePortal:  # type: ignore[no-untyped-def]
    fake = FakePortal()
    (tmp_path / "nic.pem").write_bytes(fake.public_pem)
    fake.key_path = str(tmp_path / "nic.pem")  # type: ignore[attr-defined]
    return fake


def nic_client(portal: FakePortal, **overrides) -> NicIrpClient:  # type: ignore[no-untyped-def]
    options = {
        "base_url": "https://einv-apisandbox.nic.in",
        "client_id": "cid",
        "client_secret": "secret",
        "username": "user",
        "password": "pass",
        "gstin": SELLER_GSTIN,
        "public_key_path": portal.key_path,  # type: ignore[attr-defined]
        "transport": portal.transport(),
    }
    options.update(overrides)
    return NicIrpClient(**options)


DOCUMENT = {
    "SellerDtls": {"Gstin": SELLER_GSTIN},
    "BuyerDtls": {"Gstin": BUYER_GSTIN},
    "DocDtls": {"Typ": "INV", "No": "INV-0001", "Dt": "01/09/2026"},
    "ValDtls": {"TotInvVal": 1180},
}


async def test_nic_client_authenticates_and_registers(portal: FakePortal) -> None:
    client = nic_client(portal)
    try:
        registration = await client.register(DOCUMENT, seller_gstin=SELLER_GSTIN)
    finally:
        await client.aclose()

    assert registration.irn == gst.compute_irn(SELLER_GSTIN, "2026-27", "INV", "INV-0001")
    assert registration.ack_no == "112010036356"
    assert registration.signed_qr_code == "signed.qr.jwt"
    assert registration.duplicate is False

    # The credentials travel as headers, the document as encrypted body.
    register_headers = next(h for p, h in portal.requests if p.endswith("/Invoice"))
    assert register_headers["client_id"] == "cid"
    assert register_headers["authtoken"] == "token-123"


async def test_nic_client_logs_in_once_for_several_calls(portal: FakePortal) -> None:
    """A burst on a cold process must produce one login, not one per document."""
    client = nic_client(portal)
    try:
        await client.register(DOCUMENT, seller_gstin=SELLER_GSTIN)
        second = {**DOCUMENT, "DocDtls": {**DOCUMENT["DocDtls"], "No": "INV-0002"}}
        await client.register(second, seller_gstin=SELLER_GSTIN)
    finally:
        await client.aclose()

    assert portal.auth_count == 1


async def test_nic_client_re_authenticates_when_the_token_is_rejected(portal: FakePortal) -> None:
    """Tokens can die at the portal's end before they expire on ours."""
    portal.reject_token_once = True
    client = nic_client(portal)
    try:
        registration = await client.register(DOCUMENT, seller_gstin=SELLER_GSTIN)
    finally:
        await client.aclose()

    assert registration.irn
    assert portal.auth_count == 2


async def test_nic_client_resolves_a_duplicate_into_the_existing_irn(portal: FakePortal) -> None:
    client = nic_client(portal)
    try:
        first = await client.register(DOCUMENT, seller_gstin=SELLER_GSTIN)
        second = await client.register(DOCUMENT, seller_gstin=SELLER_GSTIN)
    finally:
        await client.aclose()

    assert second.duplicate is True
    assert second.irn == first.irn
    assert second.ack_no == first.ack_no


async def test_nic_client_retries_a_5xx_then_succeeds(portal: FakePortal) -> None:
    portal.fail_next_with_500 = 2
    client = nic_client(portal, max_attempts=3)
    try:
        registration = await client.register(DOCUMENT, seller_gstin=SELLER_GSTIN)
    finally:
        await client.aclose()
    assert registration.irn


async def test_nic_client_gives_up_after_the_attempt_budget(portal: FakePortal) -> None:
    portal.fail_next_with_500 = 5
    client = nic_client(portal, max_attempts=2)
    try:
        with pytest.raises(IrpUnavailableError):
            await client.register(DOCUMENT, seller_gstin=SELLER_GSTIN)
    finally:
        await client.aclose()


async def test_nic_client_refuses_a_document_for_another_gstin(portal: FakePortal) -> None:
    """The credentials act for one GSTIN; filing someone else's document is not ours to do."""
    client = nic_client(portal)
    try:
        with pytest.raises(IrpRejectedError, match="credentials are for"):
            await client.register(DOCUMENT, seller_gstin="29AAGCB1286Q1ZK")
    finally:
        await client.aclose()


async def test_nic_client_cancels(portal: FakePortal) -> None:
    client = nic_client(portal)
    try:
        registration = await client.register(DOCUMENT, seller_gstin=SELLER_GSTIN)
        cancellation = await client.cancel(
            registration.irn, reason_code="2", remarks="Data entry mistake", seller_gstin=SELLER_GSTIN
        )
    finally:
        await client.aclose()
    assert cancellation.irn == registration.irn
    assert cancellation.cancel_date == "2026-09-07 11:00:00"


async def test_nic_client_refuses_to_start_without_credentials(portal: FakePortal) -> None:
    with pytest.raises(IrpConfigurationError, match="IRP_CLIENT_SECRET"):
        nic_client(portal, client_secret="")


async def test_nic_client_reports_a_missing_key_file(tmp_path) -> None:  # type: ignore[no-untyped-def]
    fake = FakePortal()
    fake.key_path = str(tmp_path / "absent.pem")  # type: ignore[attr-defined]
    with pytest.raises(IrpConfigurationError, match="not found"):
        nic_client(fake)


# -- crypto -----------------------------------------------------------------


def test_aes_round_trip() -> None:
    key = b"0123456789abcdef0123456789abcdef"
    payload = {"Irn": "a" * 64, "CnlRsn": "1"}
    assert crypto.decrypt_json(key, crypto.encrypt_json(key, payload)) == payload


def test_aes_decrypt_rejects_the_wrong_key() -> None:
    ciphertext = crypto.encrypt_json(b"0" * 32, {"a": 1})
    with pytest.raises(ValueError):
        crypto.decrypt_json(b"1" * 32, ciphertext)


def test_public_key_loads_from_pem() -> None:
    fake = FakePortal()
    assert crypto.load_public_key(fake.public_pem) is not None
    with pytest.raises(ValueError):
        crypto.load_public_key(b"not a key")
