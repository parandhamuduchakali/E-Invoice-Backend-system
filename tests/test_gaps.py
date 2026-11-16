"""Tests for the gap-closing features: refresh tokens, login rate limiting,
admin cross-workspace access, the invoice status state machine with automatic
overdue marking, and stored documents (dedupe, retry, link, download, delete).
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from datetime import date, timedelta

import pytest
import pytest_asyncio
from httpx import AsyncClient
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.ocr_engine import OcrLine, get_ocr_engine
from app.core.rate_limit import login_limiter
from app.main import app
from app.models.invoice import Invoice, InvoiceStatus
from tests.conftest import register_and_login

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

AUTH = "/api/v1/auth"
INVOICES = "/api/v1/invoices/"
CLIENTS = "/api/v1/clients/"
DOCS = "/api/v1/documents/"
USERS = "/api/v1/users/"

PASSWORD = "securepassword123"


def make_png(text: str) -> bytes:
    image = np.full((200, 800, 3), 255, dtype=np.uint8)
    cv2.putText(image, text, (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 4)
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return buffer.tobytes()


class FakeEngine:
    name = "fake"

    def __init__(self, lines: list[str], fail: bool = False) -> None:
        self.lines = lines
        self.fail = fail

    def recognize(self, image: np.ndarray) -> list[OcrLine]:
        if self.fail:
            raise RuntimeError("engine exploded")
        return [OcrLine(text=t, confidence=0.9, box=[[0, 0], [1, 0], [1, 1], [0, 1]]) for t in self.lines]


@pytest_asyncio.fixture()
async def fake_engine(client: AsyncClient) -> AsyncGenerator[FakeEngine, None]:
    engine = FakeEngine(["TAX INVOICE", "Invoice No: INV-77", "GSTIN: 27AAPFU0939F1ZV", "Total: Rs 1,180.00"])
    app.dependency_overrides[get_ocr_engine] = lambda: engine
    yield engine
    app.dependency_overrides.pop(get_ocr_engine, None)


@pytest_asyncio.fixture(autouse=True)
def reset_limiter() -> None:
    login_limiter().clear()


async def make_invoice(ac: AsyncClient, headers: dict[str, str], **overrides: object) -> dict:
    client = await ac.post(CLIENTS, json={"name": "Client", "email": f"c{len(overrides)}@x.com"}, headers=headers)
    assert client.status_code == 201, client.text
    payload: dict[str, object] = {
        "client_id": client.json()["id"],
        "issue_date": "2026-01-01",
        "due_date": "2099-02-01",
        "tax_rate": 18,
        "line_items": [{"description": "Consulting", "quantity": 1, "unit_price": 1000.0}],
    }
    payload.update(overrides)
    r = await ac.post(INVOICES, json=payload, headers=headers)
    assert r.status_code == 201, r.text
    return r.json()


# ── Refresh tokens ─────────────────────────────────────────────────────────


COOKIE = get_settings().refresh_cookie_name


async def test_login_puts_the_refresh_token_in_a_cookie_not_the_body(client: AsyncClient) -> None:
    """The refresh token must be unreachable from page scripts.

    An XSS bug that can read a seven-day refresh token is account takeover; the
    same bug against an in-memory access token is a thirty-minute nuisance.
    """
    await client.post(f"{AUTH}/register", json={"email": "a@x.com", "full_name": "A", "password": PASSWORD})
    login = await client.post(f"{AUTH}/login", json={"email": "a@x.com", "password": PASSWORD})
    body = login.json()

    assert body["access_token"]
    assert body["refresh_token"] is None  # cookie only, by default
    assert body["refresh_expires_in"] > body["expires_in"]

    set_cookie = login.headers["set-cookie"]
    assert COOKIE in set_cookie
    assert "httponly" in set_cookie.lower()
    assert f"path={get_settings().refresh_cookie_path}" in set_cookie.lower()
    assert "samesite=lax" in set_cookie.lower()
    assert client.cookies.get(COOKIE, path=get_settings().refresh_cookie_path)


async def test_refresh_uses_the_cookie_and_re_sets_it(client: AsyncClient) -> None:
    await client.post(f"{AUTH}/register", json={"email": "a@x.com", "full_name": "A", "password": PASSWORD})
    await client.post(f"{AUTH}/login", json={"email": "a@x.com", "password": PASSWORD})

    # No body at all: exactly what the browser sends.
    refreshed = await client.post(f"{AUTH}/refresh")
    assert refreshed.status_code == 200, refreshed.text
    new = refreshed.json()
    assert new["access_token"] and new["refresh_token"] is None
    # A fresh cookie is issued with a fresh expiry. Its value can be byte
    # identical to the previous one when both are minted in the same second —
    # ``iat``/``exp`` have second resolution and nothing else in the payload
    # varies — so assert the cookie was re-sent rather than that it changed.
    assert COOKIE in refreshed.headers["set-cookie"]
    assert client.cookies.get(COOKIE, path=get_settings().refresh_cookie_path)

    me = await client.get(f"{AUTH}/me", headers={"Authorization": f"Bearer {new['access_token']}"})
    assert me.status_code == 200 and me.json()["email"] == "a@x.com"


async def test_refresh_without_any_token_is_401(client: AsyncClient) -> None:
    assert (await client.post(f"{AUTH}/refresh")).status_code == 401


async def test_logout_clears_the_refresh_cookie(client: AsyncClient) -> None:
    await client.post(f"{AUTH}/register", json={"email": "a@x.com", "full_name": "A", "password": PASSWORD})
    await client.post(f"{AUTH}/login", json={"email": "a@x.com", "password": PASSWORD})

    out = await client.post(f"{AUTH}/logout")
    assert out.status_code == 204
    assert not client.cookies.get(COOKIE, path=get_settings().refresh_cookie_path)
    assert (await client.post(f"{AUTH}/refresh")).status_code == 401


async def test_refresh_rejects_access_token_and_garbage(client: AsyncClient) -> None:
    await client.post(f"{AUTH}/register", json={"email": "a@x.com", "full_name": "A", "password": PASSWORD})
    login = (await client.post(f"{AUTH}/login", json={"email": "a@x.com", "password": PASSWORD})).json()
    client.cookies.clear()  # an API client presenting the token itself

    wrong_type = await client.post(f"{AUTH}/refresh", json={"refresh_token": login["access_token"]})
    assert wrong_type.status_code == 401
    garbage = await client.post(f"{AUTH}/refresh", json={"refresh_token": "not-a-token"})
    assert garbage.status_code == 401


async def test_refresh_denied_for_deactivated_member(client: AsyncClient) -> None:
    admin = await register_and_login(client, "admin@x.com")
    created = await client.post(
        USERS, json={"email": "m@x.com", "full_name": "M", "password": PASSWORD, "role": "engineer"}, headers=admin
    )
    assert created.status_code == 201, created.text
    await client.post(f"{AUTH}/login", json={"email": "m@x.com", "password": PASSWORD})

    off = await client.patch(f"{USERS}{created.json()['id']}", json={"is_active": False}, headers=admin)
    assert off.status_code == 200
    denied = await client.post(f"{AUTH}/refresh")
    assert denied.status_code == 401


# ── Login rate limit ───────────────────────────────────────────────────────


async def test_login_rate_limited_after_repeated_failures(client: AsyncClient) -> None:
    await client.post(f"{AUTH}/register", json={"email": "a@x.com", "full_name": "A", "password": PASSWORD})
    for _ in range(5):  # LOGIN_RATE_LIMIT_ATTEMPTS=5 in conftest
        r = await client.post(f"{AUTH}/login", json={"email": "a@x.com", "password": "wrong-password"})
        assert r.status_code == 401
    blocked = await client.post(f"{AUTH}/login", json={"email": "a@x.com", "password": PASSWORD})
    assert blocked.status_code == 429
    assert blocked.json()["error"] == "RATE_LIMITED"
    assert int(blocked.headers["Retry-After"]) >= 1

    # a different account from the same IP is unaffected
    await client.post(f"{AUTH}/register", json={"email": "b@x.com", "full_name": "B", "password": PASSWORD})
    ok = await client.post(f"{AUTH}/login", json={"email": "b@x.com", "password": PASSWORD})
    assert ok.status_code == 200


async def test_successful_login_resets_counter(client: AsyncClient) -> None:
    await client.post(f"{AUTH}/register", json={"email": "a@x.com", "full_name": "A", "password": PASSWORD})
    for _ in range(4):
        await client.post(f"{AUTH}/login", json={"email": "a@x.com", "password": "wrong-password"})
    ok = await client.post(f"{AUTH}/login", json={"email": "a@x.com", "password": PASSWORD})
    assert ok.status_code == 200
    for _ in range(4):
        r = await client.post(f"{AUTH}/login", json={"email": "a@x.com", "password": "wrong-password"})
        assert r.status_code == 401  # counter restarted, so no 429 yet


# ── Admin cross-workspace access ───────────────────────────────────────────


async def test_admin_can_view_another_workspace_with_header(client: AsyncClient) -> None:
    admin = await register_and_login(client, "admin@x.com")  # first user → admin
    manager = await register_and_login(client, "mgr@x.com")
    manager_id = (await client.get(f"{AUTH}/me", headers=manager)).json()["id"]
    invoice = await make_invoice(client, manager)

    own_view = await client.get(INVOICES, headers=admin)
    assert own_view.json()["total"] == 0

    cross = await client.get(INVOICES, headers={**admin, "X-Workspace-Id": str(manager_id)})
    assert cross.status_code == 200, cross.text
    assert cross.json()["total"] == 1 and cross.json()["items"][0]["id"] == invoice["id"]

    stats = await client.get(f"{INVOICES}stats", headers={**admin, "X-Workspace-Id": str(manager_id)})
    assert stats.json()["total_invoices"] == 1
    clients = await client.get(CLIENTS, headers={**admin, "X-Workspace-Id": str(manager_id)})
    assert len(clients.json()) == 1


async def test_workspace_header_rejected_for_non_admin_and_unknown_owner(client: AsyncClient) -> None:
    admin = await register_and_login(client, "admin@x.com")
    manager = await register_and_login(client, "mgr@x.com")
    admin_id = (await client.get(f"{AUTH}/me", headers=admin)).json()["id"]
    manager_id = (await client.get(f"{AUTH}/me", headers=manager)).json()["id"]

    forbidden = await client.get(INVOICES, headers={**manager, "X-Workspace-Id": str(admin_id)})
    assert forbidden.status_code == 403
    same = await client.get(INVOICES, headers={**manager, "X-Workspace-Id": str(manager_id)})
    assert same.status_code == 200  # own workspace is always fine

    unknown = await client.get(INVOICES, headers={**admin, "X-Workspace-Id": "9999"})
    assert unknown.status_code == 404

    # a member (non-owner) id is not a workspace
    member = await client.post(
        USERS, json={"email": "e@x.com", "full_name": "E", "password": PASSWORD, "role": "engineer"}, headers=manager
    )
    not_owner = await client.get(INVOICES, headers={**admin, "X-Workspace-Id": str(member.json()["id"])})
    assert not_owner.status_code == 404


# ── Status state machine + auto overdue ────────────────────────────────────


async def test_status_transitions_enforced(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    invoice = await make_invoice(client, auth_headers)
    url = f"{INVOICES}{invoice['id']}"
    assert invoice["allowed_status_transitions"] == ["cancelled", "sent"]

    skip = await client.patch(url, json={"status": "paid"}, headers=auth_headers)
    assert skip.status_code == 422 and "cannot move from 'draft' to 'paid'" in skip.json()["detail"]

    sent = await client.patch(url, json={"status": "sent"}, headers=auth_headers)
    assert sent.status_code == 200 and sent.json()["allowed_status_transitions"] == ["cancelled", "overdue", "paid"]

    back = await client.patch(url, json={"status": "draft"}, headers=auth_headers)
    assert back.status_code == 422

    paid = await client.patch(url, json={"status": "paid"}, headers=auth_headers)
    assert paid.status_code == 200 and paid.json()["allowed_status_transitions"] == []

    reopen = await client.patch(url, json={"status": "sent"}, headers=auth_headers)
    assert reopen.status_code == 422

    same = await client.patch(url, json={"status": "paid"}, headers=auth_headers)
    assert same.status_code == 422  # paid is immutable, even a no-op status write


async def test_cancelled_is_terminal_and_cannot_be_paid(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    invoice = await make_invoice(client, auth_headers)
    url = f"{INVOICES}{invoice['id']}"
    assert (await client.patch(url, json={"status": "cancelled"}, headers=auth_headers)).status_code == 200
    assert (await client.patch(url, json={"status": "paid"}, headers=auth_headers)).status_code == 422


async def test_sent_invoices_past_due_become_overdue_on_list_and_stats(
    client: AsyncClient, auth_headers: dict[str, str], db_session: AsyncSession
) -> None:
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    late = await make_invoice(client, auth_headers, issue_date=yesterday, due_date=yesterday)
    on_time = await make_invoice(client, auth_headers, issue_date=yesterday, due_date=tomorrow, a=1)
    for inv in (late, on_time):
        r = await client.patch(f"{INVOICES}{inv['id']}", json={"status": "sent"}, headers=auth_headers)
        assert r.status_code == 200

    # drafts are never auto-marked
    draft = await make_invoice(client, auth_headers, issue_date=yesterday, due_date=yesterday, b=1, c=2)

    listed = await client.get(INVOICES, headers=auth_headers)
    by_id = {i["id"]: i["status"] for i in listed.json()["items"]}
    assert by_id[late["id"]] == "overdue"
    assert by_id[on_time["id"]] == "sent"
    assert by_id[draft["id"]] == "draft"

    stats = await client.get(f"{INVOICES}stats", headers=auth_headers)
    assert stats.json()["overdue_count"] == 1
    assert stats.json()["by_status"]["sent"] == 1

    # a paid invoice that is past due is left alone
    await db_session.execute(
        update(Invoice).where(Invoice.id == late["id"]).values(status=InvoiceStatus.PAID)
    )
    await db_session.flush()
    again = await client.get(INVOICES, headers=auth_headers)
    assert {i["id"]: i["status"] for i in again.json()["items"]}[late["id"]] == "paid"


# ── Documents ──────────────────────────────────────────────────────────────


async def upload(ac: AsyncClient, headers: dict[str, str], data: bytes, name: str = "scan.png") -> dict:
    r = await ac.post("/api/v1/ocr/extract", files={"file": (name, data, "image/png")}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()


async def test_extract_stores_document_and_dedupes(
    client: AsyncClient, auth_headers: dict[str, str], fake_engine: FakeEngine
) -> None:
    data = make_png("INVOICE")
    first = await upload(client, auth_headers, data)
    assert first["document_id"] and first["duplicate"] is False
    assert first["extracted_fields"]["gstins"] == ["27AAPFU0939F1ZV"]

    second = await upload(client, auth_headers, data, name="same-bytes-other-name.png")
    assert second["document_id"] == first["document_id"] and second["duplicate"] is True

    listed = await client.get(DOCS, headers=auth_headers)
    assert listed.status_code == 200
    assert [d["id"] for d in listed.json()] == [first["document_id"]]
    row = listed.json()[0]
    assert row["status"] == "processed" and row["engine"] == "fake" and row["page_count"] == 1

    detail = await client.get(f"{DOCS}{first['document_id']}", headers=auth_headers)
    body = detail.json()
    assert "INV-77" in body["full_text"]
    assert body["extracted_fields"]["invoice_numbers"] == ["INV-77"]
    assert len(body["sha256"]) == 64

    download = await client.get(f"{DOCS}{first['document_id']}/file", headers=auth_headers)
    assert download.status_code == 200
    assert download.content == data
    assert download.headers["content-type"].startswith("image/png")


async def test_documents_are_workspace_scoped_and_role_gated(
    client: AsyncClient, auth_headers: dict[str, str], other_auth_headers: dict[str, str], fake_engine: FakeEngine
) -> None:
    doc = await upload(client, auth_headers, make_png("A"))
    doc_id = doc["document_id"]

    assert (await client.get(DOCS, headers=other_auth_headers)).json() == []
    assert (await client.get(f"{DOCS}{doc_id}", headers=other_auth_headers)).status_code == 404
    assert (await client.get(f"{DOCS}{doc_id}/file", headers=other_auth_headers)).status_code == 404
    assert (await client.delete(f"{DOCS}{doc_id}", headers=other_auth_headers)).status_code == 404

    # client-portal users have no ocr:run
    created = await client.post(CLIENTS, json={"name": "C", "email": "c@x.com"}, headers=auth_headers)
    member = await client.post(
        USERS,
        json={"email": "portal@x.com", "full_name": "P", "password": PASSWORD, "role": "client", "client_id": created.json()["id"]},
        headers=auth_headers,
    )
    assert member.status_code == 201, member.text
    portal = (await client.post(f"{AUTH}/login", json={"email": "portal@x.com", "password": PASSWORD})).json()
    portal_headers = {"Authorization": f"Bearer {portal['access_token']}"}
    assert (await client.get(DOCS, headers=portal_headers)).status_code == 403

    # engineers can upload/see documents but not delete them
    eng = await client.post(
        USERS, json={"email": "eng@x.com", "full_name": "E", "password": PASSWORD, "role": "engineer"}, headers=auth_headers
    )
    assert eng.status_code == 201
    eng_tokens = (await client.post(f"{AUTH}/login", json={"email": "eng@x.com", "password": PASSWORD})).json()
    eng_headers = {"Authorization": f"Bearer {eng_tokens['access_token']}"}
    assert len((await client.get(DOCS, headers=eng_headers)).json()) == 1
    assert (await client.delete(f"{DOCS}{doc_id}", headers=eng_headers)).status_code == 403


async def test_failed_ocr_is_recorded_and_can_be_retried(
    client: AsyncClient, auth_headers: dict[str, str], fake_engine: FakeEngine
) -> None:
    fake_engine.fail = True
    r = await client.post(
        "/api/v1/ocr/extract", files={"file": ("bad.png", make_png("X"), "image/png")}, headers=auth_headers
    )
    assert r.status_code == 503

    listed = (await client.get(DOCS, headers=auth_headers)).json()
    assert len(listed) == 1
    doc = listed[0]
    assert doc["status"] == "failed" and "OCR engine failed" in doc["error"]
    assert "engine exploded" not in doc["error"] and "engine exploded" not in r.text

    fake_engine.fail = False
    # Retry answers 202 and re-reads in the background, exactly as the upload
    # does: doing it inside the request would hold a connection and a worker
    # thread for the whole parse.
    retried = await client.post(f"{DOCS}{doc['id']}/retry", headers=auth_headers)
    assert retried.status_code == 202, retried.text
    assert retried.json()["id"] == doc["id"]
    assert retried.json()["status"] == "pending"
    assert retried.json()["error"] is None  # the previous failure is cleared, not carried over

    # The re-read itself runs in the background and, as in test_async_intake,
    # is not guaranteed to have finished by the time the client returns. What
    # this test pins down is that a failed document can be handed back to the
    # pipeline at all: it is accepted, re-queued, and its old error cleared.
    after = (await client.get(f"{DOCS}{doc['id']}", headers=auth_headers)).json()
    assert after["status"] in ("pending", "processed")
    assert after["error"] is None

    missing = await client.post(f"{DOCS}9999/retry", headers=auth_headers)
    assert missing.status_code == 404


async def test_invoice_links_to_document_and_linked_document_is_protected(
    client: AsyncClient, auth_headers: dict[str, str], fake_engine: FakeEngine
) -> None:
    doc = await upload(client, auth_headers, make_png("LINK"))
    doc_id = doc["document_id"]

    invoice = await make_invoice(client, auth_headers, document_id=doc_id, source_reference="INV-77")
    assert invoice["document_id"] == doc_id
    detail = (await client.get(f"{DOCS}{doc_id}", headers=auth_headers)).json()
    assert detail["invoice_id"] == invoice["id"]

    # the same document cannot produce a second invoice
    dup = await client.post(
        INVOICES,
        json={
            "client_id": invoice["client_id"], "issue_date": "2026-01-01", "due_date": "2099-02-01",
            "document_id": doc_id, "line_items": [{"description": "x", "quantity": 1, "unit_price": 1}],
        },
        headers=auth_headers,
    )
    assert dup.status_code == 409

    # unknown / foreign document id
    unknown = await client.post(
        INVOICES,
        json={
            "client_id": invoice["client_id"], "issue_date": "2026-01-01", "due_date": "2099-02-01",
            "document_id": 4242, "line_items": [{"description": "x", "quantity": 1, "unit_price": 1}],
        },
        headers=auth_headers,
    )
    assert unknown.status_code == 404

    locked = await client.delete(f"{DOCS}{doc_id}", headers=auth_headers)
    assert locked.status_code == 409

    # deleting the invoice unlinks the document, then it can be removed
    assert (await client.delete(f"{INVOICES}{invoice['id']}", headers=auth_headers)).status_code == 204
    assert (await client.get(f"{DOCS}{doc_id}", headers=auth_headers)).json()["invoice_id"] is None
    assert (await client.delete(f"{DOCS}{doc_id}", headers=auth_headers)).status_code == 204
    assert (await client.get(f"{DOCS}{doc_id}", headers=auth_headers)).status_code == 404
    assert (await client.get(DOCS, headers=auth_headers)).json() == []
