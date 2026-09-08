"""Regression tests for the issues found in the September 2026 code review.

One test (or one focused group) per fix, named after what would break if the
fix were reverted.  See the review notes in the pull request for the original
findings; each docstring below restates the failure it locks down.
"""

from __future__ import annotations

import base64
from collections.abc import Iterator
from datetime import date, timedelta
from decimal import Decimal
from typing import Any
from urllib.parse import quote

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, update

from app.config import Settings
from app.core import gst
from app.core.ocr_engine import OcrLine, get_ocr_engine
from app.core.rate_limit import login_limiter
from app.main import app as fastapi_app
from app.models.invoice import Invoice, InvoiceStatus
from app.models.user import User
from app.services import invoice_service
from tests.conftest import register_and_login

AUTH = "/api/v1/auth"
CLIENTS = "/api/v1/clients/"
INVOICES = "/api/v1/invoices/"

def irn_for(invoice: dict, seller_gstin: str) -> str:
    """The IRN the portal would issue for this document.

    An IRN is a SHA-256 over the seller GSTIN, financial year, document type and
    document number, so a manually entered one can be checked rather than
    trusted. Tests supply the real value, as a user copying it from the portal
    would.
    """
    return gst.compute_irn(
        seller_gstin,
        gst.financial_year(invoice["issue_date"]),
        invoice.get("document_type", "INV"),
        invoice["invoice_number"],
    )

DOCS = "/api/v1/documents/"
PASSWORD = "securepassword123"

# A real, decodable 1x1 PNG — the pipeline reads it, so these tests exercise
# the storage path rather than stopping at a decode error.
PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


@pytest.fixture(autouse=True)
def _reset_limiter() -> None:
    login_limiter().clear()


class _FakeEngine:
    """Stands in for PaddleOCR so uploads reach the handler without the real stack."""

    name = "fake"

    def recognize(self, image: Any) -> list[OcrLine]:
        return [OcrLine(text="TAX INVOICE", confidence=0.9)]


@pytest.fixture()
def fake_engine() -> Iterator[None]:
    fastapi_app.dependency_overrides[get_ocr_engine] = _FakeEngine
    yield
    fastapi_app.dependency_overrides.pop(get_ocr_engine, None)


async def _client_id(ac: AsyncClient, headers: dict[str, str], email: str = "buyer@x.com") -> int:
    r = await ac.post(CLIENTS, json={"name": "Buyer", "email": email}, headers=headers)
    assert r.status_code == 201, r.text
    return int(r.json()["id"])


# ── 1. The public dev SECRET_KEY must not boot a real environment ──────────


def test_default_secret_key_rejected_outside_development() -> None:
    """Forgetting SECRET_KEY in production used to start and sign JWTs anyway."""
    assert Settings(environment="development").secret_key  # dev is still fine

    for environment in ("staging", "production"):
        with pytest.raises(ValueError, match="built-in development key"):
            Settings(environment=environment)

    # A real key of its own is accepted everywhere. Production also has to be
    # configured for a fleet (see test_production_refuses_single_process_defaults).
    strong = "x" * 48
    fleet = {"redis_url": "redis://redis:6379/0", "storage_backend": "s3", "allowed_hosts": "api.example.com"}
    assert Settings(environment="production", secret_key=strong, **fleet).secret_key == strong

    # The length floor still applies.
    with pytest.raises(ValueError, match="at least 32 characters"):
        Settings(environment="development", secret_key="too-short")


# ── 1b. Production refuses the single-process defaults ──────────────────────


def test_production_refuses_single_process_defaults() -> None:
    """The README used to *warn* that local storage, in-process OCR and the
    in-memory limiter are wrong for more than one replica. Now the app refuses
    to start that way unless told a single instance is intended."""
    strong = "x" * 48

    with pytest.raises(ValueError, match="REDIS_URL is empty"):
        Settings(environment="production", secret_key=strong, allowed_hosts="api.example.com")
    with pytest.raises(ValueError, match="STORAGE_BACKEND is 'local'"):
        Settings(
            environment="production", secret_key=strong, allowed_hosts="api.example.com",
            redis_url="redis://redis:6379/0",
        )
    # Host filtering is required outright; "*" is an explicit choice, not an omission.
    with pytest.raises(ValueError, match="ALLOWED_HOSTS is empty"):
        Settings(
            environment="production", secret_key=strong,
            redis_url="redis://redis:6379/0", storage_backend="s3",
        )
    assert Settings(
        environment="production", secret_key=strong,
        redis_url="redis://redis:6379/0", storage_backend="s3", allowed_hosts="*",
    ).hosts_list == ["*"]

    # The escape hatch: one instance, on purpose, still has to name its hosts.
    single = Settings(
        environment="production", secret_key=strong, single_instance_ok=True,
        allowed_hosts="api.example.com",
    )
    assert single.storage_backend == "local" and not single.uses_redis

    # Development is untouched — it is where the defaults are right.
    assert Settings(environment="development").storage_backend == "local"


# ── 2 & 10. Uploads cannot become active content, headers cannot be broken ──


async def test_upload_rejects_non_document_bytes(client: AsyncClient, fake_engine: None) -> None:
    """An HTML or SVG payload used to be stored and served back inline."""
    headers = await register_and_login(client, "owner@example.com")

    for name, payload in (
        ("payload.png", b"<html><script>fetch('//evil')</script></html>"),
        ("payload.svg", b"<svg xmlns='http://www.w3.org/2000/svg'><script/></svg>"),
    ):
        r = await client.post(
            "/api/v1/ocr/extract",
            files={"file": (name, payload, "image/png")},
            headers=headers,
        )
        assert r.status_code == 400, r.text
        assert "not a PDF or a supported image" in r.json()["detail"]

    # Nothing was written for a rejected upload.
    assert (await client.get(DOCS, headers=headers)).json() == []


async def test_stored_content_type_comes_from_the_bytes_not_the_client(
    client: AsyncClient, fake_engine: None
) -> None:
    """A real PNG announced as text/html must be recorded as image/png."""
    headers = await register_and_login(client, "owner@example.com")
    r = await client.post(
        "/api/v1/ocr/extract",
        files={"file": ('re"port.png', PNG_BYTES, "text/html")},
        headers=headers,
    )
    assert r.status_code == 200, r.text

    listed = (await client.get(DOCS, headers=headers)).json()
    assert len(listed) == 1
    assert listed[0]["content_type"] == "image/png"

    download = await client.get(f"{DOCS}{listed[0]['id']}/file", headers=headers)
    assert download.status_code == 200
    # Served inertly: never rendered in the caller's origin, never sniffed.
    assert download.headers["content-disposition"].startswith("attachment;")
    assert download.headers["x-content-type-options"] == "nosniff"
    assert download.headers["content-type"].startswith("image/png")


def test_content_disposition_cannot_be_broken_by_a_filename() -> None:
    """A quote in the name used to close the quoted string and add parameters."""
    from app.api.v1.endpoints.documents import content_disposition

    hostile = 'evil";annotation="x'
    header = content_disposition(hostile)

    # The name must not be able to close the quoted string and start a new
    # parameter, so the header has to parse as exactly: attachment, one quoted
    # filename, and one percent-encoded filename*.
    assert header.count('"') == 2
    prefix, quoted, rest = header.split('"', 2)
    assert prefix == "attachment; filename="
    assert quoted == "evil;annotation=x"  # inert: ';' is literal inside quotes
    encoded_marker = "; filename*=UTF-8''"
    assert rest.startswith(encoded_marker)
    assert ";" not in rest[len(encoded_marker):]

    # Control characters and CR/LF are dropped rather than folded into a header.
    assert "\r" not in content_disposition("a\r\nX-Evil: 1.png")
    assert "\n" not in content_disposition("a\r\nX-Evil: 1.png")

    # A non-ASCII name still round-trips through the RFC 5987 parameter, and
    # the ASCII fallback keeps whatever a legacy client can render.
    unicode_name = "फ़ाइल.pdf"
    header = content_disposition(unicode_name)
    assert header.endswith(quote(unicode_name, safe=""))
    assert header.count('"') == 2

    # A name with nothing usable in ASCII still yields a valid header.
    assert content_disposition("文件").startswith('attachment; filename="download"')


# ── 3. One address, one account, whatever the casing ───────────────────────


async def test_email_casing_does_not_split_accounts(client: AsyncClient) -> None:
    """Registering as Mixed@Case used to make login case-sensitive and break reset."""
    register = await client.post(
        f"{AUTH}/register",
        json={"email": "Priya@Example.COM", "full_name": "Priya", "password": PASSWORD},
    )
    assert register.status_code == 201, register.text
    assert register.json()["email"] == "priya@example.com"

    # Login works in any casing.
    for typed in ("priya@example.com", "Priya@Example.com", "  PRIYA@EXAMPLE.COM  "):
        r = await client.post(f"{AUTH}/login", json={"email": typed, "password": PASSWORD})
        assert r.status_code == 200, f"{typed} -> {r.text}"

    # The same address cannot be registered again under different casing.
    again = await client.post(
        f"{AUTH}/register",
        json={"email": "PRIYA@example.com", "full_name": "Impostor", "password": PASSWORD},
    )
    assert again.status_code == 409


async def test_forgot_password_finds_a_mixed_case_account(client: AsyncClient) -> None:
    """The reset lookup lower-cased while registration did not, so no mail was sent."""
    await client.post(
        f"{AUTH}/register",
        json={"email": "Ravi@Example.com", "full_name": "Ravi", "password": PASSWORD},
    )
    assert (
        await client.post(f"{AUTH}/forgot-password", json={"email": "RAVI@example.com"})
    ).status_code == 202

    from app.models.password_reset import PasswordResetToken
    from tests.conftest import TestSession

    async with TestSession() as session:
        tokens = (await session.execute(select(PasswordResetToken))).scalars().all()
    assert len(tokens) == 1, "no reset token was issued for a mixed-case address"


async def test_startup_normalises_legacy_email_casing() -> None:
    """Rows written before normalisation are brought in line at startup."""
    from app.services.user_service import normalise_user_emails
    from tests.conftest import TestSession

    async with TestSession() as session:
        session.add_all([
            User(email="Legacy@Example.com", full_name="L", hashed_password="x"),
            User(email="clash@example.com", full_name="A", hashed_password="x"),
            User(email="Clash@Example.com", full_name="B", hashed_password="x"),
        ])
        await session.flush()

        assert await normalise_user_emails(session) == 1

        emails = set((await session.execute(select(User.email))).scalars().all())
        assert "legacy@example.com" in emails
        # The pair that would collide is left for an operator to resolve.
        assert {"clash@example.com", "Clash@Example.com"} <= emails
        await session.rollback()


# ── 4. X-Forwarded-For is not a free pass past the rate limiter ────────────


async def test_forwarded_for_cannot_reset_the_login_limiter(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spoofing a new address per request used to make the limiter unreachable."""
    await client.post(
        f"{AUTH}/register",
        json={"email": "target@example.com", "full_name": "T", "password": PASSWORD},
    )
    attempts = login_limiter().max_attempts

    statuses = []
    for i in range(attempts + 2):
        r = await client.post(
            f"{AUTH}/login",
            json={"email": "target@example.com", "password": "wrong-password"},
            headers={"X-Forwarded-For": f"10.0.0.{i}"},
        )
        statuses.append(r.status_code)

    assert 429 in statuses, "rotating X-Forwarded-For bypassed the limiter"

    # With a trusted proxy in front, the header is honoured again.
    from app.config import get_settings

    login_limiter().clear()
    monkeypatch.setattr(get_settings(), "trust_proxy_headers", True)
    trusted = [
        (
            await client.post(
                f"{AUTH}/login",
                json={"email": "target@example.com", "password": "wrong-password"},
                headers={"X-Forwarded-For": f"10.0.0.{i}"},
            )
        ).status_code
        for i in range(attempts + 2)
    ]
    assert 429 not in trusted


# ── 5. A failed login costs the same whether or not the account exists ─────


async def test_login_hashes_even_for_an_unknown_address(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skipping bcrypt for unknown emails was a reliable enumeration oracle."""
    from app.services import auth_service

    calls: list[str] = []
    real = auth_service.verify_password

    def counting(plaintext: str, hashed: str) -> bool:
        calls.append(hashed)
        return real(plaintext, hashed)

    monkeypatch.setattr(auth_service, "verify_password", counting)

    await client.post(
        f"{AUTH}/register",
        json={"email": "known@example.com", "full_name": "K", "password": PASSWORD},
    )
    calls.clear()

    known = await client.post(f"{AUTH}/login", json={"email": "known@example.com", "password": "nope"})
    unknown = await client.post(f"{AUTH}/login", json={"email": "ghost@example.com", "password": "nope"})

    assert known.status_code == unknown.status_code == 401
    assert known.json()["detail"] == unknown.json()["detail"]
    assert len(calls) == 2, "the unknown address short-circuited before bcrypt"


# ── 6 & 12. Money is exact, and rounds the way the invoice reads ───────────


def test_pricing_is_exact_and_rounds_half_up() -> None:
    """Float arithmetic and banker's rounding both disagreed with the printed total."""
    # 0.1 + 0.2 in floats is 0.30000000000000004; three of them are not 0.30.
    pricing = invoice_service.price_item(
        quantity=3, unit_price=0.1, discount=0, gst_rate=0, default_rate=0, intra_state=False
    )
    assert pricing.amount == Decimal("0.30")
    assert isinstance(pricing.amount, Decimal)

    # round() sends 2.675 to 2.67 (banker's); an invoice reads 2.68.
    assert invoice_service.quantise(Decimal("2.675")) == Decimal("2.68")
    assert invoice_service.quantise(Decimal("2.665")) == Decimal("2.67")
    assert invoice_service.to_money(2.675) == Decimal("2.68")

    # The CGST/SGST halves always re-add to the full tax, odd paise included.
    odd = invoice_service.price_item(
        quantity=1, unit_price=100.05, discount=0, gst_rate=5, default_rate=0, intra_state=True
    )
    assert odd.cgst_amount + odd.sgst_amount == odd.igst_amount + odd.cgst_amount + odd.sgst_amount
    assert odd.total_amount == odd.taxable_value + odd.cgst_amount + odd.sgst_amount


async def test_invoice_totals_are_stored_as_exact_decimals(client: AsyncClient) -> None:
    """Totals must survive the round trip without a float artefact."""
    headers = await register_and_login(client, "owner@example.com")
    cid = await _client_id(client, headers)
    r = await client.post(
        INVOICES,
        json={
            "client_id": cid,
            "issue_date": "2026-01-01",
            "due_date": "2026-02-01",
            "tax_rate": 18,
            "line_items": [{"description": "A", "quantity": 3, "unit_price": 0.1}] * 3,
        },
        headers=headers,
    )
    assert r.status_code == 201, r.text
    body = r.json()
    # Each line is 3 x 0.10 = 0.30 exactly (floats give 0.30000000000000004),
    # and GST rounds per line: 0.30 x 18% = 0.054 -> 0.05, three times.
    assert body["subtotal"] == 0.9
    assert body["tax_amount"] == 0.15
    assert body["total"] == 1.05

    from tests.conftest import TestSession

    async with TestSession() as session:
        stored = (await session.execute(select(Invoice.total))).scalar_one()
    assert stored == Decimal("1.05")


# ── 8. The invoice sequence survives outgrowing its padding ────────────────


async def test_invoice_numbering_passes_ten_thousand(client: AsyncClient) -> None:
    """String ordering jammed the sequence forever once INV-YYYY-10000 existed."""
    headers = await register_and_login(client, "owner@example.com")
    cid = await _client_id(client, headers)
    year = date.today().year

    async def create() -> str:
        r = await client.post(
            INVOICES,
            json={
                "client_id": cid,
                "issue_date": "2026-01-01",
                "due_date": "2026-02-01",
                "line_items": [{"description": "A", "quantity": 1, "unit_price": 1}],
            },
            headers=headers,
        )
        assert r.status_code == 201, r.text
        return str(r.json()["invoice_number"])

    first = await create()
    from tests.conftest import TestSession

    # Fast-forward the sequence rather than creating 10,000 invoices.
    async with TestSession() as session:
        await session.execute(
            update(Invoice).values(invoice_number=f"INV-{year}-9999")
        )
        await session.commit()

    assert await create() == f"INV-{year}-10000"
    assert await create() == f"INV-{year}-10001"
    assert first.startswith(f"INV-{year}-")


# ── 9. A mistyped filter is a bad request, not a server fault ──────────────


async def test_unknown_status_filter_is_a_400_not_a_500(client: AsyncClient) -> None:
    """An unknown value reached SQLAlchemy's enum binder and raised LookupError."""
    headers = await register_and_login(client, "owner@example.com")

    bad = await client.get(f"{INVOICES}?status=bogus", headers=headers)
    assert bad.status_code == 400, bad.text
    assert "not a valid status" in bad.json()["detail"]

    for good in ("draft", "DRAFT", "Draft", " sent "):
        r = await client.get(f"{INVOICES}?status={good.strip()}", headers=headers)
        assert r.status_code == 200, f"{good} -> {r.text}"


# ── 14. A filed invoice is not silently restated ───────────────────────────


async def test_irn_locked_invoice_keeps_its_filed_totals(client: AsyncClient) -> None:
    """Editing notes recomputed totals, flipping CGST/SGST to IGST after the fact."""
    headers = await register_and_login(client, "seller@example.com")
    await client.patch(
        "/api/v1/users/me",
        json={
            "legal_name": "Seller Pvt Ltd", "gstin": "27AAPFU0939F1ZV", "address1": "1 Road",
            "location": "Mumbai", "pincode": "400001", "state_code": "27",
        },
        headers=headers,
    )
    created = await client.post(
        CLIENTS,
        json={
            "name": "Buyer", "email": "b@x.com", "gstin": "27AAACR5055K1Z7", "legal_name": "Buyer Ltd",
            "address": "2 Road", "city": "Pune", "zip_code": "411001", "state_code": "27",
        },
        headers=headers,
    )
    cid = created.json()["id"]

    invoice = (await client.post(
        INVOICES,
        json={
            "client_id": cid, "issue_date": "2026-01-01", "due_date": "2026-02-01", "tax_rate": 18,
            "line_items": [{"description": "A", "hsn_code": "998314", "quantity": 1, "unit_price": 1000}],
        },
        headers=headers,
    )).json()
    assert invoice["cgst_amount"] == 90.0 and invoice["igst_amount"] == 0.0

    recorded = await client.post(
        f"{INVOICES}{invoice['id']}/irn",
        json={
            "irn": irn_for(invoice, "27AAPFU0939F1ZV"),
            "ack_no": "112",
            "ack_date": "2026-01-02 10:00:00",
        },
        headers=headers,
    )
    assert recorded.status_code == 200, recorded.text

    # The buyer moves state after the document was filed.
    await client.patch(f"{CLIENTS}{cid}", json={"state_code": "29", "place_of_supply": "29"}, headers=headers)

    edited = await client.patch(
        f"{INVOICES}{invoice['id']}", json={"notes": "Filed with the IRP."}, headers=headers
    )
    assert edited.status_code == 200, edited.text
    body = edited.json()
    assert body["notes"] == "Filed with the IRP."
    assert body["cgst_amount"] == 90.0, "an IRP-registered invoice was restated"
    assert body["igst_amount"] == 0.0
    assert body["total"] == invoice["total"]


# ── 15. Reads do not write on every request ────────────────────────────────


async def test_overdue_sweep_runs_once_a_day_per_workspace(client: AsyncClient) -> None:
    """Every list and stats call issued an UPDATE, so no GET was ever read-only."""
    headers = await register_and_login(client, "owner@example.com")
    cid = await _client_id(client, headers)
    yesterday = (date.today() - timedelta(days=1)).isoformat()

    created = (await client.post(
        INVOICES,
        json={
            "client_id": cid, "issue_date": yesterday, "due_date": yesterday,
            "line_items": [{"description": "A", "quantity": 1, "unit_price": 10}],
        },
        headers=headers,
    )).json()
    await client.patch(f"{INVOICES}{created['id']}", json={"status": "sent"}, headers=headers)

    invoice_service.reset_overdue_cache()

    listed = await client.get(INVOICES, headers=headers)
    assert listed.json()["items"][0]["status"] == "overdue", "the first read must still sweep"

    from tests.conftest import TestSession

    async with TestSession() as session:
        owner_id = (await session.execute(select(User.id).where(User.email == "owner@example.com"))).scalar_one()
        # A second sweep the same day is skipped outright.
        assert await invoice_service.refresh_overdue(session, owner_id) == 0
        # ...and `force` still works for a caller that needs it.
        await session.execute(
            update(Invoice).where(Invoice.id == created["id"]).values(status=InvoiceStatus.SENT)
        )
        await session.flush()
        assert await invoice_service.refresh_overdue(session, owner_id, force=True) == 1
        await session.rollback()


# ── 11. The SPA fallback does not swallow unmatched API paths ──────────────


async def test_spa_fallback_leaves_api_404s_as_json(tmp_path) -> None:
    """With the frontend mounted, /api/v1/nope returned 200 and an HTML page."""
    from fastapi import FastAPI

    from app.api.v1.router import router as api_router
    from app.exceptions import register_exception_handlers
    from app.main import mount_frontend

    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>app</title>", encoding="utf-8")

    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(api_router)
    assert mount_frontend(app, str(dist)) is True

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        # A client-side route still gets the shell.
        page = await ac.get("/invoices/12")
        assert page.status_code == 200 and "<!doctype html>" in page.text

        for path in ("/api/v1/nope", "/api/v1/invoices/not-a-route/x"):
            missing = await ac.get(path)
            assert missing.status_code == 404, f"{path} -> {missing.status_code}"
            assert missing.headers["content-type"].startswith("application/json")
            assert missing.json()["error"] == "NOT_FOUND"
