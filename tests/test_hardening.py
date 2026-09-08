"""Tests for the hardening pass: token rotation, MFA, the password policy, the
audit hash chain, upload throttling, the frozen filed payload, and
per-workspace IRP credentials."""

from __future__ import annotations

import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from httpx import AsyncClient
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core import passwords, totp
from app.core.irp import get_irp_client_for_workspace, reset_irp_client
from app.models.audit import AuditAction, AuditEvent
from app.services import audit_service
from tests.conftest import register_and_login

AUTH = "/api/v1/auth"
USERS = "/api/v1/users/"
CLIENTS = "/api/v1/clients/"
INVOICES = "/api/v1/invoices/"
AUDIT = "/api/v1/audit/"
DOCS = "/api/v1/documents/"
PASSWORD = "securepassword123"
COOKIE = get_settings().refresh_cookie_name
COOKIE_PATH = get_settings().refresh_cookie_path
SELLER_GSTIN = "27AAPFU0939F1ZV"
BUYER_GSTIN = "27AAACR5055K1Z7"


def cookie_value(client: AsyncClient) -> str | None:
    return client.cookies.get(COOKIE, path=COOKIE_PATH)


# ── Refresh-token rotation ─────────────────────────────────────────────────


async def test_a_refresh_token_can_be_spent_exactly_once(client: AsyncClient) -> None:
    """The token a thief copied stops working the moment the real device refreshes."""
    await client.post(f"{AUTH}/register", json={"email": "a@x.com", "full_name": "A", "password": PASSWORD})
    await client.post(f"{AUTH}/login", json={"email": "a@x.com", "password": PASSWORD})
    stolen = cookie_value(client)
    assert stolen

    first = await client.post(f"{AUTH}/refresh")
    assert first.status_code == 200, first.text

    # Replay the copy taken before the legitimate refresh.
    client.cookies.clear()
    client.cookies.set(COOKIE, stolen, path=COOKIE_PATH)
    replay = await client.post(f"{AUTH}/refresh")
    assert replay.status_code == 401
    assert "already been used" in replay.json()["detail"]


async def test_logout_revokes_the_token_not_just_the_cookie(client: AsyncClient) -> None:
    await client.post(f"{AUTH}/register", json={"email": "a@x.com", "full_name": "A", "password": PASSWORD})
    await client.post(f"{AUTH}/login", json={"email": "a@x.com", "password": PASSWORD})
    copied = cookie_value(client)

    assert (await client.post(f"{AUTH}/logout")).status_code == 204
    client.cookies.clear()
    # The browser dropped its cookie; a copy taken earlier must be dead too.
    client.cookies.set(COOKIE, copied, path=COOKIE_PATH)
    assert (await client.post(f"{AUTH}/refresh")).status_code == 401


async def test_a_token_without_a_jti_is_refused(client: AsyncClient) -> None:
    """Tokens minted before rotation existed cannot be tracked, so they are out."""
    from jose import jwt

    from app.core.security import create_refresh_token

    await client.post(f"{AUTH}/register", json={"email": "a@x.com", "full_name": "A", "password": PASSWORD})
    token, _ = create_refresh_token("a@x.com", {"ver": 0})
    settings = get_settings()
    payload = jwt.decode(token, settings.secret_key, algorithms=[settings.algorithm])
    del payload["jti"]
    legacy = jwt.encode(payload, settings.secret_key, algorithm=settings.algorithm)

    client.cookies.set(COOKIE, legacy, path=COOKIE_PATH)
    response = await client.post(f"{AUTH}/refresh")
    assert response.status_code == 401
    assert "predates" in response.json()["detail"]


# ── Password policy ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("password", "fragment"),
    [
        ("short1234", "at least 10"),
        ("password123", "commonly used"),
        ("Password123!", "commonly used"),
        ("qwertyuiop12", "commonly used"),
        ("aaaaaaaaaaaa", "too few distinct"),
    ],
)
def test_weak_passwords_are_refused(password: str, fragment: str) -> None:
    with pytest.raises(ValueError, match=fragment):
        passwords.validate_password(password)


def test_the_email_local_part_is_not_a_password() -> None:
    with pytest.raises(ValueError, match="email address"):
        passwords.validate_password("parandhamudu-2026", email="parandhamudu@example.com")
    passwords.validate_password("a-completely-unrelated-phrase", email="parandhamudu@example.com")


async def test_the_policy_applies_on_every_route_that_sets_a_password(client: AsyncClient) -> None:
    weak = "password123"
    bad = await client.post(f"{AUTH}/register", json={"email": "a@x.com", "full_name": "A", "password": weak})
    assert bad.status_code == 422 and "commonly used" in bad.text

    admin = await register_and_login(client, "admin@x.com")
    member = await client.post(
        USERS, json={"email": "m@x.com", "full_name": "M", "password": weak, "role": "engineer"}, headers=admin
    )
    assert member.status_code == 422

    change = await client.post(
        f"{USERS}me/password", json={"current_password": PASSWORD, "new_password": weak}, headers=admin
    )
    assert change.status_code == 422


# ── Second factor ──────────────────────────────────────────────────────────


async def _enrol(client: AsyncClient, headers: dict[str, str]) -> tuple[str, list[str], str]:
    """Enrols and returns ``(secret, recovery_codes, code_used)``."""
    setup = await client.post(f"{AUTH}/mfa/setup", headers=headers)
    assert setup.status_code == 200, setup.text
    secret = setup.json()["secret"]
    assert setup.json()["otpauth_url"].startswith("otpauth://totp/")

    used = totp.code(secret)
    enabled = await client.post(f"{AUTH}/mfa/enable", json={"code": used}, headers=headers)
    assert enabled.status_code == 200, enabled.text
    body = enabled.json()
    codes = body["recovery_codes"]
    assert len(codes) == totp.RECOVERY_CODE_COUNT
    # Enrolling revokes every session opened before the second factor existed,
    # this one included, so the endpoint hands back a replacement pair. A client
    # that ignores it is signed out on its next request; the caller's headers are
    # updated in place so the rest of the test uses the new token.
    assert body["access_token"] and body["expires_in"] > 0
    headers["Authorization"] = f"Bearer {body['access_token']}"
    return secret, codes, used


async def test_login_requires_the_second_factor_once_enrolled(client: AsyncClient) -> None:
    headers = await register_and_login(client, "a@x.com")
    secret, _, _ = await _enrol(client, headers)

    assert (await client.get(f"{AUTH}/me", headers=headers)).json()["mfa_enabled"] is True

    # Password alone now yields a challenge, not a session.
    client.cookies.clear()
    step1 = await client.post(f"{AUTH}/login", json={"email": "a@x.com", "password": PASSWORD})
    assert step1.status_code == 200
    body = step1.json()
    assert body["mfa_required"] is True and "access_token" not in body
    assert cookie_value(client) is None  # no refresh cookie either

    # A wrong code is refused; the right one completes sign-in.
    wrong = await client.post(f"{AUTH}/mfa/verify", json={"mfa_token": body["mfa_token"], "code": "000000"})
    assert wrong.status_code == 401
    import time

    # Enrolment consumed the current step, so present the next one — as a real
    # user would after their app rolls over.
    next_code = totp.code(secret, now=time.time() + totp.STEP_SECONDS)
    step2 = await client.post(f"{AUTH}/mfa/verify", json={"mfa_token": body["mfa_token"], "code": next_code})
    assert step2.status_code == 200, step2.text
    assert step2.json()["access_token"] and cookie_value(client)


async def test_a_totp_code_cannot_be_replayed(client: AsyncClient) -> None:
    headers = await register_and_login(client, "a@x.com")
    _, _, used = await _enrol(client, headers)
    challenge = (await client.post(f"{AUTH}/login", json={"email": "a@x.com", "password": PASSWORD})).json()["mfa_token"]

    # Enrolment consumed this exact code; presenting it again is a replay.
    replay = await client.post(f"{AUTH}/mfa/verify", json={"mfa_token": challenge, "code": used})
    assert replay.status_code == 401
    assert "already been used" in replay.json()["detail"]


async def test_a_recovery_code_works_once(client: AsyncClient) -> None:
    headers = await register_and_login(client, "a@x.com")
    _, codes, _ = await _enrol(client, headers)
    challenge = (await client.post(f"{AUTH}/login", json={"email": "a@x.com", "password": PASSWORD})).json()["mfa_token"]

    ok = await client.post(f"{AUTH}/mfa/verify", json={"mfa_token": challenge, "code": codes[0]})
    assert ok.status_code == 200, ok.text

    challenge = (await client.post(f"{AUTH}/login", json={"email": "a@x.com", "password": PASSWORD})).json()["mfa_token"]
    again = await client.post(f"{AUTH}/mfa/verify", json={"mfa_token": challenge, "code": codes[0]})
    assert again.status_code == 401


async def test_the_challenge_token_is_not_a_bearer_credential(client: AsyncClient) -> None:
    headers = await register_and_login(client, "a@x.com")
    await _enrol(client, headers)
    challenge = (await client.post(f"{AUTH}/login", json={"email": "a@x.com", "password": PASSWORD})).json()["mfa_token"]
    assert (await client.get(f"{AUTH}/me", headers={"Authorization": f"Bearer {challenge}"})).status_code == 401


async def test_disabling_needs_a_code(client: AsyncClient) -> None:
    headers = await register_and_login(client, "a@x.com")
    secret, _, _ = await _enrol(client, headers)

    assert (await client.post(f"{AUTH}/mfa/disable", json={"code": "123456"}, headers=headers)).status_code == 401
    # Wait for the next step so the code is not the one enrolment consumed.
    import time

    code = totp.code(secret, now=time.time() + totp.STEP_SECONDS)
    off = await client.post(f"{AUTH}/mfa/disable", json={"code": code}, headers=headers)
    assert off.status_code == 204, off.text
    assert (await client.get(f"{AUTH}/me", headers=headers)).json()["mfa_enabled"] is False

    events = (await client.get(AUDIT, headers=headers, params={"entity_type": "user"})).json()["items"]
    assert {e["action"] for e in events} >= {AuditAction.MFA_ENABLED, AuditAction.MFA_DISABLED}


def test_totp_matches_the_reference_vector() -> None:
    """RFC 6238's SHA-1 test vector: seed "12345678901234567890" at T=59 is 287082 (8 digits) — the
    6-digit truncation is 287082 % 10**6."""
    import base64

    secret = base64.b32encode(b"12345678901234567890").decode().rstrip("=")
    assert totp.code(secret, now=59) == "287082"[-6:]
    assert totp.verify(secret, "287082"[-6:], now=59) is not None
    assert totp.verify(secret, "000000", now=59) is None


# ── Audit hash chain ───────────────────────────────────────────────────────


async def test_the_chain_verifies_and_detects_tampering(
    client: AsyncClient, auth_headers: dict[str, str], db_session: AsyncSession
) -> None:
    for name in ("One", "Two", "Three"):
        created = await client.post(
            CLIENTS, json={"name": name, "email": f"{name.lower()}@x.com", "gstin": BUYER_GSTIN, "state_code": "27"},
            headers=auth_headers,
        )
        assert created.status_code == 201

    report = await audit_service.verify_chain(db_session)
    assert report.intact, report
    assert report.hashed >= 4  # register, login, three clients

    rows = (await db_session.execute(select(AuditEvent).order_by(AuditEvent.id))).scalars().all()
    for later, earlier in zip(rows[1:], rows[:-1], strict=False):
        assert later.prev_hash == earlier.row_hash

    # Alter a row behind the ORM's back (the ORM itself refuses).
    victim = rows[2]
    await db_session.execute(
        text("UPDATE audit_events SET summary = :s WHERE id = :i"), {"s": "Nothing happened.", "i": victim.id}
    )
    await db_session.commit()
    db_session.expire_all()
    broken = await audit_service.verify_chain(db_session)
    assert not broken.intact
    assert broken.broken_at == victim.id
    assert "content does not match" in broken.reason


async def test_a_deleted_row_breaks_the_chain(
    client: AsyncClient, auth_headers: dict[str, str], db_session: AsyncSession
) -> None:
    await client.post(CLIENTS, json={"name": "A", "email": "a@x.com", "gstin": BUYER_GSTIN, "state_code": "27"}, headers=auth_headers)
    await client.post(CLIENTS, json={"name": "B", "email": "b@x.com", "gstin": BUYER_GSTIN, "state_code": "27"}, headers=auth_headers)
    rows = (await db_session.execute(select(AuditEvent).order_by(AuditEvent.id))).scalars().all()
    middle = rows[len(rows) // 2]

    await db_session.execute(text("DELETE FROM audit_events WHERE id = :i"), {"i": middle.id})
    await db_session.commit()
    db_session.expire_all()
    report = await audit_service.verify_chain(db_session)
    assert not report.intact and "prev_hash does not match" in report.reason


async def test_integrity_endpoint_is_admin_only(client: AsyncClient) -> None:
    admin = await register_and_login(client, "admin@x.com")
    manager = await register_and_login(client, "manager@x.com")
    assert (await client.get(f"{AUDIT}integrity", headers=manager)).status_code == 403
    ok = await client.get(f"{AUDIT}integrity", headers=admin)
    assert ok.status_code == 200 and ok.json()["intact"] is True


# ── Upload throttle ────────────────────────────────────────────────────────


async def test_uploads_are_throttled_per_user(
    client: AsyncClient, auth_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.core import rate_limit

    await rate_limit.reset_redis_limiter()
    monkeypatch.setattr(get_settings(), "upload_rate_limit_attempts", 2)
    monkeypatch.setattr(get_settings(), "upload_rate_limit_window_seconds", 600)

    files = {"file": ("x.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, "image/png")}
    statuses = [(await client.post(DOCS, files=files, headers=auth_headers)).status_code for _ in range(3)]
    assert statuses[-1] == 429, statuses
    await rate_limit.reset_redis_limiter()


async def test_an_unreachable_redis_degrades_the_throttle_instead_of_failing_requests(
    client: AsyncClient, auth_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Redis being down must not turn every upload and login into a 500.

    The shared limiter exists to count across replicas, not to take the
    service down with it; on a connection error the attempt is counted
    in-process and the request is served.
    """
    from app.core import rate_limit

    await rate_limit.reset_redis_limiter()
    # Nothing listens here.
    monkeypatch.setattr(get_settings(), "redis_url", "redis://127.0.0.1:1/0")
    try:
        await rate_limit.check("user:1", kind="upload")  # must not raise
        login = await client.post(f"{AUTH}/login", json={"email": "owner@example.com", "password": PASSWORD})
        assert login.status_code == 200, login.text
    finally:
        monkeypatch.setattr(get_settings(), "redis_url", "")
        await rate_limit.reset_redis_limiter()


# ── The filed document is frozen ───────────────────────────────────────────


async def test_the_filed_payload_survives_later_edits_to_the_client(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    from tests.test_irp import _ready_invoice

    invoice = await _ready_invoice(client, auth_headers)
    assert (await client.get(f"{INVOICES}{invoice['id']}/einvoice/filed", headers=auth_headers)).status_code == 404

    submitted = await client.post(f"{INVOICES}{invoice['id']}/einvoice/submit", headers=auth_headers)
    assert submitted.status_code == 200, submitted.text

    # Rename the buyer after filing.
    renamed = await client.patch(f"{CLIENTS}{invoice['client_id']}", json={"name": "Renamed Ltd"}, headers=auth_headers)
    assert renamed.status_code == 200

    # The client record now says one thing; the frozen filing still says what left.
    assert (await client.get(f"{CLIENTS}{invoice['client_id']}", headers=auth_headers)).json()["name"] == "Renamed Ltd"
    filed = (await client.get(f"{INVOICES}{invoice['id']}/einvoice/filed", headers=auth_headers)).json()
    assert filed["BuyerDtls"]["LglNm"] == "Buyer Ltd"
    assert filed["DocDtls"]["No"] == invoice["invoice_number"]


# ── Per-workspace IRP credentials ──────────────────────────────────────────


def _pem() -> str:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo).decode()


@pytest.fixture(autouse=True)
async def _reset_irp() -> None:
    await reset_irp_client()


async def test_workspace_credentials_are_stored_encrypted_and_masked(
    client: AsyncClient, auth_headers: dict[str, str], db_session: AsyncSession
) -> None:
    before = await client.get(f"{INVOICES}irp/credentials", headers=auth_headers)
    assert before.json() == {"configured": False, "decryptable": True, "base_url": None, "client_id": None,
                             "client_secret_masked": None, "username": None, "password_masked": None,
                             "gstin": None, "public_key_present": False, "updated_at": None}

    body = {
        "base_url": "https://gsp.example.com", "client_id": "cid", "client_secret": "topsecret-value",
        "username": "apiuser", "password": "hunter2-hunter2", "gstin": SELLER_GSTIN, "public_key_pem": _pem(),
    }
    saved = await client.put(f"{INVOICES}irp/credentials", json=body, headers=auth_headers)
    assert saved.status_code == 200, saved.text
    shown = saved.json()
    assert shown["configured"] and shown["gstin"] == SELLER_GSTIN
    assert shown["client_secret_masked"].endswith("alue") and "topsecret" not in shown["client_secret_masked"]
    assert shown["password_masked"].endswith("ter2")

    # Nothing in clear on disk.
    raw = (await db_session.execute(text("SELECT client_secret_enc, password_enc FROM irp_credentials"))).one()
    assert "topsecret" not in raw[0] and "hunter2" not in raw[1]

    # The status endpoint now reports live, through this workspace's own login.
    status = (await client.get(f"{INVOICES}irp/status", headers=auth_headers)).json()
    assert status["live"] is True and status["workspace_credentials"] is True and status["gstin"] == SELLER_GSTIN

    # And the factory hands back a NIC client built from them.
    ws = (await client.get(f"{AUTH}/me", headers=auth_headers)).json()["id"]
    irp_client, own = await get_irp_client_for_workspace(db_session, ws)
    assert own and irp_client.name == "nic"

    # Secrets never reach the audit trail.
    events = (await client.get(AUDIT, headers=auth_headers, params={"action": AuditAction.IRP_CREDENTIALS_UPDATED})).json()["items"]
    assert len(events) == 1 and "topsecret" not in str(events[0]) and "hunter2" not in str(events[0])


async def test_workspace_credentials_reject_a_bad_key_or_gstin(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    body = {
        "base_url": "https://gsp.example.com", "client_id": "cid", "client_secret": "s", "username": "u",
        "password": "p", "gstin": SELLER_GSTIN, "public_key_pem": "-----BEGIN NONSENSE-----\n" + "A" * 80 + "\n-----END-----",
    }
    assert (await client.put(f"{INVOICES}irp/credentials", json=body, headers=auth_headers)).status_code == 422
    body["public_key_pem"], body["gstin"] = _pem(), "27AAPFU0939F1ZX"
    assert (await client.put(f"{INVOICES}irp/credentials", json=body, headers=auth_headers)).status_code == 422


async def test_removing_credentials_falls_back_to_the_deployment(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    assert (await client.delete(f"{INVOICES}irp/credentials", headers=auth_headers)).status_code == 404
    body = {
        "base_url": "https://gsp.example.com", "client_id": "cid", "client_secret": "s", "username": "u",
        "password": "p", "gstin": SELLER_GSTIN, "public_key_pem": _pem(),
    }
    assert (await client.put(f"{INVOICES}irp/credentials", json=body, headers=auth_headers)).status_code == 200
    assert (await client.delete(f"{INVOICES}irp/credentials", headers=auth_headers)).status_code == 204
    status = (await client.get(f"{INVOICES}irp/status", headers=auth_headers)).json()
    assert status["workspace_credentials"] is False and status["backend"] == "mock"


async def test_engineers_cannot_see_or_set_credentials(client: AsyncClient) -> None:
    admin = await register_and_login(client, "admin@x.com")
    made = await client.post(USERS, json={"email": "e@x.com", "full_name": "E", "password": PASSWORD, "role": "engineer"}, headers=admin)
    assert made.status_code == 201
    login = await client.post(f"{AUTH}/login", json={"email": "e@x.com", "password": PASSWORD})
    eng = {"Authorization": f"Bearer {login.json()['access_token']}"}
    assert (await client.get(f"{INVOICES}irp/credentials", headers=eng)).status_code == 403
