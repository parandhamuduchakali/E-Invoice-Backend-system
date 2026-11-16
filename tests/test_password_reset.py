"""Forgot-password flow: request link, redeem token, session revocation, limits."""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest
from httpx import AsyncClient
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core import mailer
from app.core.rate_limit import login_limiter
from app.models.password_reset import PasswordResetToken
from app.services import password_reset_service

AUTH = "/api/v1/auth"
PASSWORD = "securepassword123"
NEW_PASSWORD = "brand-new-password-9"


@pytest.fixture(autouse=True)
def reset_limiter() -> None:
    login_limiter().clear()


@pytest.fixture()
def outbox(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[mailer.Email]]:
    """Captures every email the service tries to send."""
    sent: list[mailer.Email] = []
    monkeypatch.setattr(password_reset_service, "send_email", lambda message, settings=None: sent.append(message))
    yield sent


def token_from(email: mailer.Email) -> str:
    match = re.search(r"reset-password\?token=([A-Za-z0-9_\-]+)", email.body)
    assert match, email.body
    return match.group(1)


async def register(ac: AsyncClient, email: str = "a@x.com") -> None:
    r = await ac.post(f"{AUTH}/register", json={"email": email, "full_name": "Asha", "password": PASSWORD})
    assert r.status_code == 201, r.text


async def login(ac: AsyncClient, email: str, password: str) -> dict:
    return await ac.post(f"{AUTH}/login", json={"email": email, "password": password})


async def test_forgot_password_sends_link_and_reset_works(client: AsyncClient, outbox: list[mailer.Email]) -> None:
    await register(client)
    r = await client.post(f"{AUTH}/forgot-password", json={"email": "a@x.com"}, headers={"Origin": "http://localhost:5174"})
    assert r.status_code == 202
    assert len(outbox) == 1
    assert outbox[0].to == "a@x.com"
    assert "http://localhost:5174/reset-password?token=" in outbox[0].body
    token = token_from(outbox[0])

    done = await client.post(f"{AUTH}/reset-password", json={"token": token, "new_password": NEW_PASSWORD})
    assert done.status_code == 204, done.text

    assert (await login(client, "a@x.com", PASSWORD)).status_code == 401
    assert (await login(client, "a@x.com", NEW_PASSWORD)).status_code == 200


async def test_forgot_password_never_reveals_unknown_emails(client: AsyncClient, outbox: list[mailer.Email], db_session: AsyncSession) -> None:
    r = await client.post(f"{AUTH}/forgot-password", json={"email": "nobody@x.com"})
    assert r.status_code == 202
    assert outbox == []
    assert (await db_session.execute(select(PasswordResetToken))).scalars().all() == []

    bad = await client.post(f"{AUTH}/forgot-password", json={"email": "not-an-email"})
    assert bad.status_code == 422


async def test_token_is_single_use_and_newer_request_voids_older(client: AsyncClient, outbox: list[mailer.Email]) -> None:
    await register(client)
    await client.post(f"{AUTH}/forgot-password", json={"email": "a@x.com"})
    first = token_from(outbox[0])
    await client.post(f"{AUTH}/forgot-password", json={"email": "a@x.com"})
    second = token_from(outbox[1])
    assert first != second

    voided = await client.post(f"{AUTH}/reset-password", json={"token": first, "new_password": NEW_PASSWORD})
    assert voided.status_code == 400
    assert voided.json()["error"] == "BAD_REQUEST"

    ok = await client.post(f"{AUTH}/reset-password", json={"token": second, "new_password": NEW_PASSWORD})
    assert ok.status_code == 204
    again = await client.post(f"{AUTH}/reset-password", json={"token": second, "new_password": "another-password-1"})
    assert again.status_code == 400


async def test_expired_token_is_rejected(client: AsyncClient, outbox: list[mailer.Email], db_session: AsyncSession) -> None:
    await register(client)
    await client.post(f"{AUTH}/forgot-password", json={"email": "a@x.com"})
    token = token_from(outbox[0])
    await db_session.execute(update(PasswordResetToken).values(expires_at=datetime.now(UTC) - timedelta(minutes=1)))
    await db_session.flush()

    r = await client.post(f"{AUTH}/reset-password", json={"token": token, "new_password": NEW_PASSWORD})
    assert r.status_code == 400
    assert "expired" in r.json()["detail"]


async def test_garbage_and_short_tokens(client: AsyncClient) -> None:
    assert (await client.post(f"{AUTH}/reset-password", json={"token": "x" * 40, "new_password": NEW_PASSWORD})).status_code == 400
    assert (await client.post(f"{AUTH}/reset-password", json={"token": "short", "new_password": NEW_PASSWORD})).status_code == 422
    assert (await client.post(f"{AUTH}/reset-password", json={"token": "x" * 40, "new_password": "tiny"})).status_code == 422


async def test_reset_revokes_existing_access_and_refresh_tokens(client: AsyncClient, outbox: list[mailer.Email]) -> None:
    await register(client)
    signed_in = await login(client, "a@x.com", PASSWORD)
    old = signed_in.json()
    # The JSON body hides refresh tokens by default. Save the actual cookie
    # before reset clears it, so replay tests revocation rather than absence.
    old_refresh = signed_in.cookies.get(get_settings().refresh_cookie_name)
    assert old_refresh
    headers = {"Authorization": f"Bearer {old['access_token']}"}
    assert (await client.get(f"{AUTH}/me", headers=headers)).status_code == 200

    await client.post(f"{AUTH}/forgot-password", json={"email": "a@x.com"})
    assert (await client.post(f"{AUTH}/reset-password", json={"token": token_from(outbox[0]), "new_password": NEW_PASSWORD})).status_code == 204

    revoked = await client.get(f"{AUTH}/me", headers=headers)
    assert revoked.status_code == 401
    assert "revoked" in revoked.json()["detail"]
    refreshed = await client.post(f"{AUTH}/refresh", json={"refresh_token": old_refresh})
    assert refreshed.status_code == 401
    assert "revoked" in refreshed.json()["detail"]

    fresh = (await login(client, "a@x.com", NEW_PASSWORD)).json()
    assert (await client.get(f"{AUTH}/me", headers={"Authorization": f"Bearer {fresh['access_token']}"})).status_code == 200


async def test_deactivated_account_gets_no_link(client: AsyncClient, outbox: list[mailer.Email]) -> None:
    admin_headers = None
    await register(client, "admin@x.com")
    admin_headers = {"Authorization": f"Bearer {(await login(client, 'admin@x.com', PASSWORD)).json()['access_token']}"}
    member = await client.post(
        "/api/v1/users/", json={"email": "m@x.com", "full_name": "M", "password": PASSWORD, "role": "engineer"}, headers=admin_headers
    )
    assert member.status_code == 201
    assert (await client.patch(f"/api/v1/users/{member.json()['id']}", json={"is_active": False}, headers=admin_headers)).status_code == 200

    assert (await client.post(f"{AUTH}/forgot-password", json={"email": "m@x.com"})).status_code == 202
    assert outbox == []


async def test_forgot_password_is_rate_limited(client: AsyncClient, outbox: list[mailer.Email]) -> None:
    for _ in range(5):  # LOGIN_RATE_LIMIT_ATTEMPTS=5 in conftest
        assert (await client.post(f"{AUTH}/forgot-password", json={"email": "a@x.com"})).status_code == 202
    blocked = await client.post(f"{AUTH}/forgot-password", json={"email": "a@x.com"})
    assert blocked.status_code == 429
    assert "Retry-After" in blocked.headers


async def test_console_mailer_logs_instead_of_sending(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO", logger="app.core.mailer"):
        mailer.send_email(mailer.Email(to="a@x.com", subject="Hi", body="line one\nline two"))
    assert "console backend" in caplog.text and "line two" in caplog.text
