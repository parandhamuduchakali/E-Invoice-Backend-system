"""Regressions for account identity, credential revocation and browser sessions."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import get_settings
from app.core import rate_limit, totp
from app.core.permissions import scoped_client_id
from app.core.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from app.database import Base
from app.exceptions import (
    AuthenticationError,
    BadRequestError,
    InvalidTokenError,
    PermissionDeniedError,
)
from app.models.password_reset import PasswordResetToken
from app.models.user import User, UserRole
from app.schemas.user import UserRegisterRequest
from app.services import auth_service, password_reset_service, user_service
from tests.conftest import register_and_login

AUTH = "/api/v1/auth"
PASSWORD = "securepassword123"
NEW_PASSWORD = "a-replacement-phrase-2026"


@pytest.fixture(autouse=True)
def reset_limiter() -> None:
    rate_limit.login_limiter().clear()


async def test_email_reuse_cannot_transfer_access_or_refresh_sessions(client: AsyncClient) -> None:
    headers = await register_and_login(client, "reusable@example.com")
    original_id = (await client.get(f"{AUTH}/me", headers=headers)).json()["id"]
    refresh = client.cookies.get(get_settings().refresh_cookie_name)
    assert (await client.patch(
        "/api/v1/users/me", json={"email": "changed@example.com"}, headers=headers,
    )).status_code == 200
    replacement = await client.post(f"{AUTH}/register", json={
        "email": "reusable@example.com", "full_name": "Different account", "password": PASSWORD,
    })
    assert replacement.status_code == 201
    assert replacement.json()["id"] != original_id

    # Email is display metadata in a session; immutable uid identifies its owner.
    me = await client.get(f"{AUTH}/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["id"] == original_id
    assert me.json()["email"] == "changed@example.com"
    rotated = await client.post(f"{AUTH}/refresh", json={"refresh_token": refresh})
    assert rotated.status_code == 200
    me = await client.get(f"{AUTH}/me", headers={
        "Authorization": f"Bearer {rotated.json()['access_token']}",
    })
    assert me.json()["id"] == original_id


async def test_email_only_legacy_token_is_rejected(client: AsyncClient) -> None:
    await register_and_login(client, "legacy@example.com")
    token, _ = create_access_token("legacy@example.com", {"ver": 0})
    assert (await client.get(f"{AUTH}/me", headers={
        "Authorization": f"Bearer {token}",
    })).status_code == 401


@pytest.mark.parametrize("route", ["refresh", "logout"])
@pytest.mark.parametrize("origin", ["https://untrusted.example", "null"])
async def test_foreign_origin_cannot_spend_refresh_cookie(
    client: AsyncClient, route: str, origin: str,
) -> None:
    await register_and_login(client, "owner@example.com")
    rejected = await client.post(f"{AUTH}/{route}", headers={"Origin": origin})
    assert rejected.status_code == 403
    assert "set-cookie" not in rejected.headers
    # The rejected request did not rotate or revoke the victim's token.
    assert (await client.post(f"{AUTH}/refresh")).status_code == 200


async def test_trusted_frontend_can_refresh_cookie(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    await register_and_login(client, "owner@example.com")
    monkeypatch.setattr(get_settings(), "frontend_url", "https://frontend.example/app")
    response = await client.post(f"{AUTH}/refresh", headers={"Origin": "https://frontend.example"})
    assert response.status_code == 200


async def test_missing_origin_cross_site_fetch_is_rejected(client: AsyncClient) -> None:
    await register_and_login(client, "owner@example.com")
    response = await client.post(f"{AUTH}/refresh", headers={"Sec-Fetch-Site": "cross-site"})
    assert response.status_code == 403


async def test_reset_link_never_reflects_host_header(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    destinations: list[str] = []

    async def capture(db: AsyncSession, email: str, base_url: str) -> None:
        destinations.append(base_url)

    monkeypatch.setattr(password_reset_service, "request_reset", capture)
    monkeypatch.setattr(get_settings(), "frontend_url", "")
    response = await client.post(f"{AUTH}/forgot-password", json={"email": "owner@example.com"},
                                 headers={"Host": "attacker.example"})
    assert response.status_code == 202
    assert destinations
    assert "attacker.example" not in destinations[0]


async def test_revoked_mfa_challenge_cannot_open_new_session(
    client: AsyncClient, db_session: AsyncSession,
) -> None:
    await register_and_login(client, "owner@example.com")
    user = (await db_session.execute(select(User))).scalar_one()
    recovery = "abcd-1234-abcd-1234"
    user.mfa_enabled = True
    user.mfa_recovery_hashes = [totp.hash_recovery_code(recovery)]
    await db_session.flush()
    challenge, _ = auth_service.mfa_service.issue_challenge(user)
    user.token_version += 1  # password reset, password change, or compromise response
    await db_session.flush()
    response = await client.post(f"{AUTH}/mfa/verify", json={
        "mfa_token": challenge, "code": recovery,
    })
    assert response.status_code == 401
    assert "revoked" in response.json()["detail"]
    assert len(user.mfa_recovery_hashes) == 1


async def test_password_change_invalidates_pending_reset_link(
    client: AsyncClient, db_session: AsyncSession,
) -> None:
    headers = await register_and_login(client, "owner@example.com")
    user = (await db_session.execute(select(User))).scalar_one()
    token = "a" * 43
    db_session.add(PasswordResetToken(
        user_id=user.id, token_hash=password_reset_service._hash(token),
        expires_at=datetime.now(UTC) + timedelta(minutes=10),
    ))
    await db_session.flush()
    changed = await client.post("/api/v1/users/me/password", headers=headers, json={
        "current_password": PASSWORD, "new_password": NEW_PASSWORD,
    })
    assert changed.status_code == 200
    response = await client.post(f"{AUTH}/reset-password", json={
        "token": token, "new_password": "a-stolen-link-phrase-2026",
    })
    assert response.status_code == 400


async def test_member_update_cannot_bypass_own_password_verification(client: AsyncClient) -> None:
    headers = await register_and_login(client, "owner@example.com")
    user_id = (await client.get(f"{AUTH}/me", headers=headers)).json()["id"]
    response = await client.patch(f"/api/v1/users/{user_id}", headers=headers,
                                  json={"password": NEW_PASSWORD})
    assert response.status_code == 403
    login = await client.post(f"{AUTH}/login", json={
        "email": "owner@example.com", "password": PASSWORD,
    })
    assert login.status_code == 200


async def test_reactivation_does_not_restore_old_sessions(client: AsyncClient) -> None:
    admin = await register_and_login(client, "admin@example.com")
    member = await client.post("/api/v1/users/", headers=admin, json={
        "email": "member@example.com", "full_name": "Member", "password": PASSWORD,
        "role": "engineer",
    })
    member_id = member.json()["id"]
    signed_in = await client.post(f"{AUTH}/login", json={
        "email": "member@example.com", "password": PASSWORD,
    })
    old = {"Authorization": f"Bearer {signed_in.json()['access_token']}"}
    for active in (False, True):
        updated = await client.patch(f"/api/v1/users/{member_id}", headers=admin,
                                     json={"is_active": active})
        assert updated.status_code == 200
    assert (await client.get(f"{AUTH}/me", headers=old)).status_code == 401


@pytest.mark.parametrize("password", ["xYz9" * 20, "aB3\u00e9" * 15])
async def test_bcrypt_overlong_password_has_controlled_response(
    client: AsyncClient, password: str,
) -> None:
    registered = await client.post(f"{AUTH}/register", json={
        "email": "owner@example.com", "full_name": "Owner", "password": password,
    })
    assert registered.status_code == 422
    await register_and_login(client, "owner@example.com")
    response = await client.post(f"{AUTH}/login", json={
        "email": "owner@example.com", "password": password,
    })
    assert response.status_code == 401
    assert not verify_password(password, hash_password(PASSWORD))


def test_signed_token_without_expiry_is_rejected() -> None:
    settings = get_settings()
    token = jwt.encode({"sub": "owner@example.com", "iat": datetime.now(UTC), "type": "access"},
                       settings.secret_key, algorithm=settings.algorithm)
    with pytest.raises(InvalidTokenError):
        decode_access_token(token)


def test_unbound_client_account_cannot_expand_to_entire_workspace() -> None:
    user = User(role=UserRole.CLIENT, client_id=None)
    with pytest.raises(PermissionDeniedError):
        scoped_client_id(user)


async def test_null_role_cannot_remove_portal_client_scope(client: AsyncClient) -> None:
    admin = await register_and_login(client, "admin@example.com")
    buyer = await client.post("/api/v1/clients/", headers=admin,
                              json={"name": "Buyer", "email": "buyer@example.com"})
    assert buyer.status_code == 201
    client_id = buyer.json()["id"]
    member = await client.post("/api/v1/users/", headers=admin, json={
        "email": "portal@example.com", "full_name": "Portal", "password": PASSWORD,
        "role": "client", "client_id": client_id,
    })
    assert member.status_code == 201
    updated = await client.patch(f"/api/v1/users/{member.json()['id']}", headers=admin,
                                 json={"role": None})
    assert updated.status_code == 200
    assert updated.json()["role"] == "client"
    assert updated.json()["client_id"] == client_id


async def test_concurrent_redemption_has_one_winner(tmp_path) -> None:
    """Use distinct connections and real concurrent requests, never the app DB."""
    engine = create_async_engine(f"sqlite+aiosqlite:///{(tmp_path / 'reset-race.db').as_posix()}")
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    token = "a" * 43
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with sessions() as session:
            user = User(email="race@example.com", full_name="Race", hashed_password=hash_password(PASSWORD))
            session.add(user)
            await session.flush()
            session.add(PasswordResetToken(
                user_id=user.id, token_hash=password_reset_service._hash(token),
                expires_at=datetime.now(UTC) + timedelta(minutes=10),
            ))
            await session.commit()

        async def redeem(password: str) -> bool:
            async with sessions() as session:
                try:
                    await password_reset_service.reset_password(session, token, password)
                    await session.commit()
                    return True
                except BadRequestError:
                    await session.rollback()
                    return False

        winners = await asyncio.gather(redeem(NEW_PASSWORD), redeem("another-new-phrase-2026"))
        assert sorted(winners) == [False, True]
        async with sessions() as session:
            user = (await session.execute(select(User))).scalar_one()
            assert user.token_version == 1
    finally:
        await engine.dispose()


async def test_concurrent_mfa_recovery_has_one_winner(tmp_path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{(tmp_path / 'mfa-race.db').as_posix()}")
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    recovery = "abcd-1234-abcd-1234"
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with sessions() as session:
            user = User(
                email="race@example.com", full_name="Race", hashed_password=hash_password(PASSWORD),
                mfa_enabled=True, mfa_recovery_hashes=[totp.hash_recovery_code(recovery)],
            )
            session.add(user)
            await session.flush()
            challenge, _ = auth_service.mfa_service.issue_challenge(user)
            await session.commit()

        async def complete() -> bool:
            async with sessions() as session:
                try:
                    await auth_service.complete_mfa_login(session, challenge, recovery)
                    await session.commit()
                    return True
                except AuthenticationError:
                    await session.rollback()
                    return False

        winners = await asyncio.gather(complete(), complete())
        assert sorted(winners) == [False, True]
    finally:
        await engine.dispose()


@pytest.mark.parametrize("allow_registration", [False, True])
async def test_concurrent_bootstrap_elects_one_admin(
    tmp_path, monkeypatch: pytest.MonkeyPatch, allow_registration: bool,
) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{(tmp_path / 'bootstrap-race.db').as_posix()}")
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(get_settings(), "allow_self_registration", allow_registration)
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        async def register(email: str) -> str:
            async with sessions() as session:
                try:
                    user = await auth_service.register_user(session, UserRegisterRequest(
                        email=email, full_name="Bootstrap", password=PASSWORD,
                    ))
                    await session.commit()
                    return user.role.value
                except PermissionDeniedError:
                    await session.rollback()
                    return "denied"

        roles = await asyncio.gather(register("one@example.com"), register("two@example.com"))
        expected = ["admin", "manager"] if allow_registration else ["admin", "denied"]
        assert sorted(roles) == sorted(expected)
    finally:
        await engine.dispose()


async def test_concurrent_password_changes_cannot_share_session_version(tmp_path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{(tmp_path / 'password-race.db').as_posix()}")
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    ready = asyncio.Event()
    loaded = 0
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with sessions() as session:
            session.add(User(email="race@example.com", full_name="Race", hashed_password=hash_password(PASSWORD)))
            await session.commit()

        async def change(password: str) -> int:
            nonlocal loaded
            async with sessions() as session:
                user = (await session.execute(select(User))).scalar_one()
                loaded += 1
                if loaded == 2:
                    ready.set()
                await ready.wait()
                tokens = await user_service.change_password(session, user, PASSWORD, password)
                await session.commit()
                return decode_access_token(tokens.access_token)["ver"]

        versions = await asyncio.gather(change(NEW_PASSWORD), change("another-new-phrase-2026"))
        assert sorted(versions) == [1, 2]
        async with sessions() as session:
            user = (await session.execute(select(User))).scalar_one()
            assert user.token_version == 2
    finally:
        await engine.dispose()
