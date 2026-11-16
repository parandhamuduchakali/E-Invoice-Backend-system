"""Integration tests for authentication endpoints (register + login)."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

REGISTER_URL = "/api/v1/auth/register"
LOGIN_URL = "/api/v1/auth/login"
ME_URL = "/api/v1/auth/me"

VALID_USER = {
    "email": "test@example.com",
    "full_name": "Test User",
    "password": "securepassword123",
}


@pytest.mark.asyncio
async def test_register_success(client: AsyncClient) -> None:
    """A valid registration should return 201 with the new user profile."""
    response = await client.post(REGISTER_URL, json=VALID_USER)
    assert response.status_code == 201
    body = response.json()
    assert body["email"] == VALID_USER["email"]
    assert body["full_name"] == VALID_USER["full_name"]
    assert "id" in body
    assert "hashed_password" not in body


@pytest.mark.asyncio
async def test_register_duplicate_email(client: AsyncClient) -> None:
    """Registering with an existing email should return 409 Conflict."""
    await client.post(REGISTER_URL, json=VALID_USER)
    response = await client.post(REGISTER_URL, json=VALID_USER)
    assert response.status_code == 409
    assert response.json()["error"] == "CONFLICT"


@pytest.mark.asyncio
async def test_register_weak_password(client: AsyncClient) -> None:
    """Passwords shorter than 8 chars should be rejected with 422."""
    payload = {**VALID_USER, "email": "weak@example.com", "password": "short"}
    response = await client.post(REGISTER_URL, json=payload)
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_login_success(client: AsyncClient) -> None:
    """Valid credentials should return a token response."""
    user_data = {**VALID_USER, "email": "login@example.com"}
    await client.post(REGISTER_URL, json=user_data)

    response = await client.post(LOGIN_URL, json={"email": user_data["email"], "password": user_data["password"]})
    assert response.status_code == 200
    body = response.json()
    assert "access_token" in body
    assert body["token_type"] == "bearer"
    assert body["expires_in"] > 0


@pytest.mark.asyncio
async def test_login_wrong_password(client: AsyncClient) -> None:
    """Wrong password should return 401 Unauthorised."""
    user_data = {**VALID_USER, "email": "wrongpw@example.com"}
    await client.post(REGISTER_URL, json=user_data)

    response = await client.post(LOGIN_URL, json={"email": user_data["email"], "password": "wrongpassword"})
    assert response.status_code == 401
    assert response.json()["error"] == "AUTHENTICATION_ERROR"


@pytest.mark.asyncio
async def test_login_unknown_email(client: AsyncClient) -> None:
    """Login with an unregistered email should return 401."""
    response = await client.post(LOGIN_URL, json={"email": "nobody@example.com", "password": "anything123"})
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_get_me_authenticated(client: AsyncClient) -> None:
    """GET /me with a valid token should return the user profile."""
    user_data = {**VALID_USER, "email": "me@example.com"}
    await client.post(REGISTER_URL, json=user_data)

    login = await client.post(LOGIN_URL, json={"email": user_data["email"], "password": user_data["password"]})
    token = login.json()["access_token"]

    me = await client.get(ME_URL, headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == user_data["email"]


@pytest.mark.asyncio
async def test_get_me_unauthenticated(client: AsyncClient) -> None:
    """GET /me without a token should return 401."""
    response = await client.get(ME_URL)
    assert response.status_code == 401


async def test_logout_without_a_session_still_clears_the_cookie(client: AsyncClient) -> None:
    """An expired/missing session must not stop a browser from signing out."""
    response = await client.post("/api/v1/auth/logout")
    assert response.status_code == 204
    assert "max-age=0" in response.headers["set-cookie"].lower()
    assert (await client.post("/api/v1/auth/refresh")).status_code == 401


async def test_logout_can_be_repeated(client: AsyncClient) -> None:
    await client.post(REGISTER_URL, json=VALID_USER)
    await client.post(LOGIN_URL, json={"email": VALID_USER["email"], "password": VALID_USER["password"]})

    assert (await client.post("/api/v1/auth/logout")).status_code == 204
    assert (await client.post("/api/v1/auth/logout")).status_code == 204
    assert (await client.post("/api/v1/auth/refresh")).status_code == 401
