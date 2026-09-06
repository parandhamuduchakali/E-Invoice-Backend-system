"""Integration tests for client endpoints."""

from __future__ import annotations

from httpx import AsyncClient

CLIENTS_URL = "/api/v1/clients/"

VALID_CLIENT = {"name": "Acme Corp", "email": "billing@acme.com", "city": "Springfield"}


async def test_create_and_get_client(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    """Creating a client returns 201 and it can be fetched back."""
    created = await client.post(CLIENTS_URL, json=VALID_CLIENT, headers=auth_headers)
    assert created.status_code == 201
    body = created.json()
    assert body["name"] == VALID_CLIENT["name"]

    fetched = await client.get(f"{CLIENTS_URL}{body['id']}", headers=auth_headers)
    assert fetched.status_code == 200
    assert fetched.json()["email"] == VALID_CLIENT["email"]


async def test_list_clients_only_returns_own(
    client: AsyncClient, auth_headers: dict[str, str], other_auth_headers: dict[str, str]
) -> None:
    """Each user only sees the clients they created."""
    await client.post(CLIENTS_URL, json=VALID_CLIENT, headers=auth_headers)
    await client.post(
        CLIENTS_URL, json={"name": "Other Co", "email": "x@other.com"}, headers=other_auth_headers
    )

    mine = await client.get(CLIENTS_URL, headers=auth_headers)
    assert mine.status_code == 200
    assert [c["name"] for c in mine.json()] == ["Acme Corp"]


async def test_duplicate_client_email_same_owner_conflicts(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    """A user cannot register the same contact email twice."""
    await client.post(CLIENTS_URL, json=VALID_CLIENT, headers=auth_headers)
    dup = await client.post(
        CLIENTS_URL, json={**VALID_CLIENT, "name": "Acme Again"}, headers=auth_headers
    )
    assert dup.status_code == 409
    assert dup.json()["error"] == "CONFLICT"


async def test_duplicate_client_email_different_owner_allowed(
    client: AsyncClient, auth_headers: dict[str, str], other_auth_headers: dict[str, str]
) -> None:
    """Two different users may each have a client with the same email."""
    first = await client.post(CLIENTS_URL, json=VALID_CLIENT, headers=auth_headers)
    second = await client.post(CLIENTS_URL, json=VALID_CLIENT, headers=other_auth_headers)
    assert first.status_code == 201
    assert second.status_code == 201


async def test_update_client_to_existing_email_conflicts(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    """Updating a client to another client's email returns 409."""
    await client.post(CLIENTS_URL, json=VALID_CLIENT, headers=auth_headers)
    second = await client.post(
        CLIENTS_URL, json={"name": "Beta", "email": "beta@example.com"}, headers=auth_headers
    )
    response = await client.patch(
        f"{CLIENTS_URL}{second.json()['id']}",
        json={"email": VALID_CLIENT["email"]},
        headers=auth_headers,
    )
    assert response.status_code == 409


async def test_update_client(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    """PATCH updates only the supplied fields."""
    created = await client.post(CLIENTS_URL, json=VALID_CLIENT, headers=auth_headers)
    client_id = created.json()["id"]

    response = await client.patch(
        f"{CLIENTS_URL}{client_id}", json={"city": "Shelbyville"}, headers=auth_headers
    )
    assert response.status_code == 200
    assert response.json()["city"] == "Shelbyville"
    assert response.json()["name"] == VALID_CLIENT["name"]


async def test_other_users_client_is_forbidden(
    client: AsyncClient, auth_headers: dict[str, str], other_auth_headers: dict[str, str]
) -> None:
    """Reading, updating, or deleting another user's client returns 403."""
    created = await client.post(CLIENTS_URL, json=VALID_CLIENT, headers=auth_headers)
    client_id = created.json()["id"]

    assert (await client.get(f"{CLIENTS_URL}{client_id}", headers=other_auth_headers)).status_code == 403
    assert (
        await client.patch(
            f"{CLIENTS_URL}{client_id}", json={"city": "X"}, headers=other_auth_headers
        )
    ).status_code == 403
    assert (
        await client.delete(f"{CLIENTS_URL}{client_id}", headers=other_auth_headers)
    ).status_code == 403


async def test_get_missing_client_returns_404(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    """A non-existent client ID returns 404."""
    response = await client.get(f"{CLIENTS_URL}9999", headers=auth_headers)
    assert response.status_code == 404
    assert response.json()["error"] == "NOT_FOUND"


async def test_delete_client(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    """Deleting a client returns 204 and it is gone afterwards."""
    created = await client.post(CLIENTS_URL, json=VALID_CLIENT, headers=auth_headers)
    client_id = created.json()["id"]

    assert (await client.delete(f"{CLIENTS_URL}{client_id}", headers=auth_headers)).status_code == 204
    assert (await client.get(f"{CLIENTS_URL}{client_id}", headers=auth_headers)).status_code == 404


async def test_clients_require_auth(client: AsyncClient) -> None:
    """Unauthenticated access is rejected."""
    assert (await client.get(CLIENTS_URL)).status_code == 401
