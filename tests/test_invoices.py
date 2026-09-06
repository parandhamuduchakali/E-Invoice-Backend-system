"""Integration tests for invoice endpoints."""

from __future__ import annotations

from datetime import date

import pytest_asyncio
from httpx import AsyncClient

CLIENTS_URL = "/api/v1/clients/"
INVOICES_URL = "/api/v1/invoices/"
STATS_URL = "/api/v1/invoices/stats"

YEAR = date.today().year


def invoice_payload(client_id: int, **overrides: object) -> dict[str, object]:
    """Builds a valid invoice creation payload."""
    payload: dict[str, object] = {
        "client_id": client_id,
        "issue_date": "2026-01-01",
        "due_date": "2099-02-01",
        "tax_rate": 10,
        "discount": 0,
        "line_items": [
            {"description": "Consulting", "quantity": 2, "unit_price": 100.0},
            {"description": "Licence", "quantity": 1, "unit_price": 50.0},
        ],
    }
    payload.update(overrides)
    return payload


async def set_status(ac: AsyncClient, headers: dict[str, str], invoice_id: int, target: str) -> None:
    """Moves an invoice along the allowed path draft → sent → (overdue) → paid."""
    path = {"sent": ["sent"], "paid": ["sent", "paid"], "overdue": ["sent", "overdue"], "cancelled": ["cancelled"]}
    for step in path[target]:
        r = await ac.patch(f"{INVOICES_URL}{invoice_id}", json={"status": step}, headers=headers)
        assert r.status_code == 200, r.text


async def make_client(ac: AsyncClient, headers: dict[str, str], email: str = "c@x.com") -> int:
    """Creates a client and returns its ID."""
    response = await ac.post(CLIENTS_URL, json={"name": "Client", "email": email}, headers=headers)
    assert response.status_code == 201
    return response.json()["id"]


@pytest_asyncio.fixture()
async def client_id(client: AsyncClient, auth_headers: dict[str, str]) -> int:
    """A client belonging to the default test user."""
    return await make_client(client, auth_headers)


# ── Creation and totals ────────────────────────────────────────────────────


async def test_create_invoice_computes_totals(
    client: AsyncClient, auth_headers: dict[str, str], client_id: int
) -> None:
    """Subtotal, tax, and total are derived from line items."""
    response = await client.post(INVOICES_URL, json=invoice_payload(client_id), headers=auth_headers)
    assert response.status_code == 201
    body = response.json()
    assert body["subtotal"] == 250.0
    assert body["tax_amount"] == 25.0
    assert body["total"] == 275.0
    assert body["status"] == "draft"
    assert body["invoice_number"] == f"INV-{YEAR}-0001"
    assert len(body["line_items"]) == 2
    assert body["line_items"][0]["amount"] == 200.0


async def test_invoice_numbers_are_sequential_per_owner(
    client: AsyncClient,
    auth_headers: dict[str, str],
    other_auth_headers: dict[str, str],
    client_id: int,
) -> None:
    """Each user has their own sequence starting at 0001."""
    other_client = await make_client(client, other_auth_headers, "o@x.com")

    first = await client.post(INVOICES_URL, json=invoice_payload(client_id), headers=auth_headers)
    second = await client.post(INVOICES_URL, json=invoice_payload(client_id), headers=auth_headers)
    other = await client.post(
        INVOICES_URL, json=invoice_payload(other_client), headers=other_auth_headers
    )

    assert first.status_code == 201 and second.status_code == 201 and other.status_code == 201
    assert first.json()["invoice_number"] == f"INV-{YEAR}-0001"
    assert second.json()["invoice_number"] == f"INV-{YEAR}-0002"
    assert other.json()["invoice_number"] == f"INV-{YEAR}-0001"


async def test_invoice_number_not_reused_after_delete(
    client: AsyncClient, auth_headers: dict[str, str], client_id: int
) -> None:
    """Deleting an earlier invoice must not cause a number collision."""
    first = await client.post(INVOICES_URL, json=invoice_payload(client_id), headers=auth_headers)
    await client.post(INVOICES_URL, json=invoice_payload(client_id), headers=auth_headers)

    deleted = await client.delete(f"{INVOICES_URL}{first.json()['id']}", headers=auth_headers)
    assert deleted.status_code == 204

    third = await client.post(INVOICES_URL, json=invoice_payload(client_id), headers=auth_headers)
    assert third.status_code == 201
    assert third.json()["invoice_number"] == f"INV-{YEAR}-0003"


async def test_create_invoice_for_missing_client_returns_404(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    """A non-existent client ID is rejected."""
    response = await client.post(INVOICES_URL, json=invoice_payload(9999), headers=auth_headers)
    assert response.status_code == 404
    assert response.json()["error"] == "NOT_FOUND"


async def test_create_invoice_for_other_users_client_is_forbidden(
    client: AsyncClient, auth_headers: dict[str, str], other_auth_headers: dict[str, str]
) -> None:
    """A user cannot invoice a client that belongs to someone else."""
    other_client = await make_client(client, other_auth_headers, "o@x.com")
    response = await client.post(
        INVOICES_URL, json=invoice_payload(other_client), headers=auth_headers
    )
    assert response.status_code == 403
    assert response.json()["error"] == "PERMISSION_DENIED"


async def test_create_invoice_validation(
    client: AsyncClient, auth_headers: dict[str, str], client_id: int
) -> None:
    """Schema validation rejects bad dates and empty line items."""
    bad_date = await client.post(
        INVOICES_URL, json=invoice_payload(client_id, due_date="2025-12-31"), headers=auth_headers
    )
    assert bad_date.status_code == 422

    no_items = await client.post(
        INVOICES_URL, json=invoice_payload(client_id, line_items=[]), headers=auth_headers
    )
    assert no_items.status_code == 422


# ── Read and list ──────────────────────────────────────────────────────────


async def test_get_invoice_and_ownership(
    client: AsyncClient,
    auth_headers: dict[str, str],
    other_auth_headers: dict[str, str],
    client_id: int,
) -> None:
    """Owner can read the invoice; another user gets 403; unknown ID gets 404."""
    created = await client.post(INVOICES_URL, json=invoice_payload(client_id), headers=auth_headers)
    invoice_id = created.json()["id"]

    assert (await client.get(f"{INVOICES_URL}{invoice_id}", headers=auth_headers)).status_code == 200
    assert (
        await client.get(f"{INVOICES_URL}{invoice_id}", headers=other_auth_headers)
    ).status_code == 403
    assert (await client.get(f"{INVOICES_URL}9999", headers=auth_headers)).status_code == 404


async def test_list_invoices_pagination_and_filters(
    client: AsyncClient, auth_headers: dict[str, str], client_id: int
) -> None:
    """List supports paging, status filter (case-insensitive), and search."""
    ids = []
    for _ in range(3):
        r = await client.post(INVOICES_URL, json=invoice_payload(client_id), headers=auth_headers)
        ids.append(r.json()["id"])
    await client.patch(f"{INVOICES_URL}{ids[0]}", json={"status": "sent"}, headers=auth_headers)

    page = await client.get(f"{INVOICES_URL}?page=1&size=2", headers=auth_headers)
    assert page.status_code == 200
    body = page.json()
    assert body["total"] == 3 and body["pages"] == 2 and len(body["items"]) == 2

    for value in ("sent", "SENT"):
        filtered = await client.get(f"{INVOICES_URL}?status={value}", headers=auth_headers)
        assert filtered.json()["total"] == 1

    searched = await client.get(f"{INVOICES_URL}?search=0002", headers=auth_headers)
    assert searched.json()["total"] == 1


async def test_duplicate_source_document_is_rejected_per_owner(
    client: AsyncClient, auth_headers: dict[str, str], other_auth_headers: dict[str, str], client_id: int
) -> None:
    """Importing the same scanned document twice is a 409; other owners are unaffected."""
    first = await client.post(
        INVOICES_URL, json=invoice_payload(client_id, source_reference=" 234694kf48 "), headers=auth_headers
    )
    assert first.status_code == 201
    assert first.json()["source_reference"] == "234694KF48"  # normalised

    dup = await client.post(
        INVOICES_URL, json=invoice_payload(client_id, source_reference="234694KF48"), headers=auth_headers
    )
    assert dup.status_code == 409
    assert first.json()["invoice_number"] in dup.json()["detail"]

    # Updating another invoice to the same reference is also rejected.
    second = await client.post(INVOICES_URL, json=invoice_payload(client_id), headers=auth_headers)
    clash = await client.patch(
        f"{INVOICES_URL}{second.json()['id']}", json={"source_reference": "234694KF48"}, headers=auth_headers
    )
    assert clash.status_code == 409

    # A different owner can import a document with the same number.
    theirs = await make_client(client, other_auth_headers, "o@x.com")
    ok = await client.post(
        INVOICES_URL, json=invoice_payload(theirs, source_reference="234694KF48"), headers=other_auth_headers
    )
    assert ok.status_code == 201

    listed = await client.get(f"{INVOICES_URL}?search=0001", headers=auth_headers)
    assert listed.json()["items"][0]["source_reference"] == "234694KF48"


async def test_list_invoices_filters_by_client(
    client: AsyncClient, auth_headers: dict[str, str], client_id: int
) -> None:
    """The client-wise view returns only that client's invoices."""
    other = await make_client(client, auth_headers, "second@x.com")
    await client.post(INVOICES_URL, json=invoice_payload(client_id), headers=auth_headers)
    await client.post(INVOICES_URL, json=invoice_payload(client_id), headers=auth_headers)
    await client.post(INVOICES_URL, json=invoice_payload(other), headers=auth_headers)

    mine = await client.get(f"{INVOICES_URL}?client_id={client_id}", headers=auth_headers)
    assert mine.json()["total"] == 2
    assert all(item["client_id"] == client_id for item in mine.json()["items"])

    theirs = await client.get(f"{INVOICES_URL}?client_id={other}", headers=auth_headers)
    assert theirs.json()["total"] == 1

    none = await client.get(f"{INVOICES_URL}?client_id=9999", headers=auth_headers)
    assert none.json()["total"] == 0


# ── Update ─────────────────────────────────────────────────────────────────


async def test_update_tax_rate_recomputes_totals(
    client: AsyncClient, auth_headers: dict[str, str], client_id: int
) -> None:
    """Changing tax_rate or discount alone must update tax_amount and total."""
    created = await client.post(INVOICES_URL, json=invoice_payload(client_id), headers=auth_headers)
    invoice_id = created.json()["id"]

    response = await client.patch(
        f"{INVOICES_URL}{invoice_id}", json={"tax_rate": 20, "discount": 10}, headers=auth_headers
    )
    assert response.status_code == 200
    body = response.json()
    assert body["subtotal"] == 250.0
    assert body["tax_amount"] == 50.0
    assert body["total"] == 290.0


async def test_update_line_items_replaces_and_recomputes(
    client: AsyncClient, auth_headers: dict[str, str], client_id: int
) -> None:
    """Supplying line_items replaces the whole set and recomputes totals."""
    created = await client.post(INVOICES_URL, json=invoice_payload(client_id), headers=auth_headers)
    invoice_id = created.json()["id"]

    response = await client.patch(
        f"{INVOICES_URL}{invoice_id}",
        json={"line_items": [{"description": "Only", "quantity": 1, "unit_price": 40}]},
        headers=auth_headers,
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["line_items"]) == 1
    assert body["subtotal"] == 40.0
    assert body["tax_amount"] == 4.0
    assert body["total"] == 44.0


async def test_paid_invoice_is_immutable_and_undeletable(
    client: AsyncClient, auth_headers: dict[str, str], client_id: int
) -> None:
    """Paid invoices cannot be edited or deleted."""
    created = await client.post(INVOICES_URL, json=invoice_payload(client_id), headers=auth_headers)
    invoice_id = created.json()["id"]

    await set_status(client, auth_headers, invoice_id, "paid")

    edit = await client.patch(
        f"{INVOICES_URL}{invoice_id}", json={"notes": "x"}, headers=auth_headers
    )
    assert edit.status_code == 422
    assert edit.json()["error"] == "BUSINESS_RULE_VIOLATION"

    delete = await client.delete(f"{INVOICES_URL}{invoice_id}", headers=auth_headers)
    assert delete.status_code == 422


# ── Delete and stats ───────────────────────────────────────────────────────


async def test_delete_invoice_removes_line_items(
    client: AsyncClient, auth_headers: dict[str, str], client_id: int
) -> None:
    """Deleting a draft invoice succeeds and it is no longer retrievable."""
    created = await client.post(INVOICES_URL, json=invoice_payload(client_id), headers=auth_headers)
    invoice_id = created.json()["id"]

    assert (await client.delete(f"{INVOICES_URL}{invoice_id}", headers=auth_headers)).status_code == 204
    assert (await client.get(f"{INVOICES_URL}{invoice_id}", headers=auth_headers)).status_code == 404


async def test_dashboard_stats(
    client: AsyncClient, auth_headers: dict[str, str], client_id: int
) -> None:
    """Stats aggregate paid, pending, and overdue invoices for the owner."""
    ids = []
    for _ in range(3):
        r = await client.post(INVOICES_URL, json=invoice_payload(client_id), headers=auth_headers)
        ids.append(r.json()["id"])
    await set_status(client, auth_headers, ids[0], "paid")
    await set_status(client, auth_headers, ids[1], "sent")
    await set_status(client, auth_headers, ids[2], "overdue")

    response = await client.get(STATS_URL, headers=auth_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["total_invoices"] == 3
    assert body["total_paid"] == 275.0
    assert body["total_pending"] == 275.0
    assert body["overdue_count"] == 1
    assert body["client_id"] is None
    assert body["by_status"] == {"draft": 0, "sent": 1, "paid": 1, "overdue": 1, "cancelled": 0}
    assert body["amount_by_status"]["paid"] == 275.0
    assert body["total_amount"] == 825.0


async def test_dashboard_stats_per_client_reconcile_with_totals(
    client: AsyncClient, auth_headers: dict[str, str], other_auth_headers: dict[str, str], client_id: int
) -> None:
    """Client-wise stats add up to the all-clients stats, and never leak across users."""
    second = await make_client(client, auth_headers, "second@x.com")
    await client.post(INVOICES_URL, json=invoice_payload(client_id), headers=auth_headers)
    await client.post(INVOICES_URL, json=invoice_payload(client_id), headers=auth_headers)
    await client.post(INVOICES_URL, json=invoice_payload(second), headers=auth_headers)
    # Another user's data must not be counted anywhere.
    theirs = await make_client(client, other_auth_headers, "o@x.com")
    await client.post(INVOICES_URL, json=invoice_payload(theirs), headers=other_auth_headers)

    all_stats = (await client.get(STATS_URL, headers=auth_headers)).json()
    first_stats = (await client.get(f"{STATS_URL}?client_id={client_id}", headers=auth_headers)).json()
    second_stats = (await client.get(f"{STATS_URL}?client_id={second}", headers=auth_headers)).json()

    assert all_stats["total_invoices"] == 3
    assert first_stats["total_invoices"] == 2 and first_stats["client_id"] == client_id
    assert second_stats["total_invoices"] == 1
    assert first_stats["total_amount"] + second_stats["total_amount"] == all_stats["total_amount"] == 825.0

    # Filtering by a client that belongs to someone else yields nothing, not their data.
    foreign = (await client.get(f"{STATS_URL}?client_id={theirs}", headers=auth_headers)).json()
    assert foreign["total_invoices"] == 0
    other_all = (await client.get(STATS_URL, headers=other_auth_headers)).json()
    assert other_all["total_invoices"] == 1
