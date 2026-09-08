"""Role-based access control: admin / manager / engineer / client."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from app.core import gst
from tests.conftest import register_and_login

USERS_URL = "/api/v1/users/"
CLIENTS_URL = "/api/v1/clients/"
INVOICES_URL = "/api/v1/invoices/"
STATS_URL = "/api/v1/invoices/stats"
ME_URL = "/api/v1/auth/me"
PROFILE_URL = "/api/v1/users/me"

SELLER_PROFILE = {
    "legal_name": "Acme Supplies Private Limited", "gstin": "27AAPFU0939F1ZV", "address1": "12 Industrial Estate",
    "location": "Mumbai", "pincode": "400001", "state_code": "27",
}


def invoice_payload(client_id: int) -> dict[str, object]:
    return {
        "client_id": client_id, "issue_date": "2026-01-15", "due_date": "2026-02-15", "tax_rate": 10,
        "line_items": [{"description": "Consulting", "hsn_code": "998311", "is_service": True, "quantity": 2, "unit_price": 100.0}],
    }


async def login(ac: AsyncClient, email: str, password: str = "securepassword123") -> dict[str, str]:
    r = await ac.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


async def add_member(ac: AsyncClient, manager: dict[str, str], email: str, role: str, client_id: int | None = None) -> dict:
    r = await ac.post(USERS_URL, json={"email": email, "full_name": role.title(), "password": "securepassword123", "role": role, "client_id": client_id}, headers=manager)
    assert r.status_code == 201, r.text
    return r.json()


# ── Registration and roles ─────────────────────────────────────────────────


async def test_first_user_is_admin_then_managers(client: AsyncClient) -> None:
    first = await register_and_login(client, "first@example.com")
    second = await register_and_login(client, "second@example.com")
    me1 = (await client.get(ME_URL, headers=first)).json()
    me2 = (await client.get(ME_URL, headers=second)).json()
    assert me1["role"] == "admin" and me1["is_admin"] is True and me1["organization_id"] is None
    assert me2["role"] == "manager" and me2["is_admin"] is False


async def test_roles_matrix_endpoint(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    matrix = (await client.get("/api/v1/users/roles", headers=auth_headers)).json()
    assert set(matrix) == {"admin", "manager", "engineer", "client"}
    assert "irn:record" in matrix["manager"] and "irn:record" not in matrix["engineer"]
    assert matrix["client"] == ["clients:read", "dashboard:view", "invoices:read"]


# ── Member management ──────────────────────────────────────────────────────


async def test_manager_creates_members_but_not_admins(client: AsyncClient) -> None:
    await register_and_login(client, "admin@example.com")  # first = admin
    manager = await register_and_login(client, "manager@example.com")

    eng = await add_member(client, manager, "eng@example.com", "engineer")
    assert eng["role"] == "engineer"
    me = (await client.get(ME_URL, headers=manager)).json()
    assert eng["organization_id"] == me["id"]

    forbidden = await client.post(USERS_URL, json={"email": "x@example.com", "full_name": "X", "password": "securepassword123", "role": "admin"}, headers=manager)
    assert forbidden.status_code == 403

    # client role needs a client record, and it must be in this workspace
    missing = await client.post(USERS_URL, json={"email": "c@example.com", "full_name": "C", "password": "securepassword123", "role": "client"}, headers=manager)
    assert missing.status_code == 422

    listed = (await client.get(USERS_URL, headers=manager)).json()
    assert {u["email"] for u in listed} == {"manager@example.com", "eng@example.com"}  # not the admin


async def test_engineer_and_client_cannot_manage_users(client: AsyncClient) -> None:
    manager = await register_and_login(client, "manager@example.com")
    await add_member(client, manager, "eng@example.com", "engineer")
    eng = await login(client, "eng@example.com")
    assert (await client.get(USERS_URL, headers=eng)).status_code == 403
    assert (await client.post(USERS_URL, json={"email": "z@example.com", "full_name": "Z", "password": "securepassword123", "role": "engineer"}, headers=eng)).status_code == 403


async def test_admin_sees_all_users_and_manager_cannot_touch_other_workspaces(client: AsyncClient) -> None:
    admin = await register_and_login(client, "admin@example.com")
    m1 = await register_and_login(client, "m1@example.com")
    m2 = await register_and_login(client, "m2@example.com")
    eng2 = await add_member(client, m2, "eng2@example.com", "engineer")

    everyone = (await client.get(USERS_URL, headers=admin)).json()
    assert len(everyone) == 4

    # m1 cannot see or modify m2's engineer
    assert eng2["email"] not in {u["email"] for u in (await client.get(USERS_URL, headers=m1)).json()}
    assert (await client.patch(f"{USERS_URL}{eng2['id']}", json={"is_active": False}, headers=m1)).status_code == 404
    # admin can
    assert (await client.patch(f"{USERS_URL}{eng2['id']}", json={"role": "manager"}, headers=admin)).status_code == 200

    # nobody may demote or deactivate themselves
    me = (await client.get(ME_URL, headers=admin)).json()
    assert (await client.patch(f"{USERS_URL}{me['id']}", json={"role": "manager"}, headers=admin)).status_code == 403


# ── Engineer permissions ───────────────────────────────────────────────────


async def test_engineer_works_in_manager_workspace_without_destructive_rights(client: AsyncClient) -> None:
    manager = await register_and_login(client, "manager@example.com")
    await client.patch(PROFILE_URL, json=SELLER_PROFILE, headers=manager)
    await add_member(client, manager, "eng@example.com", "engineer")
    eng = await login(client, "eng@example.com")

    # Engineer creates a client and an invoice — stored in the manager's workspace.
    created = await client.post(CLIENTS_URL, json={"name": "Buyer", "email": "b@example.com", "gstin": "27AAACR5055K1Z7", "state_code": "27", "address": "5 Rd", "city": "Pune", "zip_code": "411001"}, headers=eng)
    assert created.status_code == 201
    cid = created.json()["id"]
    inv = await client.post(INVOICES_URL, json=invoice_payload(cid), headers=eng)
    assert inv.status_code == 201
    iid = inv.json()["id"]

    # Manager sees exactly the same data.
    assert (await client.get(f"{INVOICES_URL}{iid}", headers=manager)).status_code == 200
    assert [c["id"] for c in (await client.get(CLIENTS_URL, headers=manager)).json()] == [cid]

    # Engineer can edit, check readiness and build the payload …
    assert (await client.patch(f"{INVOICES_URL}{iid}", json={"notes": "checked"}, headers=eng)).status_code == 200
    assert (await client.get(f"{INVOICES_URL}{iid}/einvoice/readiness", headers=eng)).json()["ready"] is True
    assert (await client.get(f"{INVOICES_URL}{iid}/einvoice", headers=eng)).status_code == 200
    # … but not delete, record IRN, or change the seller profile.
    assert (await client.delete(f"{INVOICES_URL}{iid}", headers=eng)).status_code == 403
    assert (await client.delete(f"{CLIENTS_URL}{cid}", headers=eng)).status_code == 403
    # An IRN is derived from the document, so the API checks it rather than
    # trusting it; this test is about who may record one, not about the value.
    issued = (await client.get(f"{INVOICES_URL}{iid}", headers=manager)).json()
    irn = {
        "irn": gst.compute_irn(
            SELLER_PROFILE["gstin"],
            gst.financial_year(issued["issue_date"]),
            issued.get("document_type", "INV"),
            issued["invoice_number"],
        ),
        "ack_no": "1",
        "ack_date": "2026-01-15",
    }
    assert (await client.post(f"{INVOICES_URL}{iid}/irn", json=irn, headers=eng)).status_code == 403
    assert (await client.patch(PROFILE_URL, json={"gstin": "07AAGFF2194N1Z1"}, headers=eng)).status_code == 403
    # Name changes are fine for everyone.
    assert (await client.patch(PROFILE_URL, json={"full_name": "Eng Two"}, headers=eng)).status_code == 200

    # The manager can record the IRN.
    assert (await client.post(f"{INVOICES_URL}{iid}/irn", json=irn, headers=manager)).status_code == 200


# ── Client portal user ─────────────────────────────────────────────────────


async def test_client_user_sees_only_own_invoices(client: AsyncClient) -> None:
    manager = await register_and_login(client, "manager@example.com")
    a = (await client.post(CLIENTS_URL, json={"name": "Client A", "email": "a@example.com"}, headers=manager)).json()["id"]
    b = (await client.post(CLIENTS_URL, json={"name": "Client B", "email": "b@example.com"}, headers=manager)).json()["id"]
    inv_a = (await client.post(INVOICES_URL, json=invoice_payload(a), headers=manager)).json()["id"]
    await client.post(INVOICES_URL, json=invoice_payload(a), headers=manager)
    inv_b = (await client.post(INVOICES_URL, json=invoice_payload(b), headers=manager)).json()["id"]

    await add_member(client, manager, "portal-a@example.com", "client", client_id=a)
    portal = await login(client, "portal-a@example.com")

    me = (await client.get(ME_URL, headers=portal)).json()
    assert me["role"] == "client" and me["client_id"] == a

    listed = (await client.get(INVOICES_URL, headers=portal)).json()
    assert listed["total"] == 2 and all(i["client_id"] == a for i in listed["items"])
    # Asking for another client's invoices is refused, not silently widened.
    assert (await client.get(f"{INVOICES_URL}?client_id={b}", headers=portal)).status_code == 403
    assert (await client.get(f"{INVOICES_URL}{inv_a}", headers=portal)).status_code == 200
    assert (await client.get(f"{INVOICES_URL}{inv_b}", headers=portal)).status_code == 403

    stats = (await client.get(STATS_URL, headers=portal)).json()
    assert stats["total_invoices"] == 2 and stats["client_id"] == a

    clients = (await client.get(CLIENTS_URL, headers=portal)).json()
    assert [c["id"] for c in clients] == [a]
    assert (await client.get(f"{CLIENTS_URL}{b}", headers=portal)).status_code == 403

    # Read-only: no writes, no OCR.
    assert (await client.post(INVOICES_URL, json=invoice_payload(a), headers=portal)).status_code == 403
    assert (await client.patch(f"{INVOICES_URL}{inv_a}", json={"notes": "x"}, headers=portal)).status_code == 403
    assert (await client.post(CLIENTS_URL, json={"name": "X", "email": "x@example.com"}, headers=portal)).status_code == 403
    assert (await client.get("/api/v1/ocr/status", headers=portal)).status_code == 403


async def test_password_change_reset_and_workspace_profile(client: AsyncClient) -> None:
    manager = await register_and_login(client, "manager@example.com")
    await client.patch(PROFILE_URL, json=SELLER_PROFILE, headers=manager)
    eng = await add_member(client, manager, "eng@example.com", "engineer")
    eng_h = await login(client, "eng@example.com")

    # Members see their manager's seller profile through /users/workspace.
    ws = (await client.get("/api/v1/users/workspace", headers=eng_h)).json()
    assert ws["gstin"] == SELLER_PROFILE["gstin"] and ws["state_code"] == "27"
    own = (await client.get("/api/v1/users/workspace", headers=manager)).json()
    assert own["email"] == "manager@example.com"

    # Own password change: wrong current → 401, same → 422, then works.
    url = "/api/v1/users/me/password"
    assert (await client.post(url, json={"current_password": "nope-nope", "new_password": "brandnewpass1"}, headers=eng_h)).status_code == 401
    assert (await client.post(url, json={"current_password": "securepassword123", "new_password": "securepassword123"}, headers=eng_h)).status_code == 422
    changed = await client.post(url, json={"current_password": "securepassword123", "new_password": "brandnewpass1"}, headers=eng_h)
    assert changed.status_code == 200, changed.text
    assert (await client.post("/api/v1/auth/login", json={"email": "eng@example.com", "password": "securepassword123"})).status_code == 401
    await login(client, "eng@example.com", "brandnewpass1")

    # Changing your own password signs out every session that existed before —
    # including the one that made the change — and hands back a fresh pair so
    # the current device stays signed in.
    fresh = changed.json()
    assert (await client.get("/api/v1/auth/me", headers=eng_h)).status_code == 401
    assert (
        await client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {fresh['access_token']}"})
    ).status_code == 200
    eng_h = {"Authorization": f"Bearer {fresh['access_token']}"}

    # Manager resets a member's password.
    assert (await client.patch(f"{USERS_URL}{eng['id']}", json={"password": "resetpass123"}, headers=manager)).status_code == 200
    await login(client, "eng@example.com", "resetpass123")


async def test_deleting_client_with_invoices_is_a_conflict(client: AsyncClient) -> None:
    manager = await register_and_login(client, "manager@example.com")
    cid = (await client.post(CLIENTS_URL, json={"name": "Buyer", "email": "b@example.com"}, headers=manager)).json()["id"]
    await client.post(INVOICES_URL, json=invoice_payload(cid), headers=manager)
    r = await client.delete(f"{CLIENTS_URL}{cid}", headers=manager)
    assert r.status_code == 409
    assert "1 invoice" in r.json()["detail"]
    # Still there, still readable.
    assert (await client.get(f"{CLIENTS_URL}{cid}", headers=manager)).status_code == 200


async def test_self_registration_can_be_disabled(client: AsyncClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import get_settings
    from app.services import auth_service

    await register_and_login(client, "admin@example.com")  # first account always allowed
    locked = get_settings().model_copy(update={"allow_self_registration": False})
    monkeypatch.setattr(auth_service, "get_settings", lambda: locked)
    r = await client.post("/api/v1/auth/register", json={"email": "late@example.com", "full_name": "Late", "password": "securepassword123"})
    assert r.status_code == 403
    assert "disabled" in r.json()["detail"]


async def test_client_user_must_belong_to_workspace_client(client: AsyncClient) -> None:
    m1 = await register_and_login(client, "m1@example.com")
    m2 = await register_and_login(client, "m2@example.com")
    foreign = (await client.post(CLIENTS_URL, json={"name": "Theirs", "email": "t@example.com"}, headers=m2)).json()["id"]
    r = await client.post(USERS_URL, json={"email": "p@example.com", "full_name": "P", "password": "securepassword123", "role": "client", "client_id": foreign}, headers=m1)
    assert r.status_code == 403
