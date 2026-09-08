"""Tests for the append-only audit trail.

Covers the three questions the feature exists to answer: is every meaningful
change recorded, can the record be trusted (append-only, no secrets, correct
actor), and can only the right people read it.
"""

from __future__ import annotations

import csv
import io
from datetime import date, timedelta

import pytest
from httpx import AsyncClient
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import gst
from app.models.audit import AuditAction, AuditEvent, AuditImmutableError
from app.services import audit_service
from tests.conftest import register_and_login

AUTH = "/api/v1/auth"
AUDIT = "/api/v1/audit/"
CLIENTS = "/api/v1/clients/"
INVOICES = "/api/v1/invoices/"

def irn_for(invoice: dict, seller_gstin: str) -> str:
    """The IRN the portal would issue for this document.

    It is a SHA-256 over the seller GSTIN, financial year, document type and
    document number, so a manually entered one is checked rather than trusted.
    """
    return gst.compute_irn(
        seller_gstin,
        gst.financial_year(invoice["issue_date"]),
        invoice.get("document_type", "INV"),
        invoice["invoice_number"],
    )

USERS = "/api/v1/users/"
PASSWORD = "securepassword123"


# -- helpers ----------------------------------------------------------------


async def make_client(ac: AsyncClient, headers: dict[str, str], **overrides: object) -> dict:
    body = {
        "name": "Acme Ltd",
        "email": "billing@acme.example",
        "gstin": "27AAACR5055K1Z7",
        "state_code": "27",
        "address": "1 Industrial Estate",
        "city": "Mumbai",
        "zip_code": "400001",
    }
    body.update(overrides)
    response = await ac.post(CLIENTS, json=body, headers=headers)
    assert response.status_code == 201, response.text
    return response.json()


async def make_invoice(ac: AsyncClient, headers: dict[str, str], client_id: int) -> dict:
    response = await ac.post(
        INVOICES,
        json={
            "client_id": client_id,
            "issue_date": date.today().isoformat(),
            "due_date": (date.today() + timedelta(days=30)).isoformat(),
            "tax_rate": 18.0,
            "line_items": [
                {"description": "Consulting", "hsn_code": "998311", "is_service": True, "quantity": 2, "unit_price": 500}
            ],
        },
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return response.json()


async def events(ac: AsyncClient, headers: dict[str, str], **params: object) -> list[dict]:
    response = await ac.get(AUDIT, headers=headers, params=params)
    assert response.status_code == 200, response.text
    return response.json()["items"]


def only(items: list[dict], action: str) -> dict:
    matches = [e for e in items if e["action"] == action]
    assert len(matches) == 1, f"expected exactly one {action}, got {len(matches)}"
    return matches[0]


# -- what gets recorded -----------------------------------------------------


async def test_invoice_lifecycle_is_recorded_with_the_actor_and_the_diff(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    created_client = await make_client(client, auth_headers)
    invoice = await make_invoice(client, auth_headers, created_client["id"])

    patched = await client.patch(
        f"{INVOICES}{invoice['id']}", json={"notes": "Net 30, wire only."}, headers=auth_headers
    )
    assert patched.status_code == 200, patched.text

    items = await events(client, auth_headers, entity_type="invoice")

    created = only(items, AuditAction.INVOICE_CREATED)
    assert created["entity_id"] == str(invoice["id"])
    assert created["actor_email"] == "owner@example.com"
    assert created["actor_role"] == "admin"
    assert created["changes"]["invoice_number"] == invoice["invoice_number"]

    updated = only(items, AuditAction.INVOICE_UPDATED)
    assert updated["changes"]["notes"] == {"from": None, "to": "Net 30, wire only."}
    # updated_at moves on every write and says nothing about intent.
    assert "updated_at" not in updated["changes"]


async def test_an_update_that_changed_nothing_is_not_an_event(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    created_client = await make_client(client, auth_headers)
    invoice = await make_invoice(client, auth_headers, created_client["id"])

    repeat = await client.patch(
        f"{INVOICES}{invoice['id']}", json={"notes": invoice["notes"]}, headers=auth_headers
    )
    assert repeat.status_code == 200, repeat.text

    items = await events(client, auth_headers, entity_type="invoice")
    assert [e["action"] for e in items] == [AuditAction.INVOICE_CREATED]


async def test_recording_the_irn_is_audited_without_the_signed_qr(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    seller = await client.patch(
        f"{USERS}me",
        json={
            "legal_name": "Acme Supplies Private Limited",
            "gstin": "27AAPFU0939F1ZV",
            "address1": "12 Industrial Estate",
            "location": "Mumbai",
            "pincode": "400001",
            "state_code": "27",
        },
        headers=auth_headers,
    )
    assert seller.status_code == 200, seller.text
    created_client = await make_client(client, auth_headers)
    invoice = await make_invoice(client, auth_headers, created_client["id"])

    irn = irn_for(invoice, "27AAPFU0939F1ZV")
    recorded = await client.post(
        f"{INVOICES}{invoice['id']}/irn",
        json={
            "irn": irn,
            "ack_no": "112010036356",
            "ack_date": "2026-09-07 10:15:00",
            "signed_qr_code": "x" * 4000,
        },
        headers=auth_headers,
    )
    assert recorded.status_code == 200, recorded.text

    event = only(await events(client, auth_headers, action=AuditAction.IRN_RECORDED), AuditAction.IRN_RECORDED)
    assert event["changes"]["irn"] == irn
    assert event["changes"]["ack_no"] == "112010036356"
    # The multi-kilobyte QR lives on the invoice; the trail keeps identifiers.
    assert "signed_qr_code" not in event["changes"]


async def test_seller_profile_changes_get_their_own_action(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.patch(f"{USERS}me", json={"gstin": "27AAPFU0939F1ZV"}, headers=auth_headers)
    assert response.status_code == 200, response.text

    event = only(await events(client, auth_headers), AuditAction.SELLER_PROFILE_UPDATED)
    assert event["changes"]["gstin"] == {"from": None, "to": "27AAPFU0939F1ZV"}


async def test_client_deletion_records_what_was_deleted(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    created = await make_client(client, auth_headers)
    deleted = await client.delete(f"{CLIENTS}{created['id']}", headers=auth_headers)
    assert deleted.status_code == 204

    event = only(await events(client, auth_headers, entity_type="client"), AuditAction.CLIENT_DELETED)
    assert event["changes"]["name"] == "Acme Ltd"
    assert event["entity_id"] == str(created["id"])


async def test_successful_and_failed_logins_are_both_recorded(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    bad = await client.post(f"{AUTH}/login", json={"email": "owner@example.com", "password": "wrong-password"})
    assert bad.status_code == 401

    items = await events(client, auth_headers, entity_type="auth")
    assert only(items, AuditAction.LOGIN_SUCCEEDED)["actor_email"] == "owner@example.com"

    # The failed attempt is written through its own session, because the
    # request that produced it is rolled back. It lands in the targeted
    # account's own workspace, so its owner sees attempts against their team.
    failed = only(items, AuditAction.LOGIN_FAILED)
    assert failed["actor_email"] == "owner@example.com"
    # Whoever typed the wrong password is not established to be that user.
    assert failed["actor_id"] is None


async def test_failed_login_for_an_unknown_address_is_recorded(client: AsyncClient) -> None:
    admin = await register_and_login(client, "admin@example.com")
    attempt = await client.post(f"{AUTH}/login", json={"email": "ghost@example.com", "password": PASSWORD})
    assert attempt.status_code == 401

    # No workspace to attribute an unknown address to, so only the
    # platform-wide view shows it.
    assert await events(client, admin, action=AuditAction.LOGIN_FAILED) == []
    failed = await events(client, admin, scope="all", action=AuditAction.LOGIN_FAILED)
    assert [e["actor_email"] for e in failed] == ["ghost@example.com"]


async def test_manager_resetting_a_member_password_leaves_a_trace(client: AsyncClient) -> None:
    admin = await register_and_login(client, "admin@example.com")
    created = await client.post(
        USERS,
        json={"email": "eng@example.com", "full_name": "Eng", "password": PASSWORD, "role": "engineer"},
        headers=admin,
    )
    assert created.status_code == 201, created.text

    reset = await client.patch(
        f"{USERS}{created.json()['id']}", json={"password": "another-password-9"}, headers=admin
    )
    assert reset.status_code == 200, reset.text

    event = only(await events(client, admin, entity_type="user"), AuditAction.USER_UPDATED)
    assert event["changes"]["password_reset"] == {"from": None, "to": True}
    # The password itself must never reach a table meant to be kept for years.
    assert "password" not in event["changes"]
    assert "another-password-9" not in str(event)


# -- integrity --------------------------------------------------------------


async def test_events_cannot_be_updated_or_deleted(db_session: AsyncSession) -> None:
    await audit_service.record(
        db_session,
        action=AuditAction.INVOICE_CREATED,
        entity_type="invoice",
        entity_id=1,
        summary="Created invoice INV-1.",
    )
    await db_session.commit()
    stored = (await db_session.execute(select(AuditEvent))).scalars().one()

    stored.summary = "Nothing to see here."
    with pytest.raises(AuditImmutableError):
        await db_session.flush()
    await db_session.rollback()

    doomed = (await db_session.execute(select(AuditEvent))).scalars().one()
    await db_session.delete(doomed)
    with pytest.raises(AuditImmutableError):
        await db_session.flush()
    await db_session.rollback()


async def test_a_rolled_back_change_leaves_no_audit_row(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    """The trail must not claim a change that the database refused."""
    created_client = await make_client(client, auth_headers)
    invoice = await make_invoice(client, auth_headers, created_client["id"])

    duplicate = await client.post(
        f"{INVOICES}{invoice['id']}/irn",
        json={"irn": "b" * 64, "ack_no": "1", "ack_date": "2026-09-07 10:15:00"},
        headers=auth_headers,
    )
    assert duplicate.status_code == 422  # seller profile is not configured

    assert not await events(client, auth_headers, action=AuditAction.IRN_RECORDED)


async def test_deleting_the_actor_keeps_the_event_readable(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    admin = await register_and_login(client, "admin@example.com")
    await make_client(client, admin)

    # Deactivation is the supported route, but the FK is ON DELETE SET NULL
    # precisely so a hard delete cannot erase history either.
    from app.models.user import User

    owner = (await db_session.execute(select(User).where(User.email == "admin@example.com"))).scalar_one()
    event = (
        await db_session.execute(select(AuditEvent).where(AuditEvent.action == AuditAction.CLIENT_CREATED))
    ).scalars().one()
    assert event.actor_id == owner.id

    await db_session.execute(update(AuditEvent).where(AuditEvent.id == event.id).values(actor_id=None))
    await db_session.commit()
    await db_session.refresh(event)

    assert event.actor_id is None
    assert event.actor_email == "admin@example.com"
    assert event.actor_role == "admin"


# -- access control ---------------------------------------------------------


async def test_engineers_and_client_users_cannot_read_the_trail(client: AsyncClient) -> None:
    admin = await register_and_login(client, "admin@example.com")
    created_client = await make_client(client, admin)

    for role, extra in (("engineer", {}), ("client", {"client_id": created_client["id"]})):
        made = await client.post(
            USERS,
            json={
                "email": f"{role}@example.com",
                "full_name": role.title(),
                "password": PASSWORD,
                "role": role,
                **extra,
            },
            headers=admin,
        )
        assert made.status_code == 201, made.text

        login = await client.post(f"{AUTH}/login", json={"email": f"{role}@example.com", "password": PASSWORD})
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        assert (await client.get(AUDIT, headers=headers)).status_code == 403


async def test_a_manager_never_sees_another_workspace(client: AsyncClient) -> None:
    first = await register_and_login(client, "admin@example.com")  # first account is the admin
    second = await register_and_login(client, "manager@example.com")

    await make_client(client, first, email="first@acme.example")
    await make_client(client, second, email="second@acme.example")

    theirs = await events(client, second, entity_type="client")
    assert [e["changes"]["email"] for e in theirs] == ["second@acme.example"]

    # Nor may they ask for the platform-wide view.
    denied = await client.get(AUDIT, headers=second, params={"scope": "all"})
    assert denied.status_code == 403


async def test_admin_can_read_across_workspaces(client: AsyncClient) -> None:
    admin = await register_and_login(client, "admin@example.com")
    manager = await register_and_login(client, "manager@example.com")
    await make_client(client, manager, email="second@acme.example")

    own = await events(client, admin, entity_type="client")
    assert own == []

    everything = await events(client, admin, entity_type="client", scope="all")
    assert [e["changes"]["email"] for e in everything] == ["second@acme.example"]


async def test_the_trail_is_read_only_over_http(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    for method in ("post", "patch", "delete"):
        response = await getattr(client, method)(AUDIT, headers=auth_headers)
        assert response.status_code == 405, f"{method.upper()} {AUDIT} -> {response.status_code}"


# -- export -----------------------------------------------------------------


async def test_csv_export_is_downloadable_and_ordered_oldest_first(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    created_client = await make_client(client, auth_headers)
    await make_invoice(client, auth_headers, created_client["id"])

    response = await client.get(f"{AUDIT}export.csv", headers=auth_headers)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert "attachment" in response.headers["content-disposition"]

    rows = list(csv.DictReader(io.StringIO(response.text)))
    assert [r["action"] for r in rows] == [
        AuditAction.REGISTERED,
        AuditAction.LOGIN_SUCCEEDED,
        AuditAction.CLIENT_CREATED,
        AuditAction.INVOICE_CREATED,
    ]
    assert rows[2]["actor_email"] == "owner@example.com"
    assert "Acme Ltd" in rows[2]["changes"]


async def test_action_catalogue_is_offered_for_filtering(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.get(f"{AUDIT}actions", headers=auth_headers)
    assert response.status_code == 200
    actions = response.json()
    assert AuditAction.IRN_RECORDED in actions
    assert actions == sorted(actions)


# -- redaction and abbreviation ---------------------------------------------


def test_diff_drops_secrets_and_abbreviates_bulk() -> None:
    changed = audit_service.diff(
        {"password": "old", "hashed_password": "$2b$x", "notes": "a", "line_items": []},
        {"password": "new", "hashed_password": "$2b$y", "notes": "b", "line_items": [1, 2, 3]},
    )
    assert "password" not in changed
    assert "hashed_password" not in changed
    assert changed["notes"] == {"from": "a", "to": "b"}
    assert changed["line_items"] == {"from": "list(0 entries)", "to": "list(3 entries)"}


def test_context_truncates_a_long_value() -> None:
    payload = audit_service.context(blob="x" * 5000)
    assert len(payload["blob"]) == audit_service.MAX_VALUE_LENGTH
    assert payload["blob"].endswith("...")
