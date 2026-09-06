"""Tests for the SQLite startup auto-migration."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from sqlalchemy import create_engine, inspect, text

from app.database import Base, sqlite_auto_migrate
from app.models import client, invoice, user  # noqa: F401  (register tables on Base)

OLD_SCHEMA = """
CREATE TABLE users (
    id INTEGER NOT NULL PRIMARY KEY, email VARCHAR(255) NOT NULL UNIQUE, full_name VARCHAR(255) NOT NULL,
    hashed_password VARCHAR(255) NOT NULL, is_active BOOLEAN NOT NULL, is_admin BOOLEAN NOT NULL,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP, updated_at DATETIME
);
CREATE TABLE clients (
    id INTEGER NOT NULL PRIMARY KEY, owner_id INTEGER NOT NULL REFERENCES users(id), name VARCHAR(255) NOT NULL,
    email VARCHAR(255) NOT NULL, phone VARCHAR(50), address VARCHAR(500), city VARCHAR(100), state VARCHAR(100),
    zip_code VARCHAR(20), country VARCHAR(100), tax_id VARCHAR(100), created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE invoices (
    id INTEGER NOT NULL PRIMARY KEY, invoice_number VARCHAR(50) NOT NULL UNIQUE, owner_id INTEGER NOT NULL,
    client_id INTEGER NOT NULL, status VARCHAR(9) NOT NULL, issue_date VARCHAR(10) NOT NULL, due_date VARCHAR(10) NOT NULL,
    subtotal FLOAT NOT NULL, tax_rate FLOAT NOT NULL, tax_amount FLOAT NOT NULL, discount FLOAT NOT NULL, total FLOAT NOT NULL,
    notes TEXT, terms TEXT, created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP, updated_at DATETIME
);
CREATE TABLE line_items (
    id INTEGER NOT NULL PRIMARY KEY, invoice_id INTEGER NOT NULL, description VARCHAR(500) NOT NULL,
    quantity FLOAT NOT NULL, unit_price FLOAT NOT NULL, amount FLOAT NOT NULL
);
INSERT INTO users (email, full_name, hashed_password, is_active, is_admin) VALUES ('old@example.com', 'Old User', 'x', 1, 0);
"""


@pytest.fixture()
def old_db(tmp_path: Path) -> Path:
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as raw:
        raw.executescript(OLD_SCHEMA)
    return path


def test_migrates_old_schema_and_keeps_rows(old_db: Path) -> None:
    engine = create_engine(f"sqlite:///{old_db}")
    with engine.begin() as conn:
        actions = sqlite_auto_migrate(conn)
        Base.metadata.create_all(conn)

    # Populated table: columns added in place, data kept.
    assert any(a == "added column 'users.gstin'" for a in actions)
    # Empty tables with new constraints: rebuilt.
    assert "recreated empty table 'invoices' (16 new columns)" in " ".join(actions) or any(
        a.startswith("recreated empty table 'invoices'") for a in actions
    )
    assert any(a.startswith("recreated empty table 'line_items'") for a in actions)
    assert any(a.startswith("recreated empty table 'clients'") for a in actions)

    inspector = inspect(engine)
    users_cols = {c["name"] for c in inspector.get_columns("users")}
    assert {"gstin", "legal_name", "state_code", "pincode"} <= users_cols
    invoice_cols = {c["name"] for c in inspector.get_columns("invoices")}
    assert {"document_type", "supply_type", "irn", "cgst_amount", "ship_to"} <= invoice_cols
    assert {"hsn_code", "gst_rate", "taxable_value"} <= {c["name"] for c in inspector.get_columns("line_items")}

    with engine.connect() as conn:
        row = conn.execute(text("SELECT email, gstin FROM users")).one()
    assert row == ("old@example.com", None)

    # Rebuilt invoices table carries the per-owner unique constraint, not the old global one.
    uniques = inspector.get_unique_constraints("invoices")
    assert any(sorted(u["column_names"]) == ["invoice_number", "owner_id"] for u in uniques)


def test_migration_is_idempotent(old_db: Path) -> None:
    engine = create_engine(f"sqlite:///{old_db}")
    with engine.begin() as conn:
        sqlite_auto_migrate(conn)
        Base.metadata.create_all(conn)
    with engine.begin() as conn:
        assert sqlite_auto_migrate(conn) == []


def test_not_null_columns_get_defaults_on_populated_tables(tmp_path: Path) -> None:
    """A populated table gaining NOT NULL columns must stay readable."""
    path = tmp_path / "inv.db"
    with sqlite3.connect(path) as raw:
        raw.executescript(OLD_SCHEMA)
        raw.execute(
            "INSERT INTO invoices (invoice_number, owner_id, client_id, status, issue_date, due_date, subtotal, tax_rate, tax_amount, discount, total)"
            " VALUES ('INV-2025-0001', 1, 1, 'DRAFT', '2025-01-01', '2025-02-01', 100, 10, 10, 0, 110)"
        )
    engine = create_engine(f"sqlite:///{path}")
    with engine.begin() as conn:
        actions = sqlite_auto_migrate(conn)
        Base.metadata.create_all(conn)
    assert any(a == "added column 'invoices.document_type'" for a in actions)
    with engine.connect() as conn:
        row = conn.execute(text("SELECT document_type, supply_type, reverse_charge, cgst_amount, irn FROM invoices")).one()
    assert row == ("INV", "B2B", 0, 0.0, None)
