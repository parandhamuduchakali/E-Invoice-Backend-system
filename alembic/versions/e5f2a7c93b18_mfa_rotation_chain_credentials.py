"""second factor, refresh-token rotation, audit hash chain, filed payload, workspace IRP credentials

Revision ID: e5f2a7c93b18
Revises: c3a8e51d7f42
Create Date: 2026-09-07

Five changes that close the remaining security and compliance gaps:

* ``users`` gains the TOTP columns; the seed is stored encrypted.
* ``revoked_refresh_tokens`` records every spent or revoked refresh token so a
  token can be exchanged exactly once.
* ``audit_events`` gains a hash chain (``prev_hash`` unique, ``row_hash``) so
  altering or deleting any row breaks every hash after it. On PostgreSQL a
  trigger also refuses UPDATE and DELETE outright — enforcement at the
  database rather than only in the ORM.
* ``invoices.irp_payload`` freezes the INV-01 exactly as filed.
* ``irp_credentials`` holds a workspace's own portal login, secrets encrypted.

Existing audit rows get no hash: the chain starts at the first event written
after this migration, and ``verify_chain`` treats the unhashed prefix as
pre-chain history rather than as a break.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "e5f2a7c93b18"
down_revision: Union[str, Sequence[str], None] = "c3a8e51d7f42"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


PG_IMMUTABLE_FN = """
CREATE OR REPLACE FUNCTION audit_events_immutable() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'audit_events is append-only: % is not permitted', TG_OP
        USING ERRCODE = 'insufficient_privilege';
END;
$$ LANGUAGE plpgsql;
"""
PG_IMMUTABLE_TRIGGER = """
CREATE TRIGGER audit_events_no_update_delete
    BEFORE UPDATE OR DELETE ON audit_events
    FOR EACH ROW EXECUTE FUNCTION audit_events_immutable();
"""


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.add_column(sa.Column("totp_secret_enc", sa.String(length=255), nullable=True))
        batch_op.add_column(
            sa.Column("mfa_enabled", sa.Boolean(), nullable=False, server_default=sa.false())
        )
        batch_op.add_column(sa.Column("mfa_recovery_hashes", sa.JSON(), nullable=True))
        batch_op.add_column(sa.Column("mfa_last_step", sa.Integer(), nullable=True))

    op.create_table(
        "revoked_refresh_tokens",
        sa.Column("jti", sa.String(length=32), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("reason", sa.String(length=16), nullable=False),
        sa.Column(
            "revoked_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("jti"),
    )
    with op.batch_alter_table("revoked_refresh_tokens", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_revoked_refresh_tokens_user_id"), ["user_id"], unique=False)
        batch_op.create_index(
            batch_op.f("ix_revoked_refresh_tokens_expires_at"), ["expires_at"], unique=False
        )

    with op.batch_alter_table("audit_events", schema=None) as batch_op:
        batch_op.add_column(sa.Column("prev_hash", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("row_hash", sa.String(length=64), nullable=True))
        batch_op.create_unique_constraint("uq_audit_events_prev_hash", ["prev_hash"])
        batch_op.create_index(batch_op.f("ix_audit_events_row_hash"), ["row_hash"], unique=False)

    with op.batch_alter_table("invoices", schema=None) as batch_op:
        batch_op.add_column(sa.Column("irp_payload", sa.JSON(), nullable=True))

    op.create_table(
        "irp_credentials",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("workspace_id", sa.Integer(), nullable=False),
        sa.Column("base_url", sa.String(length=255), nullable=False),
        sa.Column("client_id", sa.String(length=255), nullable=False),
        sa.Column("client_secret_enc", sa.Text(), nullable=False),
        sa.Column("username", sa.String(length=255), nullable=False),
        sa.Column("password_enc", sa.Text(), nullable=False),
        sa.Column("gstin", sa.String(length=15), nullable=False),
        sa.Column("public_key_pem", sa.Text(), nullable=False),
        sa.Column("updated_by_id", sa.Integer(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["workspace_id"], ["users.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["updated_by_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    with op.batch_alter_table("irp_credentials", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_irp_credentials_workspace_id"), ["workspace_id"], unique=True)

    # Database-level append-only for the audit trail. SQLite has no plpgsql;
    # there the ORM listeners remain the guard (and SQLite is the dev store).
    if op.get_bind().dialect.name == "postgresql":
        op.execute(PG_IMMUTABLE_FN)
        op.execute(PG_IMMUTABLE_TRIGGER)


def downgrade() -> None:
    """Downgrade schema."""
    if op.get_bind().dialect.name == "postgresql":
        op.execute("DROP TRIGGER IF EXISTS audit_events_no_update_delete ON audit_events")
        op.execute("DROP FUNCTION IF EXISTS audit_events_immutable()")

    with op.batch_alter_table("irp_credentials", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_irp_credentials_workspace_id"))
    op.drop_table("irp_credentials")

    with op.batch_alter_table("invoices", schema=None) as batch_op:
        batch_op.drop_column("irp_payload")

    with op.batch_alter_table("audit_events", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_audit_events_row_hash"))
        batch_op.drop_constraint("uq_audit_events_prev_hash", type_="unique")
        batch_op.drop_column("row_hash")
        batch_op.drop_column("prev_hash")

    with op.batch_alter_table("revoked_refresh_tokens", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_revoked_refresh_tokens_expires_at"))
        batch_op.drop_index(batch_op.f("ix_revoked_refresh_tokens_user_id"))
    op.drop_table("revoked_refresh_tokens")

    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.drop_column("mfa_last_step")
        batch_op.drop_column("mfa_recovery_hashes")
        batch_op.drop_column("mfa_enabled")
        batch_op.drop_column("totp_secret_enc")
