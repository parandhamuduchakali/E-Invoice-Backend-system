"""add IRP submission and cancellation fields to invoices

Revision ID: c3a8e51d7f42
Revises: 9c41d7f0a2b5
Create Date: 2026-09-07

Before this, an invoice could hold an IRN but nothing recorded *how* it got one.
That mattered as soon as the application started submitting for itself:

* ``irp_backend`` says whether the government has actually seen the document or
  whether the in-process simulator produced it. Without it a mock registration
  is indistinguishable from a real one, which is the worst possible ambiguity
  for a tax record;
* ``irp_submitted_at`` fixes the start of the portal's 24-hour cancellation
  window without re-parsing the portal's own date string;
* ``signed_invoice`` stores the signed JWT the live portal returns alongside
  the QR code;
* the ``irn_cancel*`` columns record a cancellation, which previously had
  nowhere to live at all.

All are nullable: every existing invoice predates submission from here.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c3a8e51d7f42"
down_revision: Union[str, Sequence[str], None] = "9c41d7f0a2b5"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table("invoices", schema=None) as batch_op:
        batch_op.add_column(sa.Column("signed_invoice", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("irp_backend", sa.String(length=10), nullable=True))
        batch_op.add_column(sa.Column("irp_submitted_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(sa.Column("irn_cancelled_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(sa.Column("irn_cancel_reason", sa.String(length=1), nullable=True))
        batch_op.add_column(sa.Column("irn_cancel_remarks", sa.String(length=100), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table("invoices", schema=None) as batch_op:
        batch_op.drop_column("irn_cancel_remarks")
        batch_op.drop_column("irn_cancel_reason")
        batch_op.drop_column("irn_cancelled_at")
        batch_op.drop_column("irp_submitted_at")
        batch_op.drop_column("irp_backend")
        batch_op.drop_column("signed_invoice")
