"""Preserve page evidence and multimodal retrieval vectors."""

import sqlalchemy as sa

from alembic import op

revision = "f6a31b9d8c20"
down_revision = "e5f2a7c93b18"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("documents", sa.Column("retrieval_index", sa.JSON(), nullable=True))


def downgrade():
    op.drop_column("documents", "retrieval_index")
