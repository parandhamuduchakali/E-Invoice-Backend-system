"""Async SQLAlchemy database engine and session factory.

The module exposes:
  - ``engine``: The async engine instance.
  - ``get_db``: An async generator used as a FastAPI dependency to provide
    a per-request database session.
  - ``init_db``: Creates all tables on application startup.
"""

from __future__ import annotations

import enum
import logging
from typing import Any

from sqlalchemy import Column, Connection, event, func, inspect, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.config import get_settings

logger = logging.getLogger(__name__)

settings = get_settings()

engine = create_async_engine(
    settings.database_url,
    echo=settings.debug,
    pool_pre_ping=True,
)


def enable_sqlite_foreign_keys(engine_or_conn: Any) -> None:
    """Turns on foreign-key enforcement for every new SQLite connection.

    SQLite ignores ``FOREIGN KEY`` constraints unless ``PRAGMA foreign_keys``
    is enabled per connection.  This is a no-op for other databases.

    Args:
        engine_or_conn: An async engine whose ``sync_engine`` will receive
            the ``connect`` listener.
    """
    sync_engine = getattr(engine_or_conn, "sync_engine", engine_or_conn)
    if sync_engine.dialect.name != "sqlite":
        return

    @event.listens_for(sync_engine, "connect")
    def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


enable_sqlite_foreign_keys(engine)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


class Base(DeclarativeBase):
    """Declarative base shared by all ORM models."""


async def get_db() -> AsyncSession:  # type: ignore[override]
    """FastAPI dependency that yields a database session per request.

    The session is automatically committed on success and rolled back on
    any unhandled exception before being closed.

    Yields:
        An :class:`AsyncSession` bound to the current request.

    Raises:
        SQLAlchemyError: Re-raised after rollback if a DB error occurs.
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except SQLAlchemyError:
            await session.rollback()
            logger.exception("Database error — session rolled back.")
            raise
        finally:
            await session.close()


async def init_db() -> None:
    """Creates all ORM-mapped tables and reconciles an existing SQLite schema.

    ``create_all`` only creates tables that are missing; it never alters an
    existing one.  For SQLite (the development database) this also runs
    :func:`sqlite_auto_migrate` so pulling a change that adds columns does not
    require deleting ``einvoice.db``.  Production databases should use a real
    migration tool instead.

    This is called once during application startup via the FastAPI
    ``lifespan`` context manager.
    """
    try:
        # Import models so their metadata is registered on Base before
        # create_all is called.
        from app.models import (  # noqa: F401
            audit,
            client,
            document,
            invoice,
            irp_credential,
            password_reset,
            revoked_token,
            user,
        )

        # SQLite only. On PostgreSQL create_all would build every table with no
        # alembic_version row, so the append-only trigger from e5f2a7c93b18 is
        # never installed and the next `alembic upgrade head` fails with
        # "relation already exists". There, migrations own the schema — the
        # Dockerfile runs them before the app starts.
        if engine.dialect.name == "sqlite":
            async with engine.begin() as conn:
                await conn.run_sync(sqlite_auto_migrate)
                await conn.run_sync(Base.metadata.create_all)
        else:
            logger.info("Schema on %s is managed by Alembic; skipping create_all.", engine.dialect.name)

        # Roles were introduced after the first accounts existed: guarantee an
        # admin.  Email normalisation likewise arrived after some accounts were
        # created, so bring those addresses in line too.
        from app.services.auth_service import prune_revoked_tokens
        from app.services.document_service import reset_orphaned_documents
        from app.services.user_service import ensure_admin_exists, normalise_user_emails

        async with AsyncSessionLocal() as session:
            promoted = await ensure_admin_exists(session)
            await normalise_user_emails(session)
            # Background OCR dies with the process; anything left mid-flight
            # would otherwise stay 'pending' for ever. With Redis the queue
            # outlives us and arq re-delivers a job whose worker died, so only
            # rows too old for any queue to still be holding are released —
            # otherwise every restart of an API replica would fail the backlog.
            await reset_orphaned_documents(
                session, older_than_seconds=3600 if get_settings().uses_redis else None
            )
            # Revocation rows outlive their usefulness once the token expires.
            await prune_revoked_tokens(session)
            await session.commit()
        if promoted:
            logger.warning("Startup: promoted the oldest user to admin (no admin existed).")

        logger.info("Database tables initialised successfully.")
    except SQLAlchemyError:
        logger.exception("Failed to initialise database tables.")
        raise


def _sqlite_default_literal(column: Column[Any]) -> str:
    """SQL literal used when adding a NOT NULL column to a populated SQLite table."""
    default = column.default.arg if column.default is not None and column.default.is_scalar else None
    if default is None:
        python_type: type | None
        try:
            python_type = column.type.python_type
        except NotImplementedError:
            python_type = None
        if python_type is bool:
            default = False
        elif python_type in (int, float):
            default = 0
        else:
            default = ""
    if isinstance(default, enum.Enum):
        default = default.name  # SQLAlchemy Enum stores member names
    if isinstance(default, bool):
        return "1" if default else "0"
    if isinstance(default, int | float):
        return str(default)
    return "'" + str(default).replace("'", "''") + "'"


def sqlite_auto_migrate(conn: Connection) -> list[str]:
    """Brings an existing SQLite schema in line with the ORM models.

    For every mapped table that already exists but lacks columns the model
    now declares:

    * **empty table** → dropped, so the following ``create_all`` recreates it
      with the current columns *and* constraints (which ``ALTER TABLE`` cannot
      change in SQLite);
    * **table with rows** → each missing column is added with
      ``ALTER TABLE … ADD COLUMN``; NOT NULL columns get the model default so
      existing rows stay valid.

    Args:
        conn: A synchronous connection (use via ``AsyncConnection.run_sync``).

    Returns:
        Human-readable descriptions of the actions taken (also logged).
    """
    inspector = inspect(conn)
    dialect = conn.dialect
    actions: list[str] = []

    # Reverse dependency order so child tables (line_items) are dropped before
    # their parents (invoices) when both are empty.
    for table in reversed(Base.metadata.sorted_tables):
        if not inspector.has_table(table.name):
            continue
        existing = {col["name"] for col in inspector.get_columns(table.name)}
        missing = [col for col in table.columns if col.name not in existing]
        if not missing:
            continue

        row_count = conn.execute(select(func.count()).select_from(table)).scalar_one()
        if row_count == 0:
            conn.execute(text(f'DROP TABLE "{table.name}"'))
            actions.append(f"recreated empty table '{table.name}' ({len(missing)} new columns)")
            continue

        for col in missing:
            ddl = f'ALTER TABLE "{table.name}" ADD COLUMN "{col.name}" {col.type.compile(dialect)}'
            if not col.nullable:
                ddl += f" NOT NULL DEFAULT {_sqlite_default_literal(col)}"
            conn.execute(text(ddl))
            actions.append(f"added column '{table.name}.{col.name}'")

    for action in actions:
        logger.warning("SQLite auto-migration: %s", action)
    return actions
