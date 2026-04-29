"""Async SQLAlchemy database engine and session factory.

The module exposes:
  - ``engine``: The async engine instance.
  - ``get_db``: An async generator used as a FastAPI dependency to provide
    a per-request database session.
  - ``init_db``: Creates all tables on application startup.
"""

from __future__ import annotations

import logging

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
    """Creates all ORM-mapped tables if they do not already exist.

    This is called once during application startup via the FastAPI
    ``lifespan`` context manager.
    """
    try:
        # Import models so their metadata is registered on Base before
        # create_all is called.
        from app.models import client, invoice, user  # noqa: F401

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        logger.info("Database tables initialised successfully.")
    except SQLAlchemyError:
        logger.exception("Failed to initialise database tables.")
        raise
