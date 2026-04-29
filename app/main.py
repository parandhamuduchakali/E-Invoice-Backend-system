"""FastAPI application factory and startup configuration.

This is the entry point loaded by Uvicorn:

    uvicorn app.main:app --reload

Environment variables are read from a ``.env`` file in the working directory
(see ``.env.example`` for all available options).
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware

from app.api.v1.router import router as api_v1_router
from app.config import get_settings
from app.database import init_db
from app.exceptions import register_exception_handlers
from app.logging_config import setup_logging

settings = get_settings()

# Initialise logging before anything else so all subsequent loggers inherit
# the configured handlers and formatters.
setup_logging(
    level=settings.log_level,
    fmt=settings.log_format,
    log_file=settings.log_file,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage application startup and shutdown lifecycle.

    Startup:
        - Log configuration summary.
        - Initialise database tables.

    Shutdown:
        - Log clean exit.

    Args:
        app: The FastAPI application instance.

    Yields:
        Control to the running application between startup and shutdown.
    """
    logger.info(
        "Starting %s v%s in '%s' environment.",
        settings.app_name,
        settings.app_version,
        settings.environment,
    )
    await init_db()
    logger.info("Application startup complete.")

    yield

    logger.info("Application shutdown complete.")


def create_app() -> FastAPI:
    """Constructs and configures the FastAPI application.

    Returns:
        A fully configured :class:`FastAPI` instance ready to be served.
    """
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "E-Invoice Backend API — create, validate, and manage digital invoices. "
            "Authenticate via ``POST /api/v1/auth/login`` then use the returned JWT "
            "as a ``Bearer`` token."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
        debug=settings.debug,
    )

    # ── Middleware ─────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if settings.is_production:
        # In production, only accept requests from expected host headers.
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=["*"])

    # ── Exception handlers ─────────────────────────────────────────────────
    register_exception_handlers(app)

    # ── Routers ────────────────────────────────────────────────────────────
    app.include_router(api_v1_router)

    # ── Health check ───────────────────────────────────────────────────────
    @app.get("/health", tags=["Health"], summary="Health check")
    async def health() -> dict[str, str]:
        """Returns ``{"status": "ok"}`` when the service is running."""
        return {"status": "ok", "version": settings.app_version}

    logger.info("FastAPI application configured with %d routes.", len(app.routes))
    return app


app = create_app()
