"""FastAPI application factory and startup configuration.

This is the entry point loaded by Uvicorn:

    uvicorn app.main:app --reload

Environment variables are read from a ``.env`` file in the working directory
(see ``.env.example`` for all available options).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.v1.router import router as api_v1_router
from app.config import get_settings
from app.database import init_db
from app.exceptions import register_exception_handlers
from app.logging_config import setup_logging
from app.middleware import RequestContextMiddleware

settings = get_settings()

# Initialise logging before anything else so all subsequent loggers inherit
# the configured handlers and formatters.
setup_logging(
    level=settings.log_level,
    fmt=settings.log_format,
    log_file=settings.log_file,
    # uvicorn's own access lines are redundant with RequestContextMiddleware;
    # keep only their warnings/errors.
    access_log_level="WARNING",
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

    # ── Middleware (outermost first) ───────────────────────────────────────
    # Request id + one access line per request, in our log format.
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if settings.is_production and settings.hosts_list:
        # In production, only accept requests carrying an expected Host header.
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.hosts_list)
    elif settings.is_production:
        logger.warning(
            "ALLOWED_HOSTS is empty — Host header filtering is disabled in production."
        )

    # ── Exception handlers ─────────────────────────────────────────────────
    register_exception_handlers(app)

    # ── Routers ────────────────────────────────────────────────────────────
    app.include_router(api_v1_router)

    # ── Health check ───────────────────────────────────────────────────────
    @app.get("/health", tags=["Health"], summary="Health check")
    async def health() -> dict[str, str]:
        """Returns ``{"status": "ok"}`` when the service is running."""
        return {"status": "ok", "version": settings.app_version}

    # ── Frontend (optional) ────────────────────────────────────────────────
    mount_frontend(app, settings.frontend_dist)

    logger.info(
        "FastAPI application configured with %d routes (log format=%s, file=%s).",
        len(app.routes),
        settings.log_format,
        settings.log_file or "stdout only",
    )
    return app


def mount_frontend(app: FastAPI, dist: str) -> bool:
    """Serves a built single-page app from ``dist`` at the site root.

    Static assets are served from ``/assets``; every other non-API path
    returns ``index.html`` so client-side routing (React Router) works on a
    hard refresh.  API routes, ``/docs`` and ``/health`` keep priority because
    they are registered first.

    Args:
        app: The FastAPI application.
        dist: Path to the frontend build output (Vite's ``dist/``). Empty or
            missing → nothing is mounted and the API stays API-only.

    Returns:
        True when the frontend was mounted.
    """
    if not dist:
        return False
    root = Path(dist).expanduser().resolve()
    index = root / "index.html"
    if not index.is_file():
        logger.warning("FRONTEND_DIST=%s has no index.html — frontend not mounted.", root)
        return False

    assets = root / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="frontend-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa(full_path: str) -> FileResponse:
        # Serve real files at the root (favicon, robots.txt …), else the SPA shell.
        candidate = (root / full_path).resolve() if full_path else index
        if full_path and candidate.is_file() and root in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(index)

    logger.info("Serving frontend from %s at /.", root)
    return True


app = create_app()
