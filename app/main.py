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
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from starlette.types import Scope

from app.api.v1.router import router as api_v1_router
from app.config import get_settings
from app.core import metrics, observability
from app.database import engine, init_db
from app.exceptions import register_exception_handlers
from app.logging_config import setup_logging
from app.middleware import RequestBodyLimitMiddleware, RequestContextMiddleware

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

# Paths the SPA fallback must never answer: anything under them belongs to the
# API surface, so an unmatched one is a 404 rather than the app shell.
_API_PREFIXES = ("api/", "docs", "redoc", "openapi.json", "health", "ready", "metrics")


class PublicStaticFiles(StaticFiles):
    """Serve compiled assets without exposing hidden configuration files."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        if any(part.startswith(".") for part in Path(path).parts):
            return JSONResponse(status_code=404, content={"error": "NOT_FOUND", "detail": "File not found."})
        return await super().get_response(path, scope)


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
    observability.configure(settings)
    logger.info("Application startup complete.")

    yield

    observability.flush()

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
    app.add_middleware(RequestBodyLimitMiddleware, max_bytes=(settings.ocr_max_file_mb + 1) * 1024 * 1024)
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

    # Starlette wraps the most recently added middleware on the outside, so
    # correlation/metadata tracing also covers preflights and rejected hosts.
    app.add_middleware(RequestContextMiddleware)

    # ── Exception handlers ─────────────────────────────────────────────────
    register_exception_handlers(app)

    # ── Routers ────────────────────────────────────────────────────────────
    app.include_router(api_v1_router)

    # ── Health checks ──────────────────────────────────────────────────────
    @app.get("/health", tags=["Health"], summary="Liveness check")
    async def health() -> dict[str, str]:
        """Returns ``ok`` when the process is up.

        Deliberately dependency-free: a liveness probe answers "should this
        container be restarted?", and restarting the API because the database
        is briefly unreachable turns a recoverable blip into a crash loop.
        Use ``/ready`` to decide whether to send it traffic.
        """
        return {"status": "ok", "version": settings.app_version}

    @app.get("/ready", tags=["Health"], summary="Readiness check")
    async def ready() -> Response:
        """Returns ``ok`` only when the database actually answers.

        Reports 503 otherwise, so a load balancer stops routing to an instance
        whose database is gone instead of serving 500s from it.
        """
        checks: dict[str, str] = {}
        status_code = 200
        try:
            async with engine.connect() as connection:
                await connection.execute(text("SELECT 1"))
            checks["database"] = "ok"
        except Exception as exc:  # any driver error means "not ready"
            logger.warning("Readiness probe failed on the database: %s", exc)
            checks["database"] = "unavailable"
            status_code = 503

        return JSONResponse(
            status_code=status_code,
            content={
                "status": "ok" if status_code == 200 else "degraded",
                "version": settings.app_version,
                "checks": checks,
            },
        )

    @app.get("/metrics", tags=["Health"], summary="Prometheus metrics", include_in_schema=False)
    async def prometheus_metrics() -> Response:
        """Request rate, latency and OCR outcomes in exposition format.

        Deliberately unauthenticated and excluded from the OpenAPI schema:
        scrapers do not carry bearer tokens. Keep it off the public internet —
        bind it to an internal network or filter it at the proxy.
        """
        payload, content_type = metrics.render()
        return Response(content=payload, media_type=content_type)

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
        app.mount("/assets", PublicStaticFiles(directory=assets), name="frontend-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa(full_path: str) -> Response:
        # A path under an API prefix that got this far matched no route, so it
        # is a genuine 404. Answering it with index.html would hand an API
        # client 200 OK and a page of HTML instead of a readable error.
        if full_path.startswith(_API_PREFIXES):
            return JSONResponse(
                status_code=404,
                content={"error": "NOT_FOUND", "detail": f"No route matches /{full_path}."},
            )
        # Serve real files at the root (favicon, robots.txt …), else the SPA shell.
        if any(part.startswith(".") for part in Path(full_path).parts):
            return JSONResponse(status_code=404, content={"error": "NOT_FOUND", "detail": "File not found."})
        candidate = (root / full_path).resolve() if full_path else index
        if full_path and candidate.is_file() and root in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(index)

    logger.info("Serving frontend from %s at /.", root)
    return True


app = create_app()
