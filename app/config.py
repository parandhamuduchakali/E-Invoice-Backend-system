"""Application configuration loaded from environment variables.

All settings are read from a .env file (or real environment) via
pydantic-settings. No secret should ever be hard-coded here.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration object for the E-Invoice backend.

    Attributes:
        app_name: Human-readable application name.
        app_version: Semantic version string.
        debug: Enable FastAPI debug mode (never True in production).
        environment: Runtime environment label.
        secret_key: HMAC secret for JWT signing — must be at least 32 chars.
        algorithm: JWT signing algorithm.
        access_token_expire_minutes: Lifetime of access tokens in minutes.
        refresh_token_expire_days: Lifetime of refresh tokens in days.
        login_rate_limit_attempts: Failed/total login attempts allowed per window.
        login_rate_limit_window_seconds: Sliding window for the login limiter.
        password_reset_token_expire_minutes: Lifetime of forgot-password links.
        frontend_url: Origin the reset link points at (empty = caller's Origin).
        email_backend: ``console`` logs emails; ``smtp`` sends via SMTP_*.
        upload_dir: Folder where OCR uploads are stored (per-workspace subfolders).
        database_url: SQLAlchemy async connection string.
        allowed_origins: Raw comma-separated CORS origin list.
        allowed_hosts: Raw comma-separated Host header allow-list (production).
        frontend_dist: Path to the built frontend to serve at ``/`` (optional).
        ocr_backend: ``paddle`` (local) or ``llamaparse`` (LlamaIndex Cloud).
        llama_cloud_api_key: API key for the LlamaParse backend.
        llamaparse_tier: LlamaParse parsing tier (cost vs quality).
        llamaparse_timeout_seconds: Max wait for a remote parse job.
        ocr_lang: PaddleOCR language model (``en``, ``hi``, ``ch`` …).
        ocr_dpi: Render resolution when rasterising PDF pages.
        ocr_max_file_mb: Maximum upload size accepted by the OCR endpoint.
        ocr_max_pages: Maximum PDF pages processed per request.
        ocr_use_gpu: Run PaddleOCR on GPU (requires the GPU paddlepaddle build).
        ocr_enable_mkldnn: Enable oneDNN CPU acceleration (off: PaddlePaddle 3.3 bug).
        ocr_model_profile: ``tiny`` / ``fast`` (PP-OCRv6 small, default) / ``accurate``.
        ocr_cpu_threads: Inference threads; 0 = library default.
        log_level: Python logging level name.
        log_format: Structured JSON or human-readable text output.
        log_file: Optional path for file-based log sink.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ────────────────────────────────────────────────────────
    app_name: str = "E-Invoice Backend"
    app_version: str = "1.0.0"
    debug: bool = False
    environment: Literal["development", "staging", "production"] = "development"

    # ── Security ───────────────────────────────────────────────────────────
    # When False, POST /auth/register only works for the very first account
    # (the admin); every other user must be created by a manager/admin.
    allow_self_registration: bool = True
    secret_key: str = "dev-only-secret-key-replace-in-production-please"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    # Long-lived refresh tokens let the UI renew access tokens silently.
    refresh_token_expire_days: int = 7
    # Login brute-force protection: attempts per (client IP, email) inside the window.
    login_rate_limit_attempts: int = 10
    login_rate_limit_window_seconds: int = 900
    # Forgot-password links: lifetime of the emailed token and where the link points.
    # Empty FRONTEND_URL = use the requesting page's Origin (works with the Vite proxy).
    password_reset_token_expire_minutes: int = 30
    frontend_url: str = ""

    # ── Email ──────────────────────────────────────────────────────────────
    # console = write messages to the log (development); smtp = really send.
    email_backend: Literal["console", "smtp"] = "console"
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_use_tls: bool = True
    smtp_from: str = ""

    # ── Documents (OCR uploads kept on disk) ───────────────────────────────
    upload_dir: str = "uploads"

    # ── Database ───────────────────────────────────────────────────────────
    database_url: str = "sqlite+aiosqlite:///./einvoice.db"

    # ── CORS / hosts ───────────────────────────────────────────────────────
    # Vite dev server origins (5173 default, 5174 fallback) on both hostnames,
    # plus 3000 for Create-React-App / Next style setups.
    allowed_origins: str = (
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:5174,http://127.0.0.1:5174,"
        "http://localhost:3000,http://127.0.0.1:3000"
    )
    # Absolute or relative path to the frontend's built `dist/` folder.  When
    # set and present, the API serves the SPA at "/" with history fallback so
    # frontend + backend ship as one deployable.  Empty = API only.
    frontend_dist: str = ""
    # Comma-separated Host header values accepted in production, e.g.
    # "api.example.com,*.example.com". Empty disables host filtering.
    allowed_hosts: str = ""

    # ── OCR backend ────────────────────────────────────────────────────────
    # "paddle": local PaddleOCR on CPU/GPU (default, free, data stays local).
    # "llamaparse": LlamaIndex Cloud parsing API (hosted, needs LLAMA_CLOUD_API_KEY,
    #               billed per page, documents are uploaded to LlamaIndex).
    ocr_backend: Literal["paddle", "llamaparse"] = "paddle"
    llama_cloud_api_key: str = ""
    llamaparse_tier: Literal["fast", "cost_effective", "agentic", "agentic_plus"] = "cost_effective"
    llamaparse_timeout_seconds: int = 180

    # ── OCR (PDF → OpenCV → PaddleOCR) ─────────────────────────────────────
    ocr_lang: str = "en"
    ocr_dpi: int = 200
    ocr_max_file_mb: int = 20
    ocr_max_pages: int = 20
    ocr_use_gpu: bool = False
    # oneDNN CPU acceleration; off by default because PaddlePaddle 3.3 fails
    # on the OCR models with it enabled (see app/core/ocr_engine.py).
    ocr_enable_mkldnn: bool = False
    # CPU-benchmarked on a GST invoice: "tiny" = PP-OCRv6 tiny (~10 s/page, may miss
    # small totals), "fast" = PP-OCRv6 small (~30 s/page, all fields), "accurate" =
    # PaddleOCR defaults / PP-OCRv6 medium (~3 min/page, highest confidence).
    ocr_model_profile: Literal["tiny", "fast", "accurate"] = "fast"
    # CPU threads for inference; 0 lets PaddlePaddle decide.
    ocr_cpu_threads: int = 0

    # ── Logging ────────────────────────────────────────────────────────────
    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "text"
    log_file: str = ""

    # ── Derived properties ─────────────────────────────────────────────────
    @property
    def origins_list(self) -> list[str]:
        """Returns CORS allowed origins as a parsed list."""
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def hosts_list(self) -> list[str]:
        """Returns allowed Host header values as a parsed list (may be empty)."""
        return [h.strip() for h in self.allowed_hosts.split(",") if h.strip()]

    @field_validator("secret_key")
    @classmethod
    def secret_key_must_be_strong(cls, value: str) -> str:
        """Rejects obviously weak secret keys in non-development environments."""
        if len(value) < 32:
            raise ValueError("SECRET_KEY must be at least 32 characters.")
        return value

    @property
    def is_production(self) -> bool:
        """True when running in a production environment."""
        return self.environment == "production"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Returns the singleton Settings instance (cached after first call).

    Returns:
        The application Settings object populated from .env / environment.
    """
    return Settings()
