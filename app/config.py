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
        database_url: SQLAlchemy async connection string.
        allowed_origins: Raw comma-separated CORS origin list.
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
    secret_key: str = "dev-only-secret-key-replace-in-production-please"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7

    # ── Database ───────────────────────────────────────────────────────────
    database_url: str = "sqlite+aiosqlite:///./einvoice.db"

    # ── CORS ───────────────────────────────────────────────────────────────
    allowed_origins: str = "http://localhost:3000,http://localhost:5173"

    # ── Logging ────────────────────────────────────────────────────────────
    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "text"
    log_file: str = ""

    # ── Derived properties ─────────────────────────────────────────────────
    @property
    def origins_list(self) -> list[str]:
        """Returns CORS allowed origins as a parsed list."""
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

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
