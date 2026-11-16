"""Application configuration loaded from environment variables.

All settings are read from a .env file (or real environment) via
pydantic-settings. No secret should ever be hard-coded here.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal
from urllib.parse import urlsplit

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# The secret shipped in this repository. Usable for local development only —
# it is public, so signing production JWTs with it is the same as not signing
# them at all. Rejected outside ``ENVIRONMENT=development`` (see
# :meth:`Settings.reject_default_secret_outside_development`).
# Public by design and refused outside development (see the validator below).
DEV_SECRET_KEY = "dev-only-secret-key-replace-in-production-please"  # nosec B105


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
        refresh_cookie_enabled: Deliver refresh tokens as an HttpOnly cookie.
        refresh_cookie_name: Name of that cookie.
        refresh_cookie_path: Path the cookie is scoped to.
        refresh_cookie_samesite: SameSite policy (``none`` requires HTTPS).
        refresh_cookie_secure: Force the Secure flag (None = on outside development).
        refresh_token_in_body: Also return the refresh token in the JSON body.
        login_rate_limit_attempts: Failed/total login attempts allowed per window.
        login_rate_limit_window_seconds: Sliding window for the login limiter.
        upload_rate_limit_attempts: OCR uploads/re-runs allowed per user per window.
        upload_rate_limit_window_seconds: Sliding window for the upload limiter.
        mfa_issuer: Issuer label authenticator apps display for TOTP accounts.
        password_reset_token_expire_minutes: Lifetime of forgot-password links.
        frontend_url: Origin the reset link points at (empty = caller's Origin).
        email_backend: ``console`` logs emails; ``smtp`` sends via SMTP_*.
        upload_dir: Folder where OCR uploads are stored (per-workspace subfolders).
        irp_backend: ``mock`` (in-process simulator) or ``nic`` (the real portal).
        irp_base_url: Portal root; the NIC sandbox by default.
        irp_client_id / irp_client_secret: GSP or API credentials.
        irp_username / irp_password: Portal API user for the taxpayer.
        irp_gstin: The GSTIN those credentials act for.
        irp_public_key_path: NIC public key or certificate used to encrypt the login.
        irp_timeout_seconds: Per-request timeout when talking to the portal.
        irp_max_attempts: Tries for a retryable portal failure.
        database_url: SQLAlchemy async connection string.
        allowed_origins: Raw comma-separated CORS origin list.
        allowed_hosts: Raw comma-separated Host header allow-list (production).
        frontend_dist: Path to the built frontend to serve at ``/`` (optional).
        ocr_backend: ``paddle`` (local) or ``llamaparse`` (LlamaIndex Cloud).
        llama_cloud_api_key: API key for the LlamaParse backend.
        llamaparse_tier: LlamaParse parsing tier (cost vs quality).
        llamaparse_timeout_seconds: Max wait for a remote parse job.
        extraction_pipeline: Default pipeline for uploads: ``rules`` (OCR +
            rule-based extraction) or ``ai`` (Azure Vision + Azure OpenAI).
            Clients may choose per upload.
        azure_vision_endpoint / azure_vision_key: Azure AI Vision resource for
            the ``ai`` pipeline's OCR. Optional: without them the ``ai``
            pipeline reads pages with the configured OCR backend.
        azure_openai_endpoint / azure_openai_api_key / azure_openai_deployment /
            azure_openai_api_version: The chat deployment that fills the
            invoice schema. Required for the ``ai`` pipeline.
        azure_timeout_seconds: Per-call timeout for Azure OpenAI.
        azure_vision_timeout_seconds: Budget for the whole Vision submit-and-poll
            exchange, which is a job rather than a request.
        ocr_lang: PaddleOCR language model (``en``, ``hi``, ``ch`` …).
        ocr_dpi: Render resolution when rasterising PDF pages.
        ocr_max_file_mb: Maximum upload size accepted by the OCR endpoint.
        ocr_max_pages: Maximum PDF pages processed per request.
        ocr_use_gpu: Run PaddleOCR on GPU (requires the GPU paddlepaddle build).
        ocr_enable_mkldnn: Enable oneDNN CPU acceleration (off: PaddlePaddle 3.3 bug).
        ocr_model_profile: ``tiny`` / ``fast`` (PP-OCRv6 small, default) / ``accurate``.
        ocr_cpu_threads: Inference threads; 0 = library default.
        single_instance_ok: Allow production to start without Redis and S3,
            for a deliberate one-instance deployment.
        log_level: Python logging level name.
        log_format: Structured JSON or human-readable text output.
        log_file: Optional path for file-based log sink.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        hide_input_in_errors=True,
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
    secret_key: str = DEV_SECRET_KEY
    algorithm: Literal["HS256"] = "HS256"
    access_token_expire_minutes: int = 30
    # Long-lived refresh tokens let the UI renew access tokens silently.
    refresh_token_expire_days: int = 7
    # Refresh tokens are delivered to browsers as an HttpOnly cookie, never in
    # the JSON body: a token JavaScript can read is a token an injected script
    # can steal, and a seven-day refresh token is account takeover rather than
    # a thirty-minute nuisance. The access token stays in the body and lives
    # only in the SPA's memory.
    refresh_cookie_enabled: bool = True
    refresh_cookie_name: str = "einvoice_refresh"
    # Scoped to the auth routes: no other endpoint has any use for it, so it is
    # not attached to (or exposed by) the rest of the API surface.
    refresh_cookie_path: str = "/api/v1/auth"
    # "lax" is right whenever the SPA and API share a site (the Vite proxy, the
    # bundled FRONTEND_DIST deployment, or a shared parent domain) and blocks
    # cross-site use of the cookie outright. A frontend on a genuinely
    # different site needs "none", which requires secure=true.
    refresh_cookie_samesite: Literal["lax", "strict", "none"] = "lax"
    # Empty = "secure outside development", which is what you want; set it
    # explicitly only for an unusual deployment (e.g. staging over plain HTTP).
    refresh_cookie_secure: bool | None = None
    # Also return the refresh token in the login/refresh JSON body. Off by
    # default — turn it on only for non-browser API clients that cannot keep a
    # cookie jar, and understand that a browser SPA doing this undoes the point
    # of the cookie.
    refresh_token_in_body: bool = False
    # Login brute-force protection: attempts per (client IP, email) inside the window.
    login_rate_limit_attempts: int = 10
    login_rate_limit_window_seconds: int = 900
    # OCR is the most expensive thing a user can ask for — tens of seconds of
    # CPU per page — so uploads and re-runs are throttled per user.
    upload_rate_limit_attempts: int = 30
    upload_rate_limit_window_seconds: int = 600
    # Shown in authenticator apps next to the account name.
    mfa_issuer: str = "E-Invoice"
    # Whether X-Forwarded-For may be believed when identifying the caller.
    # Only turn this on when a reverse proxy you control sets the header and
    # strips any value the client sent: otherwise anyone can rotate the header
    # per request and walk straight past the rate limiters.
    trust_proxy_headers: bool = False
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

    # ── Documents (uploaded scans) ─────────────────────────────────────────
    # "local": files under UPLOAD_DIR. Correct for one instance only — a second
    #          replica cannot see what the first wrote, and the OCR worker
    #          cannot read what the API just stored.
    # "s3":    any S3-compatible service (AWS, MinIO, R2, Spaces); required as
    #          soon as more than one process handles documents.
    storage_backend: Literal["local", "s3"] = "local"
    upload_dir: str = "uploads"
    s3_bucket: str = ""
    # Empty endpoint = real AWS S3; set it for MinIO / R2 / Spaces.
    s3_endpoint_url: str = ""
    s3_region: str = ""
    s3_access_key_id: str = ""
    s3_secret_access_key: str = ""
    s3_prefix: str = "documents"

    # ── Production safety ──────────────────────────────────────────────────
    # In production the single-process defaults below (local uploads, in-process
    # OCR, in-memory login limiter) are refused at startup, because they are
    # silently wrong the moment a second replica starts. Set this to run one
    # instance on purpose — a pilot on a single VM — and accept that scaling it
    # out later means changing configuration, not just replica count.
    single_instance_ok: bool = False

    # ── Redis (shared queue + rate limiting) ───────────────────────────────
    # Empty = single-process mode: OCR runs as a FastAPI background task and the
    # login limiter counts in memory. Both are correct for one worker and wrong
    # for several — set REDIS_URL to make them shared and durable.
    redis_url: str = ""
    # Where enqueued OCR jobs are read from; must match the worker's queue.
    queue_name: str = "einvoice:ocr"
    # Give up on an OCR job after this long. A 20-page scan at the "accurate"
    # profile can legitimately take minutes, so this is generous.
    job_timeout_seconds: int = 1800

    # ── Invoice Registration Portal (IRP / GSP) ────────────────────────────
    # "mock":  in-process simulator. The whole submission path runs and the IRN
    #          it returns is the real one for the document, but nothing is filed
    #          with the government and its signatures are not signatures.
    # "nic":   the real portal (or a GSP proxying it unchanged). Needs the
    #          credentials below and NIC's public key, and refuses to start
    #          without them.
    irp_backend: Literal["mock", "nic"] = "mock"
    # Sandbox by default: pointing at production takes a deliberate edit.
    irp_base_url: str = "https://einv-apisandbox.nic.in"
    irp_client_id: str = ""
    irp_client_secret: str = ""
    irp_username: str = ""
    irp_password: str = ""
    # The GSTIN these credentials belong to. An invoice whose seller GSTIN is
    # anything else is refused before it reaches the portal.
    irp_gstin: str = ""
    # NIC's public key or certificate (PEM or DER), used to encrypt the login.
    irp_public_key_path: str = ""
    irp_timeout_seconds: int = 30
    # Total tries for a *retryable* failure (network, 5xx). A document the
    # portal understood and refused is never retried.
    irp_max_attempts: int = 3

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

    # ── Extraction pipelines ───────────────────────────────────────────────
    # "rules": OCR backend above + rule-based extraction (default, free, local).
    # "ai":    Azure AI Vision OCR (optional) + Azure OpenAI structured extraction;
    #          billed per page, document text is sent to Azure. The client picks
    #          per upload; this is only the default.
    extraction_pipeline: Literal["rules", "ai"] = "rules"
    azure_vision_endpoint: str = ""
    azure_vision_key: str = ""
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_deployment: str = "gpt-4.1"
    # The GA version gpt-4.1 deployments are documented against; the earlier
    # previews are being retired.
    azure_openai_api_version: str = "2024-10-21"
    azure_timeout_seconds: int = 90
    # Reading a long scan is slower than answering about it: Read is an
    # asynchronous job and a 15-page PDF routinely takes minutes.
    azure_vision_timeout_seconds: int = 240

    # ── OCR (PDF → OpenCV → PaddleOCR) ─────────────────────────────────────
    ocr_lang: str = "en"
    ocr_dpi: int = 200
    ocr_max_file_mb: int = 20
    ocr_max_pages: int = 20
    # OCR jobs allowed to run at once. Each pins a worker thread for tens of
    # seconds, so this bounds how much of the pool document intake can take.
    ocr_max_concurrent_jobs: int = 2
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
    # Optional metadata-only Pydantic Logfire telemetry. Never expose this in API schemas.
    logfire_enabled: bool = False
    logfire_token: SecretStr = SecretStr("")
    logfire_service_name: str = "e-invoice-backend"

    # ── Derived properties ─────────────────────────────────────────────────
    @property
    def uses_redis(self) -> bool:
        """True when a shared queue and rate limiter are configured."""
        return bool(self.redis_url.strip())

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
    def secret_key_must_be_long_enough(cls, value: str) -> str:
        """Rejects secret keys that are too short to be a meaningful HMAC key."""
        if len(value) < 32:
            raise ValueError("SECRET_KEY must be at least 32 characters.")
        return value

    @model_validator(mode="after")
    def reject_default_secret_outside_development(self) -> Settings:
        """Refuses to start with the repository's public dev key off development.

        The length check above cannot catch this on its own: the shipped default
        is 49 characters, so without this an environment that simply forgot to
        set ``SECRET_KEY`` would boot happily and sign every JWT with a key that
        anyone can read in the source tree.
        """
        if self.secret_key == DEV_SECRET_KEY and self.environment != "development":
            raise ValueError(
                f"SECRET_KEY is still the built-in development key while "
                f"ENVIRONMENT={self.environment}. Generate a real one, e.g. "
                "`python -c \"import secrets; print(secrets.token_urlsafe(48))\"`."
            )
        return self

    @property
    def irp_is_live(self) -> bool:
        """True when submissions actually reach the government portal."""
        return self.irp_backend == "nic"

    @property
    def refresh_cookie_is_secure(self) -> bool:
        """Whether the refresh cookie carries ``Secure``.

        Defaults to on everywhere but development, where the dev server is
        plain HTTP and a Secure cookie would simply never be stored.
        ``SameSite=None`` is meaningless without it, so that forces it on.
        """
        if self.refresh_cookie_secure is not None:
            return self.refresh_cookie_secure
        return self.environment != "development" or self.refresh_cookie_samesite == "none"

    @model_validator(mode="after")
    def reject_placeholder_secrets(self) -> Settings:
        """Refuses a key that is obviously the example file's, not a real one.

        The length check alone lets ``change-me-generate-a-real-secret-key...``
        through, and it is in the public repository — it would sign every JWT,
        MFA challenge and at-rest ciphertext in the deployment.
        """
        if self.environment == "development":
            return self
        lowered = self.secret_key.lower()
        if any(marker in lowered for marker in ("change-me", "changeme", "replace-me", "replaceme", "your-secret")):
            raise ValueError(
                "SECRET_KEY still looks like the placeholder from .env.example. Generate one with "
                "`python -c \"import secrets; print(secrets.token_urlsafe(64))\"`."
            )
        return self

    @model_validator(mode="after")
    def require_azure_for_the_ai_default(self) -> Settings:
        """Refuses ``EXTRACTION_PIPELINE=ai`` without an Azure OpenAI deployment to call.

        The AI pipeline can still be *offered* without being the default; this
        only stops a deployment whose every upload would fail at once.
        """
        if self.extraction_pipeline == "ai" and not (
            self.azure_openai_endpoint and self.azure_openai_api_key and self.azure_openai_deployment
        ):
            raise ValueError(
                "EXTRACTION_PIPELINE=ai needs AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY and "
                "AZURE_OPENAI_DEPLOYMENT; set them or use EXTRACTION_PIPELINE=rules."
            )
        return self

    @model_validator(mode="after")
    def require_irp_credentials_for_the_live_backend(self) -> Settings:
        """Refuses to start with ``IRP_BACKEND=nic`` and nothing to log in with.

        A missing credential would otherwise surface as a failed submission at
        the worst possible moment — after a user has built an invoice and
        pressed Submit.
        """
        if self.irp_backend != "nic":
            return self
        missing = [
            name
            for name, value in (
                ("IRP_CLIENT_ID", self.irp_client_id),
                ("IRP_CLIENT_SECRET", self.irp_client_secret),
                ("IRP_USERNAME", self.irp_username),
                ("IRP_PASSWORD", self.irp_password),
                ("IRP_GSTIN", self.irp_gstin),
                ("IRP_PUBLIC_KEY_PATH", self.irp_public_key_path),
            )
            if not value.strip()
        ]
        if missing:
            raise ValueError(
                "IRP_BACKEND=nic requires " + ", ".join(missing) + ". "
                "Use IRP_BACKEND=mock to run without a portal account."
            )
        return self

    @model_validator(mode="after")
    def refuse_unusable_production_settings(self) -> Settings:
        """Catches CORS settings that are syntactically fine and match nothing.

        ``ALLOWED_ORIGINS`` is a comma-separated list of exact origins. A ``*``
        in it looks like a wildcard and is not one — Starlette only wildcards on
        the bare string, and credentialed requests forbid that anyway — so the
        browser gets no ``Access-Control-Allow-Origin`` and every call fails
        with a CORS error that names nothing.
        """
        if self.environment != "production":
            return self
        problems: list[str] = []
        for origin in self.origins_list:
            if origin == "*" or origin.startswith("["):
                problems.append(
                    f"ALLOWED_ORIGINS contains {origin!r}. This is a comma-separated list of exact "
                    "origins; a wildcard cannot be used with credentialed requests."
                )
        if problems:
            raise ValueError(" ".join(problems))
        return self

    @model_validator(mode="after")
    def enforce_secure_transport_settings(self) -> Settings:
        """Refuse debug/cleartext sessions outside development and invalid browser origins."""
        for origin in self.origins_list:
            if origin == "*" and self.environment == "development":
                continue
            parsed = urlsplit(origin)
            if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username
                    or parsed.password or parsed.query or parsed.fragment or parsed.path not in ("", "/")):
                raise ValueError("ALLOWED_ORIGINS must contain exact HTTP(S) origins without credentials, paths or queries.")
        if self.frontend_url:
            parsed = urlsplit(self.frontend_url)
            if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username
                    or parsed.password or parsed.query or parsed.fragment or parsed.path not in ("", "/")):
                raise ValueError("FRONTEND_URL must be an HTTP(S) origin without credentials, paths or queries.")
        if self.environment != "development":
            if self.debug:
                raise ValueError("DEBUG must be false outside development.")
            if self.refresh_cookie_enabled and not self.refresh_cookie_is_secure:
                raise ValueError("Refresh cookies must use Secure outside development.")
            if self.email_backend == "smtp" and self.smtp_port != 465 and not self.smtp_use_tls:
                raise ValueError("SMTP must use STARTTLS or implicit TLS on port 465 outside development.")
        for name in ("access_token_expire_minutes", "refresh_token_expire_days", "password_reset_token_expire_minutes",
                     "login_rate_limit_attempts", "login_rate_limit_window_seconds", "upload_rate_limit_attempts",
                     "upload_rate_limit_window_seconds", "ocr_max_file_mb", "ocr_max_pages", "ocr_max_concurrent_jobs"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name.upper()} must be greater than zero.")
        return self

    @model_validator(mode="after")
    def refuse_unsafe_production_defaults(self) -> Settings:
        """Makes the multi-instance configuration the default in production.

        The single-process defaults are correct for one worker and quietly
        wrong for several: a second replica cannot see the first one's uploads,
        an OCR job dies with the process that started it, and the login limiter
        counts per worker. Previously the README pointed this out; now the app
        refuses to start until it is either configured for a fleet or told, in
        so many words, that one instance is intended.

        Host filtering is required outright. ``ALLOWED_HOSTS=*`` is an explicit
        way to say "anything", which is different from forgetting.
        """
        if self.environment != "production":
            return self

        problems: list[str] = []
        if not self.single_instance_ok:
            if not self.uses_redis:
                problems.append(
                    "REDIS_URL is empty, so OCR jobs run in-process and die with the API, and "
                    "login attempts are counted per worker"
                )
            if self.storage_backend != "s3":
                problems.append(
                    "STORAGE_BACKEND is 'local', so a second replica (or the worker) cannot "
                    "read what this one stored"
                )
        if not self.hosts_list:
            problems.append(
                "ALLOWED_HOSTS is empty, so Host-header filtering is off (use '*' to allow any "
                "host deliberately)"
            )

        if problems:
            raise ValueError(
                "Refusing to start in production: "
                + "; ".join(problems)
                + ". Configure Redis and S3-compatible storage, or set SINGLE_INSTANCE_OK=true "
                "to run exactly one instance on purpose."
            )
        return self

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
