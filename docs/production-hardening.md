# Production hardening — 16 November 2026

This review fixed verified defects in both repositories. It does not certify that
the system has no remaining vulnerabilities, nor does it turn the development
machine into a production deployment. Existing uncommitted work was preserved.

## Security and correctness changes

| Area | Result |
| --- | --- |
| Account/session identity | JWTs bind to immutable account IDs; expiry and account claims are required. Reusing a former email address cannot inherit its sessions. |
| JWT dependency | Replaced python-jose/ecdsa with PyJWT; only HS256 is accepted. |
| Browser sessions | Trusted-origin checks protect cookie refresh/logout. Frontend guards stale account/workspace responses and serializes refresh/logout across tabs using Web Locks. Temporary network failures preserve drafts and offer retry. |
| Password and MFA changes | Reset tokens, recovery codes and credential-version increments are atomic. MFA challenges respect revocation. Pending reset links are invalidated by credential changes. Passwords are limited to bcrypt's 72 UTF-8 bytes. |
| Authorization | Null role updates cannot remove client-portal scope; unbound client users fail closed. Administrator self-password changes require the current-password flow. |
| Bootstrap | First-admin registration is serialized. SQLite concurrency is tested; PostgreSQL uses a nonblocking transaction advisory lock. |
| Upload ingress | Request bodies are bounded before JSON/multipart parsing; file reads are bounded and closed. The reverse proxy has a second body limit. |
| OCR resources | Before allocating image buffers: 25M pixels/page, 100M pixels/PDF. Output limits: 4,000 lines/page, 2M text characters/document. Table reconstruction is bounded to 1,000 positioned lines and 5M comparisons. Oversized work returns 413. PDFs above the page limit fail before provider upload/rasterization; processing never silently drops later pages. |
| Stored documents | SQL queries include workspace ownership. Storage keys and source hashes are checked. Retry/index/link operations use atomic claims. Files are removed only after deletion commits. |
| Citations | Field evidence must belong to its cited page. Provider errors are sanitized. Preview rendering is bounded before rasterization. |
| Invoices | Finite values and database ranges are enforced. Discount arithmetic uses server rounding; totals cannot become negative. Overdue cache results are published only after commit. Frontend edits survive query refetches and numeric blanks remain blanks. |
| Browser/server hygiene | Security headers and API no-store responses; access logs omit query values; request IDs exclude control characters. Validation responses omit rejected input values. Hidden files are blocked in SPA and asset serving. |
| Configuration | Debug mode and insecure session cookies are rejected outside development. SMTP must use TLS outside development. Origins/redirect origins and positive resource/session settings are validated. Settings validation errors hide input values. |
| Delivery/CI | Migration service gates API/workers; optional telemetry/visual dependencies are build options. Compose passes selected SMTP, telemetry and extraction settings without copying `.env` into the image. CI uses the 0.99 extraction gate and corrected sibling checkout layout. |

## Verification

- Full backend regression run: **506 passed, 1 optional real-OCR test skipped**.
- Frontend unit/component tests: **85 passed**; production build and TypeScript checks passed.
- Live frontend API integration against a disposable local database: **13 passed,
  1 optional OCR test skipped**, repeated successfully on the same disposable database.
- Bandit static scan: **zero findings**. Ruff passed.
- `npm audit`: **zero known vulnerabilities** after Vite/Vitest/transitive updates.
- Declared Python dependency audit, including observability and retrieval extras:
  **zero known vulnerabilities across 163 resolved packages** after JWT migration and Pillow 13 update.
- After installing Pillow 13: **107 image/document/ingress checks passed, 1 skipped**;
  real CLIP image/text encoding produced finite 512-dimensional vectors. A fresh
  local PaddleOCR upload also scored **1.000 macro F1, 11/11 golden fields exact**.
- Final page-limit/provider regression run: **88 passed, 1 skipped**.
- The existing extraction replay scored **1.000 macro F1 on eleven fields of one
  invoice**, passing the 0.99 gate. This remains a small regression dataset, not
  evidence for 99% accuracy on arbitrary unseen invoices.

Local machine-readable reports are in ignored `.qa-verification/`:
`api-evaluation.json`, `pip-audit-final.json`, and `bandit-final.json`. Deterministic
API evaluation summaries were also acknowledged by the configured Logfire project.
Tests use disposable data and captured/simulated external services; no existing
account passwords were reset and no real email or government filing was sent.

## Rollout and remaining deployment requirements

**Existing sessions must sign in again.** Pre-hardening email-only JWTs are
intentionally rejected. The database/encryption master key was not rotated.
Logout revokes the refresh credential; an issued bearer access token remains
valid until expiry. Password reset/change revokes earlier access credentials too.
Browsers without Web Locks retain per-page refresh protection only.

Apply `alembic upgrade head`, deploy API and worker code together, and rebuild the
frontend. Docker installs observability support by default. Build with
`--build-arg INSTALL_VISUAL_RETRIEVAL=true` when local CLIP indexing is required;
this adds substantial model/runtime dependencies. Keep model caches persistent.

The current local configuration is still development mode, console email and
simulated IRP. Actual production needs:

- A hostname and HTTPS, strong independent secrets, exact trusted origins/hosts,
  and private access to database, Redis, object storage and metrics.
- SMTP credentials and an inbox delivery test for password resets.
- Authorized live IRP/GSP credentials and sandbox verification before filings.
- PostgreSQL, durable queue/storage, backup restoration, monitoring, key rotation
  and a deployment-specific load test.

Docker is unavailable in this session, so the container build, Caddy behavior,
PostgreSQL locking branch, multi-container startup and restore drill were not
executed locally. Their YAML/configuration was reviewed and parsed; existing CI
jobs cover container/PostgreSQL/restore checks and must pass before deployment.

The shared developer virtual environment also contains unrelated Streamlit,
whose Pillow <13 constraint conflicts with the application's patched Pillow 13.
Deploy from a clean environment using the declared requirement files or the
Dockerfile. The application checks above ran with Pillow 13; Streamlit is absent
from the 163-package application dependency graph.

Security references:
[python-jose advisory](https://github.com/advisories/GHSA-3qf3-8w2g-rqmx),
[PyJWT verification rules](https://pyjwt.readthedocs.io/en/stable/api.html),
[Pillow 13 release notes](https://pillow.readthedocs.io/en/stable/releasenotes/13.0.0.html),
[Caddy request-body limits](https://caddyserver.com/docs/caddyfile/directives/request_body).
