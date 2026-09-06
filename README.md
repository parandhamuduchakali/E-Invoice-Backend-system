# E-Invoice Backend System

A **FastAPI** backend for Indian GST e-invoicing: clients, invoices with per-item HSN and GST split
(CGST + SGST vs IGST), INV-01 v1.1 JSON generation for the Invoice Registration Portal (IRP), IRN
recording, and scanned-invoice intake through an OCR pipeline (PDF → OpenCV → PaddleOCR).

Its companion UI lives in [E-Invoice-Frontend-System](../E-Invoice-Frontend-System) (React + Vite). The two
connect in one of two ways, described in [Connecting the frontend](#connecting-the-frontend).

---

## Features

- **Authentication** — JWT access + refresh tokens (register, login, refresh, `/me`); login attempts are rate limited
- **Clients** — buyers with GSTIN, legal name, state code, place of supply (`BuyerDtls`)
- **Seller profile** — GSTIN, legal name, registered address on the user (`SellerDtls`)
- **Invoices** — tax invoice / credit note / debit note, supply type, reverse charge, ship-to and
  dispatch-from blocks, line items with HSN/SAC, unit, item discount and item GST rate;
  totals and the tax split are computed server-side
- **GST e-invoicing** — GSTIN check-digit validation, readiness checklist, INV-01 v1.1 payload,
  IRN / acknowledgement / signed-QR recording (locks the invoice afterwards)
- **OCR** — upload a PDF or image, get recognised text plus extracted GST fields
- **Documents** — every upload is stored (deduplicated by content hash) with its OCR result, can be re-run after a failure, downloaded, and linked to the invoice it produced
- **Dashboard stats**, structured logging, typed error responses, async SQLAlchemy, Swagger UI at `/docs`
- **Optional SPA hosting** — serves the built frontend from `/` so both deploy as one service

---

## Project structure

```
E-Invoice-Backend-system/
├── app/
│   ├── main.py                     # FastAPI factory, CORS, optional frontend mount
│   ├── config.py                   # pydantic-settings — reads from .env
│   ├── database.py                 # Async SQLAlchemy engine, SQLite FK pragma
│   ├── logging_config.py           # JSON / text logging, request-id filter, warning capture
│   ├── middleware.py               # X-Request-ID + one access line per request
│   ├── exceptions.py               # AppError hierarchy → consistent {error, detail} JSON
│   ├── models/                     # User (seller), Client (buyer), Invoice + LineItem
│   ├── schemas/                    # Pydantic request/response models (user, client, invoice, gst, ocr)
│   ├── core/
│   │   ├── security.py             # bcrypt + JWT
│   │   ├── dependencies.py         # get_current_user
│   │   ├── gst.py                  # GSTIN checksum, state codes, pincode/HSN validators
│   │   ├── permissions.py          # roles, permission matrix, require() dependency
│   │   └── ocr_engine.py           # OcrEngine protocol + lazy PaddleOCR adapter
│   ├── services/
│   │   ├── auth_service.py
│   │   ├── user_service.py         # members, roles, client-portal users, profile
│   │   ├── client_service.py
│   │   ├── invoice_service.py      # numbering, GST tax split, IRN recording
│   │   ├── einvoice_service.py     # INV-01 readiness rules + payload builder
│   │   └── ocr_service.py          # PDF→image, OpenCV clean-up, field extraction
│   └── api/v1/endpoints/           # auth, users, clients, invoices, gst, ocr
├── tests/                          # pytest, in-memory SQLite
├── s_data/                         # sample GST invoice (PNG + PDF) for manual OCR checks
├── .env.example
├── requirements.txt                # everything: API, OCR stack, LlamaParse client, tests
└── pyproject.toml                  # ruff + pytest config
```

---

## Quick start

```bash
git clone <repo> && cd E-Invoice-Backend-system

# Keep the venv OUTSIDE OneDrive / cloud-synced folders (see Notes)
python -m venv C:\venvs\einvoice          # Windows
C:\venvs\einvoice\Scripts\activate
pip install -r requirements.txt           # API + OCR stack + LlamaParse client (~1.5 GB, mostly PaddlePaddle)

copy .env.example .env                    # then set SECRET_KEY (>= 32 chars) and, optionally, LOG_FILE
uvicorn app.main:app --reload             # http://127.0.0.1:8000/docs
```

Everything is in one `requirements.txt`, including the OCR stack (PaddlePaddle + PaddleOCR + OpenCV +
PyMuPDF, about a minute per page on CPU) and the `llama-cloud` client. OCR and LlamaParse imports are lazy,
so the API still starts if those packages are missing and `/ocr/status` reports `available: false`.

**Schema changes.** On startup the API creates missing tables and, for SQLite, reconciles an existing
database automatically: new columns are added to populated tables (with model defaults) and empty tables
whose layout changed are rebuilt. Actions are logged as `SQLite auto-migration: …`. Your data is kept.
For PostgreSQL or other production databases use a real migration tool (e.g. Alembic).

---

## Connecting the frontend

The frontend repo is expected as a sibling folder: `../E-Invoice-Frontend-System`.

### Development — two servers, Vite proxy

```
browser ──► Vite dev server :5173 ──/api──► FastAPI :8000
```

1. Start this API: `uvicorn app.main:app --reload` (port 8000).
2. In the frontend: `npm install && npm run dev` (port 5173).
   Vite proxies `/api` and `/health` to `http://127.0.0.1:8000`, so the browser talks to one origin
   and **no CORS configuration is needed**.
3. Or start both at once from the frontend folder: `npm run dev:all` (PowerShell) or
   `npm run dev:all:sh` (bash) — see `scripts/dev-all.*` there.

If the frontend runs on a different origin instead of through the proxy, its origin must be in
`ALLOWED_ORIGINS`. The default already includes `localhost` and `127.0.0.1` on ports 5173, 5174 and 3000.

### Production — one service

```
browser ──► FastAPI :8000 ──► /api/v1/...      (API)
                           └─► /, /invoices/42  (SPA index.html + assets)
```

1. Build the frontend: `npm run build` → `E-Invoice-Frontend-System/dist/`.
2. Point this API at it in `.env`:
   ```env
   FRONTEND_DIST=../E-Invoice-Frontend-System/dist
   ```
3. Run `uvicorn app.main:app`. The API serves `index.html` at `/` with history fallback (so
   `/invoices/42` loads the SPA on refresh), static files from `/assets`, and keeps `/api/*`,
   `/docs` and `/health` for itself. Leave `FRONTEND_DIST` empty to run API-only behind a separate
   static host — in that case build the frontend with `VITE_API_BASE_URL=https://your-api`.

### Contract

The frontend's `src/api/types.ts` mirrors the Pydantic schemas here with identical snake_case field
names, and its live-totals preview (`src/lib/invoiceMath.ts`) duplicates the rounding in
`app/services/invoice_service.py`. When you change a schema or the tax math, update both.

---

## Roles and permissions

Every account has a **role**. A **workspace** is the account of a manager or admin; clients and invoices are
stored against the workspace owner's id. **Members** (engineers, client users) belong to a workspace through
`organization_id` and work on its data. The first account registered on an empty database becomes `admin`;
existing databases get their oldest user promoted at startup.

| Permission | admin | manager | engineer | client |
|---|:-:|:-:|:-:|:-:|
| View dashboard, invoices, clients | ✔ | ✔ | ✔ | ✔ (own client only) |
| Create / edit clients and invoices | ✔ | ✔ | ✔ | — |
| Delete clients / invoices | ✔ | ✔ | — | — |
| Generate INV-01 JSON, readiness | ✔ | ✔ | ✔ | — |
| Record IRN / acknowledgement | ✔ | ✔ | — | — |
| Edit GST seller profile | ✔ | ✔ | — | — |
| Run OCR | ✔ | ✔ | ✔ | — |
| Manage users | all workspaces | own workspace | — | — |
| Act on another workspace (`X-Workspace-Id`) | ✔ | — | — | — |

* **client** users are created by a manager with `role=client` and a `client_id`; every list, detail and
  dashboard call is forced onto that client, and a request for another client's data is a `403`.
* Managers may assign `manager`, `engineer` and `client`; only admins may assign `admin`. Nobody can change
  their own role or deactivate themselves. Managers can reset a member's password (`PATCH /users/{id}` with
  `password`); everyone can change their own via `POST /users/me/password`.
* Admins may read and manage another workspace by sending `X-Workspace-Id: <owner id>` (the owner must be a
  manager/admin account). Anyone else sending the header gets `403`; an id that is not a workspace owner is `404`.
  Without the header everyone, admins included, works in their own workspace.
* A client with invoices cannot be deleted (`409`); cancel or delete its invoices first.
* The matrix lives in `app/core/permissions.py` (`GET /api/v1/users/roles` returns it) and is mirrored by
  the frontend only to hide controls — the API always enforces it.

| Endpoint | Purpose |
|---|---|
| `GET /users/` | List manageable users (admin: all; manager: workspace) |
| `POST /users/` | Create a member: `email`, `full_name`, `password`, `role`, `client_id` (for client users) |
| `PATCH /users/{id}` | Change `role`, `client_id`, `is_active`, `full_name` |
| `PATCH /users/me` | Own name/email; seller fields need `seller_profile:write` |
| `POST /users/me/password` | Change own password (current password re-verified) |
| `GET /users/workspace` | Profile of the workspace owner (seller details for members) |

---

## API reference

All routes are under `/api/v1`. Authenticate with `POST /auth/login`, then send
`Authorization: Bearer <token>`.

| Area | Endpoints |
|---|---|
| Auth | `POST /auth/register` (creates a manager; first account = admin) · `POST /auth/login` (returns `access_token` + `refresh_token`; `429` + `Retry-After` after too many attempts) · `POST /auth/refresh` (`refresh_token` → new pair) · `POST /auth/forgot-password` (`email`; always `202`) · `POST /auth/reset-password` (`token`, `new_password`; `204`) · `GET /auth/me` |
| Seller profile | `PATCH /users/me` — `legal_name`, `trade_name`, `gstin`, `address1`, `address2`, `location`, `pincode`, `state_code`, `phone` |
| Clients | `GET/POST /clients/` · `GET/PATCH/DELETE /clients/{id}` — includes `gstin`, `legal_name`, `trade_name`, `state_code`, `place_of_supply` |
| Invoices | `GET /invoices/stats?client_id` (per-status counts/amounts) · `GET /invoices/?page&size&status&search&client_id` · `POST /invoices/` (`source_reference` blocks duplicate imports; `document_id` links the stored scan) · `GET/PATCH/DELETE /invoices/{id}` (responses carry `allowed_status_transitions`) |
| GST e-invoice | `GET /invoices/{id}/einvoice/readiness` · `GET /invoices/{id}/einvoice` · `POST /invoices/{id}/irn` |
| GST reference | `GET /gst/state-codes` · `GET /gst/validate-gstin?gstin=` |
| OCR | `GET /ocr/status` · `POST /ocr/extract` (multipart `file`; query `preprocess`, `deskew`, `denoise`, `binarize`, `use_text_layer`, `dpi`) — stores the file and returns `document_id` / `duplicate` |
| Documents | `GET /documents/` · `GET /documents/{id}` (text + extracted fields) · `GET /documents/{id}/file` · `POST /documents/{id}/retry` · `DELETE /documents/{id}` (`409` while linked to an invoice) |

Interactive docs with every request/response schema: `http://127.0.0.1:8000/docs`.

### Invoice fields (GST)

- `document_type`: `INV` (default) · `CRN` · `DBN` — notes require `preceding_invoice_number` and `preceding_invoice_date`
- `supply_type`: `B2B` (default) · `B2C` · `SEZWP` · `SEZWOP` · `EXPWP` · `EXPWOP` · `DEXP`
- `reverse_charge`, `igst_on_intra`, `place_of_supply` (2-digit state; defaults from the client)
- `dispatch_from`, `ship_to` (optional blocks)
- `tax_rate` (default GST %), `discount` (invoice-level), `notes`, `terms`
- `line_items[]`: `description`, `hsn_code` (4–8 digits, required for IRP), `is_service`, `unit`, `quantity`, `unit_price`, `discount`, `gst_rate`

**Tax split.** Each item is priced individually. Seller `state_code` equal to the place of supply →
CGST + SGST; otherwise, and always for SEZ and exports → IGST. `igst_on_intra` forces IGST. Exports
use buyer GSTIN `URP`, state `96`, pincode `999999`.

**IRN lock.** After `POST /invoices/{id}/irn`, only `status`, `notes` and `terms` may change and
the invoice cannot be deleted.

### Invoice numbering

`INV-{YEAR}-{SEQ:04d}`, sequential per owner and year, derived from the highest existing number
(deletions never cause reuse). Uniqueness is per owner.

### Invoice status lifecycle

```
draft ──→ sent ──→ paid
  │         │  ╲
  │         │   ╲──→ overdue ──→ paid
  ╰─────────┴────────┴──────→ cancelled
```

Only these moves are accepted; anything else (`paid → sent`, `draft → paid`, …) is a `422 BUSINESS_RULE_VIOLATION`
naming the allowed targets, and every invoice response lists them in `allowed_status_transitions`. `paid` and
`cancelled` are terminal and immutable. `sent` invoices whose `due_date` has passed are marked `overdue`
automatically whenever the list or dashboard stats are read, so no scheduler is needed.

### Error responses

```json
{ "error": "NOT_FOUND", "detail": "Invoice with id '99' was not found." }
```

| HTTP | `error` | When |
|---|---|---|
| 400 | `BAD_REQUEST` | Malformed upload / request |
| 401 | `AUTHENTICATION_ERROR`, `INVALID_TOKEN` | Missing, invalid or expired credentials |
| 403 | `PERMISSION_DENIED` | Another user's resource, role without the permission, non-admin `X-Workspace-Id` |
| 404 | `NOT_FOUND` | Resource does not exist |
| 409 | `CONFLICT` | Duplicate email, client email, invoice number, IRN or source document; deleting a client/document that is still referenced |
| 413 | `PAYLOAD_TOO_LARGE` | OCR upload over `OCR_MAX_FILE_MB` |
| 422 | `BUSINESS_RULE_VIOLATION` | Editing a paid/registered invoice, not IRP-ready, … |
| 422 | *(FastAPI validation)* | Schema validation — `detail` is a list |
| 429 | `RATE_LIMITED` | Too many login attempts; `Retry-After` header in seconds |
| 503 | `SERVICE_UNAVAILABLE` | OCR dependencies not installed, or the OCR engine failed (the document is kept as `failed` for a retry) |

---

## OCR pipeline

`POST /ocr/extract` runs, in `app/services/ocr_service.py`:

1. **Rasterise** — PyMuPDF renders PDF pages at `OCR_DPI`; images are decoded directly.
2. **Clean up (OpenCV)** — grayscale → upscale small images to 1600 px → optional median denoise →
   skew estimation and rotation → optional adaptive threshold.
3. **Recognise (PaddleOCR)** — detection + recognition; `fast` profile (PP-OCRv6 small) by default.
4. **Extract** — line-aware label/value pairing (tables come out one cell per line), GSTINs verified
   by check digit, wrapped 64-hex IRN re-joined, HSN codes from the item table column, dates, totals,
   GST rates, place of supply, state codes, reverse charge, currency, plus every `Label: value` pair
   in `key_values`.

Defaults were tuned on a real GST invoice: denoise is **off** (it smeared small table text), deskew on.
Turn `denoise=true` / `binarize=true` on for noisy paper scans.

### Choosing a model profile (CPU only, no GPU)

Measured on the sample GST invoice, same machine, same run:

| `OCR_MODEL_PROFILE` | Models | Time / page | Mean confidence | GST fields found |
|---|---|---|---|---|
| `tiny` | PP-OCRv6 tiny det + rec (≈ 6 MB) | ~10 s | 0.978 | 6 of 7 — missed the total amount |
| `fast` (default) | PP-OCRv6 small det + rec (≈ 27 MB) | ~30 s | 0.991 | 7 of 7 |
| `accurate` | PP-OCRv6 medium det + rec (≈ 130 MB) | ~3 min | 0.997 | 7 of 7 |

PP-OCRv5 mobile (the previous default) took ~87 s with 0.974 confidence in the same run, so PP-OCRv6
small is both faster and more accurate. Use `tiny` only on very constrained hardware, and `accurate`
when a page is dense or the scan is poor. No GPU is required for any profile; set `OCR_USE_GPU=true`
with the GPU PaddlePaddle build to speed all of them up.

### Alternative backend: LlamaParse (LlamaIndex Cloud)

`OCR_BACKEND=llamaparse` replaces the local pipeline with LlamaIndex's hosted parser: the PDF or image is
uploaded to LlamaIndex Cloud, parsed there (layout-aware, strong on tables) and text/markdown come back
per page. The same field extraction and the same `/ocr/extract` response shape apply; `engine` reports
`llamaparse` and `profile` reports the tier.

```bash
# the llama-cloud client is already in requirements.txt
# .env
OCR_BACKEND=llamaparse
LLAMA_CLOUD_API_KEY=llx-...
LLAMAPARSE_TIER=cost_effective      # fast | cost_effective | agentic | agentic_plus
```

Trade-offs versus local PaddleOCR: no models to download and no CPU load, usually better table structure,
but it needs network access and an API key, is billed in credits per page, and **invoice contents
(GSTINs, amounts, addresses) leave your machine** — check LlamaIndex's data-retention terms first.
PaddleOCR remains the default because it is free and keeps data local. The LlamaParse adapter is covered
by mocked tests only; a live run needs an API key.

---

## Forgot password

1. `POST /auth/forgot-password` with the account email. The API always answers `202`, so it cannot be used to
   discover registered addresses. If an active account matches, a URL-safe token is generated, only its SHA-256
   is stored (`password_reset_tokens`), older open tokens are voided, and an email with
   `<FRONTEND_URL>/reset-password?token=…` is sent. Both endpoints share the login rate limiter.
2. The frontend's `/reset-password` page posts the token and the new password to `POST /auth/reset-password`.
   The token is single-use and expires after `PASSWORD_RESET_TOKEN_EXPIRE_MINUTES`; unknown, used or expired
   tokens return `400 BAD_REQUEST`.
3. A successful reset increments the user's `token_version`. Every JWT carries it as `ver`, so all access and
   refresh tokens issued before the reset are rejected with `401` ("Session was revoked"). A manager/admin
   password reset via `PATCH /users/{id}` does the same for that member.

In development leave `EMAIL_BACKEND=console`: the full email, including the link, is printed in the server log.
For real delivery set `EMAIL_BACKEND=smtp` and the `SMTP_*` variables.

---

## Logging

One configuration (`app/logging_config.py`) covers the whole process, so application logs, uvicorn's
server lines and Python warnings share a single format on the console and in the log file.

| Setting | Effect |
|---|---|
| `LOG_FORMAT=text` | Coloured, human-readable lines (colour only when stdout is a terminal; never in files) |
| `LOG_FORMAT=json` | One JSON object per line with `timestamp`, `level`, `logger`, `message`, `request_id` and any `extra=` fields — for Loki, ELK, CloudWatch … |
| `LOG_FILE=logs/app.log` | Adds a rotating file handler (10 MB × 5 backups). The directory is created. Blank = stdout only |
| `LOG_LEVEL` | Root level: `DEBUG`, `INFO`, `WARNING`, `ERROR` |

**Request correlation.** `RequestContextMiddleware` (`app/middleware.py`) gives every request an id —
taken from an incoming `X-Request-ID` header or generated — returns it in the `X-Request-ID` response
header, stamps it on every log record written while handling that request, and writes one access line
per request (`GET /api/v1/invoices/ -> 200 in 12.3 ms`) at INFO for 2xx/3xx, WARNING for 4xx, ERROR for
5xx. `/health` is not logged. uvicorn's own access lines are turned down to WARNING to avoid duplicates.

```
2026-09-05 11:26:03 [INFO    ] [3f9c1a2b] app.services.invoice_service: Invoice id=7 (INV-2026-0007) created.
2026-09-05 11:26:03 [INFO    ] [3f9c1a2b] app.access: POST /api/v1/invoices/ -> 201 in 41.7 ms
```

**Noise control.** Known-harmless third-party warnings (PaddleX's pydantic namespace notice, Paddle's
ccache hint, PyMuPDF's `fitz` alias) are suppressed; other `warnings.warn` calls are routed to the
`py.warnings` logger. SQLAlchemy, httpx and PaddleX loggers are held at WARNING.

---

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `ALLOW_SELF_REGISTRATION` | `true` | `false` = only the first (admin) account can self-register; others are created by managers |
| `SECRET_KEY` | *(required)* | JWT signing secret — min 32 chars |
| `ALGORITHM` | `HS256` | JWT algorithm |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `30` | Access token lifetime |
| `REFRESH_TOKEN_EXPIRE_DAYS` | `7` | Refresh token lifetime (`POST /auth/refresh`) |
| `PASSWORD_RESET_TOKEN_EXPIRE_MINUTES` | `30` | Lifetime of forgot-password links |
| `FRONTEND_URL` | *(empty)* | Origin used in reset links; empty = the requesting page's `Origin` header |
| `EMAIL_BACKEND` | `console` | `console` logs emails (reset links appear in the server log); `smtp` sends them |
| `SMTP_HOST` / `SMTP_PORT` / `SMTP_USERNAME` / `SMTP_PASSWORD` / `SMTP_USE_TLS` / `SMTP_FROM` | — / `587` / — / — / `true` / — | SMTP settings for `EMAIL_BACKEND=smtp` (port 465 = implicit TLS) |
| `LOGIN_RATE_LIMIT_ATTEMPTS` / `LOGIN_RATE_LIMIT_WINDOW_SECONDS` | `10` / `900` | Login attempts allowed per client IP + email in the sliding window (in-process; use Redis for multi-instance) |
| `UPLOAD_DIR` | `uploads` | Where OCR uploads are stored (`<owner id>/<uuid>.<ext>`); gitignored |
| `DATABASE_URL` | `sqlite+aiosqlite:///./einvoice.db` | SQLAlchemy async URL |
| `ALLOWED_ORIGINS` | localhost/127.0.0.1 on 5173, 5174, 3000 | CORS origins (comma-separated) |
| `ALLOWED_HOSTS` | *(empty)* | Production Host allow-list; empty disables |
| `FRONTEND_DIST` | *(empty)* | Path to the built SPA to serve at `/` |
| `ENVIRONMENT` | `development` | `development` / `staging` / `production` |
| `DEBUG` | `false` | FastAPI debug mode |
| `LOG_LEVEL` / `LOG_FORMAT` / `LOG_FILE` | `INFO` / `text` / *(empty)* | See [Logging](#logging) |
| `OCR_LANG` | `en` | PaddleOCR language |
| `OCR_DPI` | `200` | PDF render resolution |
| `OCR_MAX_FILE_MB` / `OCR_MAX_PAGES` | `20` / `20` | Upload limits |
| `OCR_BACKEND` | `paddle` | `paddle` = local PaddleOCR (free, data stays local); `llamaparse` = LlamaIndex Cloud API |
| `LLAMA_CLOUD_API_KEY` | *(empty)* | Required for the `llamaparse` backend |
| `LLAMAPARSE_TIER` | `cost_effective` | `fast`, `cost_effective`, `agentic`, `agentic_plus` |
| `LLAMAPARSE_TIMEOUT_SECONDS` | `180` | Max wait for a remote parse job |
| `OCR_MODEL_PROFILE` | `fast` | `tiny` (PP-OCRv6 tiny), `fast` (PP-OCRv6 small), `accurate` (PP-OCRv6 medium) |
| `OCR_USE_GPU` | `false` | GPU PaddlePaddle build |
| `OCR_ENABLE_MKLDNN` | `false` | Keep off with PaddlePaddle 3.3 (oneDNN bug) |
| `OCR_CPU_THREADS` | `0` | 0 = library default |

---

## Running tests

```bash
pytest -q
```

| File | Covers |
|---|---|
| `tests/test_auth.py` | Register, login, `/me` |
| `tests/test_clients.py` | Client CRUD, ownership, duplicate email |
| `tests/test_invoices.py` | Numbering, totals, pagination, immutability, stats |
| `tests/test_gst.py` | GSTIN/pincode/HSN validators, tax split, readiness, INV-01 payload, IRN lock |
| `tests/test_ocr.py` | Rasterise, deskew, extraction (real-invoice fixture), endpoint; `RUN_OCR_E2E=1` runs real PaddleOCR |
| `tests/test_frontend_mount.py` | SPA serving: index, assets, history fallback, API priority |
| `tests/test_migration.py` | SQLite auto-migration: adds columns, rebuilds empty tables, idempotent |
| `tests/test_logging.py` | JSON/text output, rotating file, request ids, access lines, warning suppression |
| `tests/test_rbac.py` | First-user admin, member creation rules, engineer limits, client-portal isolation |
| `tests/test_llamaparse.py` | Cloud OCR backend adapter (mocked SDK) |

---

## Notes

- **OneDrive.** Keep the virtual environment outside any cloud-synced folder. OneDrive turns installed
  package files into placeholders, which breaks `pip` (`OSError [Errno 22]`, `WinError 426`) and even
  `import`. The source can stay in OneDrive; the venv cannot. With `--reload`, OneDrive's timestamp
  rewrites also trigger harmless reload storms.
- **PaddlePaddle 3.3 + oneDNN.** CPU inference fails with
  `ConvertPirAttribute2RuntimeAttribute not support pir::ArrayAttribute` when oneDNN is enabled;
  the engine disables it by default.
- **IRP submission** itself (GSP authentication, signing, QR generation) is out of scope: generate the
  payload here, submit through your GSP, record the response with `/irn`.

## License

MIT — see [LICENSE](LICENSE).
