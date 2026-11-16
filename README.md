# E-Invoice Backend System

A **FastAPI** backend for Indian GST e-invoicing: clients, invoices with per-item HSN and GST split
(CGST + SGST vs IGST), INV-01 v1.1 JSON generation for the Invoice Registration Portal (IRP), IRN
recording, and scanned-invoice intake through an OCR pipeline (PDF → OpenCV → PaddleOCR).

Its companion UI lives in [E-Invoice-Frontend-System](../E-Invoice-Frontend-System) (React + Vite). The two
connect in one of two ways, described in [Connecting the frontend](#connecting-the-frontend).

---

## Features

See [Production hardening](docs/production-hardening.md) for the current security
fixes, verification evidence, session migration and production deployment limits.

See [API verification and Logfire](docs/api-verification.md) for the latest
auth checks, fixes, telemetry setup and remaining email/IRP configuration limits.

Document Q&A, visual search and the measured extraction results are described in
[Document Q&A](docs/document-qa.md). Select a processed upload in **Documents**
to ask questions and inspect page/region source evidence.

- **Authentication** — JWT access token in the body, refresh token in an `HttpOnly` cookie (register, login, refresh, logout, `/me`); login attempts are rate limited
- **Audit trail** — append-only record of every invoice, client, user and sign-in event, with before/after values and CSV export
- **IRP submission** — files the INV-01 with the Invoice Registration Portal, stores the IRN, acknowledgement and signed QR, and cancels within the portal's 24-hour window; runs against an in-process simulator until you have GSP credentials
- **Clients** — buyers with GSTIN, legal name, state code, place of supply (`BuyerDtls`)
- **Seller profile** — GSTIN, legal name, registered address on the user (`SellerDtls`)
- **Invoices** — tax invoice / credit note / debit note, supply type, reverse charge, ship-to and
  dispatch-from blocks, line items with HSN/SAC, unit, item discount and item GST rate;
  totals and the tax split are computed server-side
- **GST e-invoicing** — GSTIN check-digit validation, readiness checklist, INV-01 v1.1 payload,
  IRN / acknowledgement / signed-QR recording (locks the invoice afterwards)
- **OCR** — upload a PDF or image, get recognised text, extracted GST fields, and the item table's
  rows (description, HSN, qty, rate, GST %, amount) rebuilt from the page layout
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
│   │   └── ocr_service.py          # PDF→image, OpenCV clean-up, table grid, field extraction
│   └── api/v1/endpoints/           # auth, users, clients, invoices, gst, ocr
│   └── eval/                       # extraction scoring: metrics, golden loader, `python -m app.eval`
├── alembic/                        # schema migrations (env.py reads DATABASE_URL from app.config)
├── eval/
│   ├── golden/                     # ground truth, read off the page by a human
│   └── recorded/                   # real OCR output, replayed so CI needs no model weights
├── tests/                          # pytest, in-memory SQLite
├── s_data/                         # sample GST invoice (PNG + PDF) for manual OCR checks
├── Dockerfile                      # two-stage; runs as a non-root user, migrates at start
├── docker-compose.yml              # API + PostgreSQL, production-shaped
├── .env.example
├── requirements.txt                # everything: API, OCR stack, LlamaParse client, tests
└── pyproject.toml                  # ruff + pytest config
```

---

## Quick start

```bash
git clone <repo> && cd E-Invoice-Backend-system

# Python 3.11-3.13 — PaddlePaddle ships no 3.14 wheels (see Notes)
# Keep the venv OUTSIDE OneDrive / cloud-synced folders (see Notes)
py -3.13 -m venv C:\venvs\einvoice        # Windows
C:\venvs\einvoice\Scripts\activate
pip install -r requirements.txt           # API + OCR stack + LlamaParse client (~1.5 GB, mostly PaddlePaddle)

copy .env.example .env                    # then set SECRET_KEY (>= 32 chars) and, optionally, LOG_FILE
uvicorn app.main:app --reload             # http://127.0.0.1:8000/docs
```

Everything is in one `requirements.txt`, including the OCR stack (PaddlePaddle + PaddleOCR + OpenCV +
PyMuPDF, about a minute per page on CPU) and the `llama-cloud` client. OCR and LlamaParse imports are lazy,
so the API still starts if those packages are missing and `/ocr/status` reports `available: false`.

**Python version.** Use **3.11–3.13**. PaddlePaddle publishes no wheels for 3.14, so on that interpreter
`pip install -r requirements.txt` aborts with `No matching distribution found for paddlepaddle` and the
Scan invoice page reports the engine as unavailable. Everything else (invoices, GST JSON, IRN, RBAC) runs
on 3.14 if you install this file minus the `paddle*` lines, or set `OCR_BACKEND=llamaparse`.
`/ocr/status` caches its answer, so restart the server after installing the stack.

**Schema changes.** Alembic owns the schema:

```bash
alembic upgrade head                          # apply migrations (Docker does this at start)
alembic revision --autogenerate -m "message"  # after changing a model
alembic downgrade base && alembic upgrade head   # prove it builds from nothing
```

Migrations read `DATABASE_URL` and the model metadata from the app itself, so there is no second place
to keep in sync, and `render_as_batch` is on so the same script runs on SQLite (which cannot `ALTER` a
column) and PostgreSQL. `compare_type=True` means a column changing from `Float` to `Numeric(15, 2)` is
actually detected — the kind of change this project made.

For an existing database created before Alembic, run `alembic stamp head` once so it is not treated as
empty. For local SQLite convenience the app still creates missing tables at startup and reconciles added
columns (logged as `SQLite auto-migration: …`); that path is a development aid, not a migration story.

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

### Docker

`docker-compose.yml` is the production-shaped stack: **Caddy** terminating TLS in front, **PostgreSQL**
(real `NUMERIC` storage for money), **Redis** (shared OCR queue and login limiter), **MinIO** (shared
document storage) and a separate **OCR worker**. Only Caddy is published to the host; the API is reachable
solely through it.

```bash
cp .env.example .env
# fill the "Docker Compose" section: POSTGRES_PASSWORD, MINIO_ROOT_PASSWORD, SECRET_KEY
#   python -c "import secrets;print(secrets.token_urlsafe(32))"
docker compose up --build -d
open https://localhost          # or https://$SITE_ADDRESS
```

There are no passwords in the compose file. Every credential is read from `.env` and the stack refuses to
start without them (`${POSTGRES_PASSWORD:?...}`), so a copy-paste deployment cannot come up on defaults.
The MinIO console is bound to the loopback interface only.

With `SITE_ADDRESS` set to a real hostname that resolves to the machine, Caddy obtains and renews a
Let's Encrypt certificate on its own; left at `localhost` it issues a locally-trusted one, so the stack is
HTTPS end to end even on a laptop. `deploy/Caddyfile` also sets HSTS, `nosniff`, a frame-ancestors-none
CSP, and hides `/metrics` from the outside.

`TRUST_PROXY_HEADERS=true` is safe here **because** the API is not published: every request arrives via
Caddy, which replaces whatever `X-Forwarded-For` the client sent.

To serve the SPA from the same origin (no CORS at all), build the frontend and point `FRONTEND_DIST_PATH`
at its `dist/`; an empty directory simply leaves the API-only behaviour.

#### Backups

```bash
deploy/backup.sh                    # -> backups/<timestamp>/{db.dump, documents/, MANIFEST}
deploy/restore.sh backups/<timestamp>
```

The backup is the two things the stack cannot recreate: a `pg_dump -Fc` of the database and a tar of the
document bucket — **both encrypted before they touch disk** (AES-256-CBC, PBKDF2 with 200k iterations, under
`BACKUP_PASSPHRASE` from `.env`). Every GSTIN, amount and invoice scan in the business is in a backup; nothing is
written in clear at any point, and `restore.sh` checks the passphrase before it stops anything. Keep the
passphrase somewhere other than the server the backups come from — without it a backup is noise. Redis is deliberately excluded — the OCR queue is re-runnable from `/documents` and a
limiter that forgets is merely lenient. `restore.sh` stops the API and worker, restores both, and starts
them again; the API migrates an older backup forward on start.

A backup nobody has restored is a hope. **CI restores one on every push** (the `postgres-and-backup` job
takes a dump through the real driver, drops the database, restores it and reads the data back through the
API), so the procedure cannot quietly rot.

### Health checks

| Endpoint | Answers | Use for |
|---|---|---|
| `GET /health` | always `ok` while the process runs | liveness — restarting the API because the database blipped turns a recoverable fault into a crash loop |
| `GET /ready` | `ok`, or `503` with `checks.database: unavailable` | readiness — stop routing traffic to an instance whose database is gone |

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

`docs/openapi.json` is the machine-readable contract, regenerated by `python docs/generate.py` and
checked by CI to be exactly what the code produces. The frontend generates its TypeScript types from it
(`npm run gen:api` there) and asserts at compile time that its hand-written types still match — so a
renamed field fails the frontend's `tsc` rather than surfacing as `undefined` in a rendered invoice.

The frontend still duplicates the GST arithmetic in `src/lib/invoiceMath.ts` for its live preview; the
server's figures are the ones stored, and the e2e test checks the two agree to the paisa.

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
| Read the audit trail | all workspaces | own workspace | — | — |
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
| `POST /users/me/password` | Change own password (current password re-verified; signs out every other session and returns a fresh token pair) |
| `GET /users/workspace` | Profile of the workspace owner (seller details for members) |

---

## API reference

All routes are under `/api/v1`. Authenticate with `POST /auth/login`, then send
`Authorization: Bearer <token>`.

| Area | Endpoints |
|---|---|
| Auth | `POST /auth/register` (creates a manager; first account = admin) · `POST /auth/login` (returns `access_token` in the body, refresh token in an HttpOnly cookie; `429` + `Retry-After` after too many attempts) · `POST /auth/refresh` (no body needed — the cookie carries it) · `POST /auth/logout` (clears the cookie; always `204`) · `POST /auth/forgot-password` (`email`; always `202`) · `POST /auth/reset-password` (`token`, `new_password`; `204`) · `GET /auth/me` |
| Seller profile | `PATCH /users/me` — `legal_name`, `trade_name`, `gstin`, `address1`, `address2`, `location`, `pincode`, `state_code`, `phone` |
| Clients | `GET/POST /clients/` · `GET/PATCH/DELETE /clients/{id}` — includes `gstin`, `legal_name`, `trade_name`, `state_code`, `place_of_supply` |
| Invoices | `GET /invoices/stats?client_id` (per-status counts/amounts) · `GET /invoices/?page&size&status&search&client_id` · `POST /invoices/` (`source_reference` blocks duplicate imports; `document_id` links the stored scan) · `GET/PATCH/DELETE /invoices/{id}` (responses carry `allowed_status_transitions`) |
| GST e-invoice | `GET /invoices/{id}/einvoice/readiness` · `GET /invoices/{id}/einvoice` · **`POST /invoices/{id}/einvoice/submit`** (file it with the IRP) · **`POST /invoices/{id}/einvoice/cancel`** (`reason_code`, `remarks`) · `POST /invoices/{id}/irn` (record a response obtained elsewhere) · `GET /invoices/irp/status` (which backend, and whether it is live) |
| GST reference | `GET /gst/state-codes` · `GET /gst/validate-gstin?gstin=` |
| OCR | `GET /ocr/status` · `POST /ocr/extract` (multipart `file`; query `preprocess`, `deskew`, `denoise`, `binarize`, `use_text_layer`, `dpi`) — **synchronous**, holds the connection open for the whole parse |
| Documents | `POST /documents/` — **the production intake**: stores the upload, returns `202` with `status: "pending"`, runs OCR in the background; poll `GET /documents/{id}` until `processed` or `failed` |
| Documents | `GET /documents/` · `GET /documents/{id}` (text + extracted fields) · `GET /documents/{id}/file` · `POST /documents/{id}/retry` · `DELETE /documents/{id}` (`409` while linked to an invoice) |
| Audit | `GET /audit/?page&size&action&entity_type&entity_id&actor_id&date_from&date_to&scope` · `GET /audit/actions` · `GET /audit/export.csv` — read-only; there is no write route |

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
4. **Rebuild the item table** — the engine returns one box per cell with no idea which row or column
   it belongs to. Each box is projected twice, to a full-width horizontal strip and a full-height
   vertical strip; non-maximum suppression collapses overlapping strips so what survives is the set of
   distinct rows and columns. A cell is where a row and a column cross, and takes the text of whichever
   box overlaps it most. The header row is matched against known column names (description, HSN/SAC,
   qty, rate, GST %, amount) and every row below it becomes an `ExtractedLineItem` until a totals row
   closes the table — so the draft invoice carries the document's real per-line quantities and rates
   instead of the total spread evenly. Suppression is a plain greedy loop, not a tensor op: a page has
   a few hundred boxes, so this needs no extra dependency.
5. **Extract** — line-aware label/value pairing (tables come out one cell per line), GSTINs verified
   by check digit, wrapped 64-hex IRN re-joined, HSN codes from the reconstructed table (falling back
   to the text scan), dates, totals, GST rates, place of supply, state codes, reverse charge, currency,
   plus every `Label: value` pair in `key_values`.

Step 4 needs box positions, so it is skipped for the PDF text layer (`use_text_layer=true`) and for
the LlamaParse backend, which return text without coordinates. `extracted_fields.line_items` is then
empty and the frontend falls back to its estimate.

Defaults were tuned on a real GST invoice: denoise is **off** (it smeared small table text), deskew on.
Turn `denoise=true` / `binarize=true` on for noisy paper scans.

### Intake is asynchronous, including retries

`POST /documents/` and `POST /documents/{id}/retry` both answer `202` with the document in `pending` and do the
reading afterwards — in the worker when `REDIS_URL` is set, in a background task otherwise. Poll
`GET /documents/{id}`. Retry used to run inside the request, which held an HTTP connection and a worker thread
for the whole parse on the machine that, in the deployment that matters, is not the one with the OCR models.

Re-uploading identical bytes reuses the stored record, but only when the stored result answers the question
being asked: a scan that failed, or one produced by the other pipeline, is read again rather than returned
stale. If the queue itself is unavailable the document is marked failed and the caller told, instead of being
left `pending` with nothing owning it. On startup, `pending` rows are released only when no queue could still
be holding them — with Redis, arq re-delivers a job whose worker died, and failing the backlog on every API
restart was worse than waiting.

`GET /documents/{id}` fills in fields that did not exist when a document was scanned, so a client told to read
`classification` first does not break on older rows.

### Field extraction: what, then whose

The extractor runs in two passes, because they answer different questions.

The first pass finds **what is on the page**: every checksum-valid GSTIN, every
date, every amount, every `Label: value` pair. It is deliberately
undiscriminating — a reviewer scanning for something the second pass missed
wants everything.

The second pass (`app/services/invoice_fields.py`) answers **whose**. A GSTIN
is no use to an e-invoice until it is known to be the supplier's rather than
the buyer's or the consignee's, and getting that backwards files a document
against the wrong taxpayer. It returns the GST field set with each value
attributed:

```
extracted_fields.structured
├── document   type · number · date · preceding ref · IRN · ack · supply type
│               place of supply · reverse charge · currency
├── supplier   legal name · GSTIN · address · place · state · state code · PIN
├── recipient  the "Bill To" party, same fields
├── shipping   the "Ship To" consignee, when it differs from the recipient
├── dispatch   the "Dispatch From" location, when it differs from the supplier
├── totals     assessable value · IGST · CGST · SGST · total · round-off
├── warnings   cross-field checks that did not hold
└── evidence   one entry per field: matched label, method, confidence, section
```

**How the role is decided.** A GST invoice prints "Bill To" and "Ship To" *side
by side*, so reading order cannot separate them — on the reference document
"Details of Customer (Bill to)" and "Details of Consignee (Ship to)" are on the
same line. Each value is therefore assigned to the heading whose **column band**
it falls under, bounded below by the item table's header row, so a heading owns
its block rather than the rest of the page. Without box positions (a PDF text
layer, LlamaParse) it falls back to reading order, which is right for stacked
layouts and wrong for side-by-side ones.

Anything above the first heading is the supplier: no invoice labels its own
letterhead.

**Labels are an open set.** Every field carries a list of aliases matched after
case, punctuation and spacing are normalised, so `Inv. No.`, `INVOICE NO`,
`Invoice #` and `Bill Number` are one label. Matching is tried in order of how
much it can be trusted — the value beside the label, then to its right on the
same line, then directly below it in the same column, then the same three
again allowing a fuzzy match for OCR damage (`lnvoice Nurnber`). A label that
*exactly* names another field is never fuzzy-matched to this one: "IGST Value"
is one character from "CGST Value" and three different taxes.

Where a value's own structure identifies it — a GSTIN, a PIN code, a 64-hex IRN
— no label is needed at all.

**Evidence.** Every filled field records the label that matched, the method
(`label`, `layout`, `pattern`, `fuzzy`, `derived`, `context`), a confidence and
the section it came from. The confidences are **ordinal, not calibrated**: they
rank "read off an explicit label" above "inferred from position" above "guessed
from a fuzzy label", which is what a reviewer needs to decide where to look
first. 0.8 does not mean "right four times in five".

**Cross-field checks.** A field can be individually plausible and still wrong,
so relationships are checked and reported (never silently corrected — the value
may be right and the *other* one misread):

- a GSTIN whose first two digits contradict the printed state code;
- the same GSTIN on both sides of the transaction;
- taxable value plus tax that does not reach the printed total;
- a place of supply that differs from the recipient's state (legitimate for a
  bill-to/ship-to supply, worth a look);
- a credit or debit note with no preceding invoice reference, which the IRP
  rejects.

**It does not guess.** A field with no evidence is `null`. A confidently wrong
supplier address is worse for the person reviewing it than an empty one: the
empty field is visibly missing, the wrong one is not.

### Two extraction pipelines

Every upload and every re-run names a pipeline (`?pipeline=rules|ai`); `EXTRACTION_PIPELINE` is only the
default, and `GET /ocr/status` lists both with `available` and `reason` so a client can offer the choice.

| | `rules` | `ai` |
|---|---|---|
| Reads the page | PaddleOCR on this server (or LlamaParse) | **Azure AI Vision Read** (`app/core/azure_vision_engine.py`); falls back to the local OCR backend when Vision is not configured |
| Fills the fields | Label vocabularies, layout, the table grid, role assignment (`invoice_fields.py`) | **Azure OpenAI** chat deployment with a strict JSON schema prompt (`app/core/llm_extractor.py`) |
| Cost / privacy | Free; nothing leaves the server | Billed per page and per token; the document (Vision) and its text (OpenAI) go to Azure — the status endpoint says `data_leaves_server: true` and the UI repeats it |
| Strength | Deterministic; every value shows the label that found it | Layouts the rules have never seen; messy scans; free-text addresses |
| Output | `ExtractedInvoiceFields` | The **same shape**, so the UI, the draft mapper and the eval harness have one code path |

The model is not trusted on its own word. `app/services/llm_fields.py` does what a careful clerk does with a
colleague's transcription: every GSTIN, invoice number, IRN, HSN code and PIN it returns must appear in the OCR
text (case, spaces and punctuation ignored; a wrapped IRN is matched in pieces) or it is **dropped and reported**
in `extraction_notes`; names and addresses must mostly consist of words on the page; GSTIN check digits, ISO
dates, state codes and GST slabs are re-checked; the same cross-field `validate()` runs; every filled field
carries evidence with method `llm`; and the model's document kind is cross-checked against the cue classifier
(agreement raises confidence, disagreement names the runner-up). A total the model appears to have *computed*
rather than read is kept but flagged. If the model is down, rate limited or answers nonsense, the rules run
instead and the first note says so — a readable document never fails because a model did.

Azure Vision returns line geometry, so its pages feed the same table-grid reconstruction as PaddleOCR's. The
first live run on the reference scan read 105 lines in 4 s and extracted in 6 s; the redacted GSTINs came back
as fragments and were reported as "printed incomplete or unclear", not as misreads.

Settings: `AZURE_VISION_ENDPOINT`, `AZURE_VISION_KEY` (optional), `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`,
`AZURE_OPENAI_DEPLOYMENT` (`gpt-4.1`), `AZURE_OPENAI_API_VERSION`, `AZURE_TIMEOUT_SECONDS`. They live in `.env`,
never in the repository; `EXTRACTION_PIPELINE=ai` refuses to start without the OpenAI three.

### What kind of document is it?

Everything above assumes the upload is a tax invoice, and the extractor will find plausible "invoice fields" on
a purchase order, a delivery challan or a proforma just as readily. So the result carries a verdict first:
`extracted_fields.classification` (`app/services/document_classifier.py`) names the kind — tax invoice, credit
note, debit note, bill of supply, proforma, purchase order, delivery challan, payment receipt, e-way bill, or
*other* — with an ordinal confidence, the cues that decided it (`title: TAX INVOICE`, `body: PO No`,
`structure: 2 GSTINs, tax totals`), and the runner-up when the call was close.

It is weighted cue matching, not a model: titles at the top of the page count most, the same words elsewhere
count a little, body phrases that belong to one kind ("please supply", "received with thanks", "against
invoice") add to it, and GST structure — checksum-valid GSTINs, HSN codes, tax totals — lifts every GST
document kind equally so it separates "GST document" from "purchase order" without choosing between an
invoice and a note. A decisive title owns its weak words: "PROFORMA INVOICE" is a proforma, not an invoice.
A page with no recognisable title or structure is *other* at low confidence — never silently an invoice.

`invoice_like` says whether an invoice record can be created from it at all, and `document_type` gives the
`DocDtls.Typ` it should become (`INV`, `CRN`, `DBN`). The frontend routes credit and debit notes to the
note path (which needs the preceding invoice, read from the document when printed), and puts a warning —
not a create button — in front of anything else. Documents scanned before this existed have no verdict;
re-running OCR classifies them.

### Measuring extraction quality

There is no opinion-free way to tell whether a change to the OCR settings or the
extraction regexes helped, so the extractor is scored against hand-written ground
truth:

```bash
python -m app.eval                       # score every golden document
python -m app.eval --fail-under 0.99     # gate a build on it
python -m app.eval --record --profile accurate --dpi 300   # re-run the real engine first
```

```
field                      P     R    F1      expected -> actual
invoice_numbers         1.00  1.00  1.00  ok
gstins                  1.00  1.00  1.00  ok
...
macro F1 1.000   exact-match 100.0%   (11/11 fields exact)
```

Two kinds of file under `eval/`:

| | what it is | when it changes |
|---|---|---|
| `eval/golden/<doc>.json` | what the document actually says, read off the page by a human | only when the ground truth was wrong |
| `eval/recorded/<doc>.ocr.json` | real engine output — every line with its box and confidence | when the engine, its version or its settings change |

Replaying the recording exercises the *extraction* layer (grid, regexes,
validation) in milliseconds with no model weights, which is what
`tests/test_extraction_quality.py` runs on every commit. A drop there means
someone broke the parsing; a drop after re-recording means the engine moved.

A golden file is never generated from pipeline output — one derived from the
system it grades only measures self-consistency. Note that every GSTIN on the
bundled `s_data/sample_invoice.pdf` is redacted, so the correct extraction for
that field is an empty list.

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

## Filing with the IRP

`POST /invoices/{id}/einvoice/submit` builds the INV-01, sends it to the Invoice Registration Portal, and
stores the IRN, acknowledgement number and signed QR the portal returns. The invoice's financial fields are
locked afterwards and a draft becomes `sent`.

Readiness is checked first, so a missing seller GSTIN comes back as a list of fields to fix rather than a
portal error code. `GET /invoices/{id}/einvoice/readiness` answers the same question without submitting.

### Two backends

| | `IRP_BACKEND=mock` (default) | `IRP_BACKEND=nic` |
|---|---|---|
| Where the document goes | Nowhere — an in-process simulator | The government portal |
| IRN | The real one for the document | The real one, issued by the portal |
| Signed QR / invoice | A clearly-marked unsigned stand-in | Genuine NIC signatures |
| Needs credentials | No | Yes, all of them |

The mock is not a stub. It computes the IRN the way the portal does — the SHA-256 of seller GSTIN +
financial year + document type + document number — reports a duplicate for a document it already holds,
refuses cancellation past 24 hours, and rejects documents missing mandatory fields. That makes the whole
submission path real except for the one thing it cannot do: sign anything, or tell the government.

`GET /invoices/irp/status` reports which backend is running and whether it is `live`, and the UI says so on
the invoice rather than showing a user an IRN that exists only in this database. **Test against the NIC
sandbox before pointing a live GSTIN at it.**

### What was filed

`POST .../einvoice/submit` (and the manual `POST .../irn`) freezes the INV-01 as sent into `invoices.irp_payload`.
`GET /invoices/{id}/einvoice/filed` returns it. The invoice's own fields are locked after registration, but the
client and seller records it was built from are not — this is the document that actually left, and the UI offers
it as a download. There is still no server-rendered PDF archive; the signed QR *is* printed on the invoice
(`InvoicePreview` renders it as an image, which the GST rules require), but the rendered page is not stored.

### A manually recorded IRN is verified, not trusted

An IRN is a SHA-256 over the seller GSTIN, financial year, document type and document number, so
`POST /invoices/{id}/irn` recomputes it and refuses one that resolves to a different document. Pasting the IRN
from the wrong browser tab used to lock the invoice — no edits, no deletion — under another document's identity.

For the same reason a registered invoice cannot be cancelled with a plain `PATCH {"status": "cancelled"}`: that
would change our ledger while the IRN stayed live at the portal, and the GST return built from this data would
disagree with the IRP's. Cancellation goes through `POST /invoices/{id}/einvoice/cancel`, and the status follows.

### Per-workspace credentials

The `IRP_*` settings serve one company. A workspace can store its own portal login with
`PUT /invoices/irp/credentials` (`seller_profile:write`): base URL, client id/secret, username/password, the
GSTIN they act for, and NIC's public key as PEM text. Secrets are encrypted at rest and only their last characters
are ever returned. From then on that workspace files under its own GSTIN through its own client
(`irp.get_irp_client_for_workspace`), and `GET /invoices/irp/status` reports `workspace_credentials: true`.
`DELETE` falls back to the deployment's settings. The GSTIN is checked against the workspace's seller profile:
the portal only issues an IRN under the GSTIN that signs in, so credentials for another taxpayer would fail
every submission with 2148 while the status endpoint still reported the workspace as live. Rotating `SECRET_KEY` makes stored secrets undecryptable — the
read model reports `decryptable: false` and the owner re-enters them.

### Duplicates

The IRN is derived from the document, so resubmitting the same invoice number in the same financial year
produces the same IRN and the portal answers `2150 Duplicate IRN`. That is not treated as a failure: the
client recomputes the IRN, looks the registration up, and records it with `duplicate: true` in the response.
Failing instead would leave an invoice that is registered with the government and permanently unrecordable
here — the one outcome there is no way back from.

### Cancellation

`POST /invoices/{id}/einvoice/cancel` takes a `reason_code` (`1` duplicate, `2` data entry mistake,
`3` order cancelled, `4` others) and `remarks`. The portal only accepts this within 24 hours of
registration; past that the API says so and points at a credit note (document type `CRN`) instead of
forwarding a request it knows will be refused.

### When it fails

| | Meaning | Retry? |
|---|---|---|
| `422 IRP_REJECTED` | The portal read the document and refused it; `irp_code` carries the portal's own code | Not unchanged — fix the data |
| `503 IRP_UNAVAILABLE` | Unreachable, timed out, or `5xx` after the client's own retries | Yes |
| `503 IRP_NOT_CONFIGURED` | This deployment has no portal credentials | No — configure it |

Transport failures and `5xx` are retried with exponential backoff inside the client; a rejection never is.
Every attempt is audited, the failures included — those are written through their own database session,
because the request that produced them is rolled back.

---

## Session tokens

Two tokens, deliberately held in different places:

| | Access token | Refresh token |
|---|---|---|
| Lifetime | `ACCESS_TOKEN_EXPIRE_MINUTES` (30) | `REFRESH_TOKEN_EXPIRE_DAYS` (7) |
| Delivered as | JSON body of `/auth/login` | `HttpOnly` cookie on the same response |
| Stored by the SPA in | a module variable, memory only | nothing — the browser keeps the cookie |
| Readable by page scripts | yes | **no** |

The split is what limits the blast radius of an XSS bug: a script that reads the access token gets a
thirty-minute window that dies with the tab, while a seven-day refresh token would be an account takeover
that survives every reload. Nothing about the session is written to `localStorage`, so a page reload starts
with no token and calls `POST /auth/refresh` once to trade the cookie for a new one.

The cookie is `HttpOnly`, `Secure` outside development, `SameSite=Lax`, and scoped to `/api/v1/auth` so it is
not attached to the requests that have no use for it. A frontend served from a genuinely different site needs
`REFRESH_COOKIE_SAMESITE=none` (which forces `Secure`); the CORS allow-list still decides who may read the
response, and a cross-site forged refresh only rotates the victim's own tokens without revealing them.

**Refresh tokens rotate and can be spent exactly once.** Every token carries a unique `jti`; exchanging it at
`POST /auth/refresh` records that id in `revoked_refresh_tokens` and issues a new pair, so a copy taken from a
device stops working the moment the legitimate device next refreshes. `POST /auth/logout` revokes the presented
token the same way rather than merely dropping the cookie — a copy taken earlier is useless from then on. The
`jti` is the table's primary key, so two concurrent exchanges of the same token race at the database and exactly
one wins. Rows are pruned at startup once the token would have expired anyway. Tokens issued before rotation
existed carry no `jti` and are refused; users sign in once more after the deploy.

**A token presented twice is treated as a theft, not a mistake.** Re-presenting a rotated token means two
parties hold descendants of the same one; refusing that single exchange would leave the other chain working
for the rest of the week. So the account's `token_version` is bumped — every session ends — and an
`auth.refresh_token_reused` event is written. Both happen in their own session, because the request that
discovered it is about to fail with a 401 and take its transaction with it.

**Enabling the second factor ends sessions that never met it.** People turn MFA on precisely when they think
someone else is in the account, and stateless tokens would otherwise keep working for a week. `POST /auth/mfa/enable`
therefore bumps `token_version` and hands the caller a replacement pair in the response (plus the usual cookie),
so enrolment does not sign you out midway. Clients must adopt the returned `access_token`.

`POST /auth/logout` is unauthenticated and always `204`: a client whose access token has already expired must
still be able to end its session. It reads the token from the body as well as the cookie, so an integration
running with `REFRESH_TOKEN_IN_BODY` can revoke rather than wait for expiry. To revoke every outstanding token at once, change the password — that bumps
`token_version`, which every token carries.

### Second factor (TOTP)

Any user can add an authenticator app (Google Authenticator, Authy, 1Password — anything implementing RFC 6238):

```
POST /auth/mfa/setup     -> {secret, otpauth_url}      show the URL as a QR; nothing changes yet
POST /auth/mfa/enable    {code} -> {recovery_codes}    verifies the app works; returns 8 one-time codes ONCE
POST /auth/login         -> {mfa_required, mfa_token}  password accepted, session withheld
POST /auth/mfa/verify    {mfa_token, code} -> tokens   TOTP or a recovery code
POST /auth/mfa/disable   {code}                         needs a current or recovery code
```

The seed is stored encrypted at rest (`app/core/crypto_at_rest.py`, keyed from `SECRET_KEY`); recovery codes only
as hashes. The last accepted TOTP step is remembered, so a code cannot be replayed inside its thirty-second
window. The challenge token is a JWT of `type: "mfa"` — it opens nothing but the second step. `/mfa/verify` is
rate limited per address like login, because six digits must not be guessable inside the challenge's five-minute
life.

### Password policy

Set in one place (`app/core/passwords.py`) and applied on every route that sets a password: at least 10
characters, not among the most commonly used, not built from the account's own email address, and not a handful
of repeated characters. Deliberately no composition rules — NIST SP 800-63B is clear they make passwords worse —
and deliberately a short denylist, because the first hundred guesses are where the protection is. A breach-corpus
check (Have I Been Pwned's k-anonymity API) would be the next step and is an external call.

Non-browser clients that cannot keep a cookie jar can set `REFRESH_TOKEN_IN_BODY=true` to get the refresh
token in the JSON body as well, and may keep passing it in the `POST /auth/refresh` body (an explicit body
wins over the cookie). A browser SPA that does this has given back everything the cookie bought.

---

## Audit trail

`app/services/audit_service.py` writes an append-only business event for every change that a GST or
accounting review would ask about — separate from the request log in `app/middleware.py`, which answers
"what traffic did the service see?" rather than "who changed this invoice, and from what to what?".

Recorded actions (`GET /audit/actions` returns the catalogue):

| Area | Actions |
|---|---|
| Auth | `auth.registered` · `auth.login_succeeded` · `auth.login_failed` · `auth.logout` · `auth.password_changed` · `auth.password_reset_requested` · `auth.password_reset_completed` |
| Users | `user.created` · `user.updated` (including `password_reset`) · `user.profile_updated` · `seller_profile.updated` |
| Clients | `client.created` · `client.updated` · `client.deleted` |
| Invoices | `invoice.created` · `invoice.updated` · `invoice.deleted` · `invoice.einvoice_generated` · `invoice.irn_recorded` |
| Documents | `document.uploaded` · `document.deleted` · `document.ocr_retried` |

Each row carries the actor (id, plus their email and role **as captured at the time**), the workspace, the
affected record, a one-line summary, the caller's IP and the `X-Request-ID` that ties it back to the access
log, and a `changes` object: `{field: {"from": old, "to": new}}` for updates, or the relevant values for
everything else.

What makes it trustworthy:

* **Append-only, at two levels.** SQLAlchemy mapper listeners reject any update or delete of a persisted
  `AuditEvent`, and no endpoint exposes a write. On PostgreSQL a trigger (migration `e5f2a7c93b18`) refuses
  `UPDATE` and `DELETE` outright, so even direct SQL from the application role cannot alter the trail; CI proves it
  on every push.
* **Tamper-evident.** Every row's `row_hash` is a SHA-256 over its content *and* the previous row's hash, so
  altering or deleting any row breaks every hash after it. `prev_hash` is `UNIQUE`, which keeps the chain linear
  under concurrent writers (the loser of a race re-reads and retries inside a savepoint). `GET /audit/integrity`
  (admin) and `python -m app.audit_verify` walk the chain and name the first bad row. Rows written before the chain
  existed have no hash and are reported as such, not failed. This is *evidence*, not proofing: someone with write
  access and this source could rewrite the whole chain; what it rules out is the quiet edit.
* **Same transaction as the change.** The event commits with the change it describes, so a rolled-back update
  never leaves a row claiming it happened, and a committed one is never missing its row. Failed logins are the
  exception — the request that produced them is discarded, so they are written through their own session.
* **Survives the actor.** `actor_id` is `ON DELETE SET NULL`, and the email and role are denormalised onto the
  row, so deleting a user cannot erase the record of what they did.
* **No secrets.** Passwords, hashes and tokens are stripped before anything is stored; a manager resetting a
  member's password records `password_reset: true` and nothing else. Bulk values (a signed QR code, a line-item
  list) are abbreviated rather than copied.

Reading it is `audit:read` — managers and admins only, because the trail names other members and carries
before/after values the other roles cannot otherwise see. It is workspace-scoped like every other resource;
admins may pass `scope=all` for the platform-wide view, which is also the only place failed logins against
unregistered addresses appear. `GET /audit/export.csv` exports the current filter, oldest first, capped at
10,000 rows — narrow the date range to export a longer history in parts.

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
| `SECRET_KEY` | *(required)* | JWT signing secret — min 32 chars. The built-in development key is public in this repo, so the app refuses to start on it unless `ENVIRONMENT=development` |
| `ALGORITHM` | `HS256` | JWT algorithm |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `30` | Access token lifetime |
| `REFRESH_TOKEN_EXPIRE_DAYS` | `7` | Refresh token lifetime (`POST /auth/refresh`) |
| `REFRESH_COOKIE_ENABLED` | `true` | Deliver the refresh token as an `HttpOnly` cookie, out of reach of page scripts |
| `REFRESH_COOKIE_NAME` / `REFRESH_COOKIE_PATH` | `einvoice_refresh` / `/api/v1/auth` | Cookie name, and the path it is scoped to so it is not sent with unrelated requests |
| `REFRESH_COOKIE_SAMESITE` | `lax` | `lax` when the SPA and API share a site; `none` (forces `Secure`) for a frontend on a different site |
| `REFRESH_COOKIE_SECURE` | *(empty)* | Empty = `Secure` everywhere but development. Set explicitly only for an unusual deployment |
| `REFRESH_TOKEN_IN_BODY` | `false` | Also return the refresh token in the JSON body — for non-browser clients only |
| `IRP_BACKEND` | `mock` | `mock` simulates the portal in-process; `nic` files for real and needs everything below |
| `IRP_BASE_URL` | NIC sandbox | Portal root. Production takes a deliberate edit |
| `IRP_CLIENT_ID` / `IRP_CLIENT_SECRET` | — | GSP or direct API credentials |
| `IRP_USERNAME` / `IRP_PASSWORD` | — | Portal API user for the taxpayer |
| `IRP_GSTIN` | — | The GSTIN those credentials act for; an invoice from any other seller is refused before it is sent |
| `IRP_PUBLIC_KEY_PATH` | — | NIC's public key or certificate (PEM or DER), used to encrypt the login |
| `IRP_TIMEOUT_SECONDS` / `IRP_MAX_ATTEMPTS` | `30` / `3` | Per-request timeout, and tries for a *retryable* failure |
| `PASSWORD_RESET_TOKEN_EXPIRE_MINUTES` | `30` | Lifetime of forgot-password links |
| `FRONTEND_URL` | *(empty)* | Origin used in reset links; empty = the requesting page's `Origin` header |
| `EMAIL_BACKEND` | `console` | `console` logs emails (reset links appear in the server log); `smtp` sends them |
| `SMTP_HOST` / `SMTP_PORT` / `SMTP_USERNAME` / `SMTP_PASSWORD` / `SMTP_USE_TLS` / `SMTP_FROM` | — / `587` / — / — / `true` / — | SMTP settings for `EMAIL_BACKEND=smtp` (port 465 = implicit TLS) |
| `LOGIN_RATE_LIMIT_ATTEMPTS` / `LOGIN_RATE_LIMIT_WINDOW_SECONDS` | `10` / `900` | Login attempts allowed per client IP + email in the sliding window (in-process; use Redis for multi-instance) |
| `UPLOAD_RATE_LIMIT_ATTEMPTS` / `UPLOAD_RATE_LIMIT_WINDOW_SECONDS` | `30` / `600` | OCR uploads and re-runs allowed per user in the window — the most expensive thing a user can ask for |
| `MFA_ISSUER` | `E-Invoice` | Label authenticator apps show next to the account |
| `BACKUP_PASSPHRASE` | — | Encrypts `deploy/backup.sh` output; compose-only |
| `TRUST_PROXY_HEADERS` | `false` | Honour `X-Forwarded-For` when identifying the caller. Enable only behind a reverse proxy that overwrites the header — otherwise callers can rotate it to evade the throttle |
| `REDIS_URL` | *(empty)* | Enables the shared OCR queue and the shared login limiter. Empty = single-process behaviour |
| `QUEUE_NAME` | `einvoice:ocr` | Queue the API writes to and the worker reads; both must match |
| `JOB_TIMEOUT_SECONDS` | `1800` | Give up on an OCR job after this long |
| `OCR_MAX_CONCURRENT_JOBS` | `2` | OCR jobs per process. CPU-bound — past the core count this only adds contention |
| `STORAGE_BACKEND` | `local` | `local` (UPLOAD_DIR) or `s3`. Must be `s3` once the API and worker are separate containers |
| `S3_BUCKET` / `S3_ENDPOINT_URL` / `S3_REGION` / `S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY` / `S3_PREFIX` | — | S3-compatible storage. Leave the endpoint empty for real AWS; set it for MinIO, R2 or Spaces |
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

## Continuous integration

`.github/workflows/ci.yml` runs four jobs:

| Job | What it proves |
|---|---|
| `backend` | `ruff` · `bandit -ll -ii` (SAST) · `pip-audit --strict` (known CVEs in the installed stack) · `pytest` · worker imports · extraction quality gate ≥ 0.90 · migrations build from nothing · **`docs/openapi.json` is what the code produces** |
| `postgres-and-backup` | The API under production settings against real PostgreSQL and Redis; the audit trigger is proven to refuse `UPDATE`/`DELETE`; an **encrypted** backup is taken, the database dropped, the backup decrypted and restored, the data read back through the API, and the audit hash chain verified |
| `security` | `gitleaks` over the full history · `trivy config` (Dockerfile/compose misconfiguration) · `trivy fs` (declared dependency CVEs) |
| `image` (weekly, and on `main`) | Builds the real image, scans it with `trivy`, and starts it with production settings to `/ready` — the only way the PaddlePaddle layer gets covered |

Every gate fails the build. The one accepted finding is documented where it is suppressed:
`PYSEC-2026-1325` (ecdsa, no fixed release, an ECDSA signing timing issue in a library this application
never calls — it signs with HS256).

Run the same checks locally:

```bash
ruff check app tests
bandit -q -r app -ll -ii
pip-audit --strict --ignore-vuln PYSEC-2026-1325
pytest -q
python docs/generate.py && git diff --exit-code docs/openapi.json
```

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

## Scaling out
## Scaling out

**Production refuses the single-process defaults.** With `ENVIRONMENT=production` the app will not start
unless `REDIS_URL` is set and `STORAGE_BACKEND=s3` — or `SINGLE_INSTANCE_OK=true` says, in so many words,
that exactly one instance is intended. `ALLOWED_HOSTS` is required outright (`*` is an explicit choice, not
an omission). The defaults are right for one worker and silently wrong for two; previously this README
pointed that out, now the startup check does.


Three things are per-process by default. That is correct for one API worker and wrong for two, so each
has a shared implementation that switches on by configuration — no code changes:

| Concern | Single process (default) | Shared |
|---|---|---|
| OCR jobs | FastAPI background task; a restart abandons them | `REDIS_URL` → durable arq queue, any worker picks it up |
| Uploads | `UPLOAD_DIR` on local disk | `STORAGE_BACKEND=s3` → AWS S3, MinIO, R2, Spaces |
| Login throttle | in-memory, per worker | `REDIS_URL` → one sliding window for the whole fleet |

```bash
# API and OCR worker are separate processes reading the same queue
uvicorn app.main:app
arq app.worker.WorkerSettings
```

`docker compose up --build` brings up the whole shape — PostgreSQL, Redis, MinIO, the API and a worker.
Add capacity for a document backlog without touching web capacity:

```bash
docker compose up -d --scale worker=3
```

**Why the queue matters.** With `REDIS_URL` set, `POST /documents/` writes a row, pushes an id and
returns; the API holds no part of the parse. It can be restarted or redeployed mid-document and the job
is still there. Without it the job lives in the API process, and startup releases anything left
`pending` as retryable — recovery, not durability.

**Why storage matters.** The worker is a different container from the API. On local disk it cannot read
the file the API just wrote, so `STORAGE_BACKEND=s3` is not optional once the two are split.

**What travels on the queue** is a document id, a workspace id and plain JSON settings — never an ORM
object or a dataclass. The worker reloads everything else from the database and storage, which is what
lets it run a different release from the API without deserialisation surprises.

## Known limitations

Honest about what this is not, so nobody discovers it in production:

- **The audit chain is serialised per transaction on PostgreSQL.** Concurrent audited writes take a short
  advisory lock around the read-then-insert rather than colliding on the `prev_hash` index. Throughput of
  state-changing endpoints is bounded by that lock; it has not been measured under load.
- **`create_all` no longer runs on PostgreSQL.** Alembic owns the schema there, so a fresh database must be
  migrated (`alembic upgrade head`, which the Dockerfile does) before the API will serve it.
- **The NIC client has not run against a live portal.** It has been driven through a fake transport that
  performs the real RSA/AES; the first real run needs sandbox credentials from NIC or a GSP.
- **No server-rendered PDF archive of the issued invoice.** The filed INV-01 is frozen and the signed QR is
  printed, but the rendered page is produced by the browser and not stored.
- **The extraction evidence base is one document.** The role-assigned extractor was tuned on one redacted scan
  and one synthetic page; it needs a corpus of real supplier layouts before its quality gate means much.
- **A single instance is still possible.** Production refuses the single-process defaults unless
  `SINGLE_INSTANCE_OK=true` is set — but that flag exists, and a pilot that sets it and later adds a
  replica gets exactly the split uploads and lost OCR jobs described in [Scaling out](#scaling-out).
  The flag is a statement of intent, not a safety net.
- **Job retries are shallow.** arq retries a failed parse once. That covers a worker restart, not a
  poisonous document, which lands in `failed` for a human to retry from `/documents`.
- **The extraction corpus is one document.** `eval/golden/` holds a single invoice, and it is a redacted
  dummy whose own arithmetic does not reconcile. A macro F1 of 1.000 on n=1 is a regression guard, not a
  quality claim — add real invoices with different table layouts to make the number mean something.
- **SQLite stores `NUMERIC` as a float.** The arithmetic is exact `Decimal` end to end, but exact
  *storage* needs PostgreSQL, which is what `docker-compose.yml` runs.
- **No tracing.** `/metrics` exposes Prometheus request and OCR metrics and every log line carries a
  request id, but there is no distributed tracing across the API, worker and portal calls.

## Notes

- **OneDrive.** Keep the virtual environment outside any cloud-synced folder. OneDrive turns installed
  package files into placeholders, which breaks `pip` (`OSError [Errno 22]`, `WinError 426`) and even
  `import`. The source can stay in OneDrive; the venv cannot. With `--reload`, OneDrive's timestamp
  rewrites also trigger harmless reload storms.
- **PaddlePaddle 3.3 + oneDNN.** CPU inference fails with
  `ConvertPirAttribute2RuntimeAttribute not support pir::ArrayAttribute` when oneDNN is enabled;
  the engine disables it by default.
- **IRP submission** is implemented — see [Filing with the IRP](#filing-with-the-irp) — but the NIC client
  has only ever been driven against a fake transport that performs the real crypto, never a live portal.
  Run it against the NIC sandbox with your own credentials before pointing a real GSTIN at it. The default
  `IRP_BACKEND=mock` files nothing with the government.

## License

MIT — see [LICENSE](LICENSE).
