# Architecture

How the pieces fit, and why the boundaries are where they are. For the exact
contract of any route or function see [`api-reference.md`](api-reference.md)
and [`code-reference.md`](code-reference.md), which are generated from the code.

## The layers

```
HTTP request
    │
    ▼
RequestContextMiddleware        request id, access log line, caller IP/User-Agent
    │                           (app/middleware.py)
    ▼
CORS / TrustedHost              app/main.py
    │
    ▼
Endpoint                        app/api/v1/endpoints/*.py
    │  Depends(require(...))    role check          (app/core/permissions.py)
    │  Depends(resolve_workspace_id)  which workspace this acts on
    │  Depends(get_db)          one session per request  (app/database.py)
    ▼
Service                         app/services/*.py — the decisions
    │
    ├──► core/                  security, gst, ocr_engine, irp, storage, queue
    └──► models/                SQLAlchemy ORM  ──►  PostgreSQL / SQLite
```

**Endpoints validate and delegate.** They own the HTTP shape — status codes,
permission dependencies, response models — and nothing else. A rule that lives
in an endpoint can only be enforced over HTTP, which is wrong the first time
the worker or a migration needs it.

**Services decide.** They take an `AsyncSession` and plain arguments, never a
`Request`, and raise from `app/exceptions.py` rather than `HTTPException`. That
is what lets `app/worker.py` run the same OCR pipeline the API does.

**Core provides.** Machinery with no opinion about invoices: JWTs, the
permission matrix, the OCR engine, the IRP clients, object storage, the queue.

## A request, end to end

`POST /api/v1/invoices/{id}/einvoice/submit` touches most of the system:

1. **Middleware** assigns a request id and stores the caller's IP in a
   `ContextVar`, so the audit row written later can name both without the
   service ever seeing a `Request`.
2. **`require(Permission.IRN_RECORD)`** decodes the bearer token, loads the
   user, checks `token_version` against the JWT's `ver` claim (a password reset
   bumps it and kills every outstanding token), and checks the role.
3. **`resolve_workspace_id`** decides *whose* data this is: the caller's own
   workspace, or — for an admin sending `X-Workspace-Id` — someone else's.
4. **`irp_service.submit`** loads the invoice, refuses it if it is already
   registered, runs `einvoice_service.readiness_errors`, and only then builds
   the INV-01 payload.
5. **The IRP client** (`app/core/irp/`) files it. `MockIrpClient` simulates the
   portal in-process; `NicIrpClient` encrypts and sends it for real.
6. The registration is written to the invoice and **`audit_service.record`**
   appends an event *to the same session*, so the two commit together or not
   at all.
7. **`get_db`** commits on the way out. A failure anywhere above rolls the
   whole thing back, audit row included.

## Where state lives

| State | Where | Notes |
|---|---|---|
| Invoices, clients, users, documents, audit | Database | The only durable record |
| Uploaded files | `UPLOAD_DIR` or S3 | Local disk is single-instance only |
| OCR jobs | In-process task or Redis | Redis is required for more than one worker |
| Login attempt counts | Memory or Redis | Same |
| Access token | The client's memory | 30 minutes, never persisted |
| Refresh token | `HttpOnly` cookie | Unreadable by page scripts |
| IRP auth token | The `NicIrpClient` instance | One login per process, behind a lock |

The pattern: **anything that must survive a restart or be seen by a second
replica belongs in the database, Redis or S3.** The single-process defaults are
correct for one worker and quietly wrong for several — see *Scaling out* in the
project README.

## Workspaces and roles

A **workspace** is the account of a manager or admin. Clients and invoices are
stored against the owner's user id; **members** (engineers, client users) join
through `organization_id` and work on that workspace's data. A `client` user is
additionally pinned to one `Client` record and sees only its invoices.

`app/core/permissions.py` holds the matrix and is the single source of truth.
`src/lib/permissions.ts` in the frontend mirrors it to show and hide controls —
a stale copy there can hide a button, never grant access, because every route
re-checks.

## The GST path

```
Invoice + seller + client
    │
    ▼
einvoice_service.readiness_errors()     what is still missing, in words
    │
    ▼
einvoice_service.build_einvoice_payload()   the INV-01 v1.1 document
    │
    ▼
irp_service.submit()  ──►  IrpClient  ──►  IRN, AckNo, signed QR
    │
    ▼
Invoice.irn / ack_no / signed_qr_code / irp_backend      financial fields locked
```

Money is `Decimal` with `ROUND_HALF_UP` end to end
(`invoice_service.price_item`). The frontend duplicates that rounding in
`src/lib/invoiceMath.ts` for the live preview; the server's answer is the one
that is stored.

The IRN is not assigned arbitrarily — it is the SHA-256 of the seller's GSTIN,
the financial year, the document type and the document number
(`gst.compute_irn`). That is why a duplicate submission can be *resolved*
rather than lost: the IRN is recomputable from the document.

## The OCR path

```
Upload ──► store (local or S3) ──► 202 Accepted, status "pending"
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼                                       ▼
        in-process background task              Redis queue ──► app/worker.py
                    └───────────────────┬───────────────────┘
                                        ▼
                    PDF ──► images ──► OpenCV clean-up ──► PaddleOCR
                                        │
                                        ▼
                        ocr_service field extraction + item table
                                        │
                                        ▼
                            Document.extracted_fields (JSON)
```

Extraction output is a **hint, never a fact**: the item table carries per-row
`warnings` where the arithmetic does not reconcile, and the UI makes a human
confirm and correct the rows before an invoice is created from them. Nothing
extracted reaches the IRP without passing through that review.

## Failure handling

`app/exceptions.py` defines the hierarchy; `register_exception_handlers` maps
it to status codes, so a service raises `NotFoundError("Invoice", id)` and the
HTTP layer decides that means 404. Every body is `{"error": CODE, "detail":
"..."}`, which the frontend's `ApiError` flattens into one message.

The IRP adds a distinction worth keeping: `IrpRejectedError` (422) means the
portal understood the document and refused it — retrying unchanged will fail
again — while `IrpUnavailableError` (503) means it could not be reached and the
same request may succeed shortly.

## The audit trail

Business events are appended to `audit_events` in the same transaction as the
change they describe, so the trail cannot claim something the database rolled
back. The ORM refuses to update or delete a persisted event and no endpoint
exposes a write. Events for *failed* requests — a rejected login, a refused IRP
submission — are written through their own session, because the request that
produced them is discarded.
