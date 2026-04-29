# E-Invoice Backend System

A production-ready **FastAPI** backend for digital invoicing — handling invoice creation, validation, client management, authentication, and financial reporting. Built to Google Python style standards with structured logging, `.env`-driven configuration, and comprehensive exception handling.

---

## Features

- **Authentication** — JWT Bearer tokens (register, login, `/me`)
- **Invoice CRUD** — create, read, update, delete with automatic total calculations
- **Client Management** — full CRUD for billing contacts
- **Dashboard Stats** — paid / pending / overdue aggregations
- **Structured Logging** — JSON (production) or coloured text (development) with rotating file support
- **Exception Hierarchy** — typed domain errors mapped to HTTP status codes
- **Input Validation** — Pydantic v2 schemas with field-level and cross-field validators
- **Async SQLAlchemy** — non-blocking database access with per-request session rollback
- **Swagger UI** — auto-generated interactive API docs at `/docs`

---

## Project Structure

```
E-Invoice-Backend-system/
├── app/
│   ├── main.py                     # FastAPI factory, lifespan, CORS, middleware
│   ├── config.py                   # pydantic-settings — reads from .env
│   ├── database.py                 # Async SQLAlchemy engine + session
│   ├── logging_config.py           # Structured JSON / text logging setup
│   ├── exceptions.py               # Custom exception hierarchy + global handlers
│   ├── models/
│   │   ├── user.py                 # User ORM model
│   │   ├── client.py               # Client ORM model
│   │   └── invoice.py              # Invoice + LineItem ORM models
│   ├── schemas/
│   │   ├── user.py                 # Register / login / response schemas
│   │   ├── client.py               # Client request / response schemas
│   │   └── invoice.py              # Invoice request / response / stats schemas
│   ├── core/
│   │   ├── security.py             # bcrypt hashing, JWT create / decode
│   │   └── dependencies.py         # get_current_user, require_admin
│   ├── services/
│   │   ├── auth_service.py         # Registration + login business logic
│   │   ├── client_service.py       # Client CRUD with ownership checks
│   │   └── invoice_service.py      # Invoice CRUD, totals, business rules
│   └── api/v1/
│       ├── router.py               # Aggregates all v1 sub-routers
│       └── endpoints/
│           ├── auth.py             # POST /register  POST /login  GET /me
│           ├── users.py            # GET/PATCH /users/me
│           ├── clients.py          # Full client CRUD
│           └── invoices.py         # Full invoice CRUD + /stats
├── tests/
│   ├── conftest.py                 # In-memory SQLite + httpx AsyncClient fixtures
│   └── test_auth.py                # 8 integration tests for auth endpoints
├── .env.example                    # All environment variables documented
├── requirements.txt                # Pinned Python dependencies
└── pyproject.toml                  # Ruff linter + pytest configuration
```

---

## Quick Start

### 1. Clone & set up environment

```bash
git clone https://github.com/your-org/E-Invoice-Backend-system.git
cd E-Invoice-Backend-system

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
copy .env.example .env        # Windows
cp .env.example .env          # macOS / Linux
```

Open `.env` and set at minimum:

```env
SECRET_KEY=your-generated-secret-min-32-chars
ENVIRONMENT=development
LOG_FORMAT=text
```

Generate a strong secret key:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

### 3. Run the server

```bash
uvicorn app.main:app --reload
```

| URL | Description |
|---|---|
| `http://localhost:8000/docs` | Swagger UI — interactive API explorer |
| `http://localhost:8000/redoc` | ReDoc — alternative API docs |
| `http://localhost:8000/health` | Health check endpoint |

---

## API Reference

### Authentication

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/auth/register` | Create a new user account |
| `POST` | `/api/v1/auth/login` | Authenticate and receive a JWT token |
| `GET` | `/api/v1/auth/me` | Return the current user profile |

**Register example:**
```bash
curl -X POST http://localhost:8000/api/v1/auth/register \
  -H "Content-Type: application/json" \
  -d '{"email": "you@example.com", "full_name": "Your Name", "password": "securepass123"}'
```

**Login example:**
```bash
curl -X POST http://localhost:8000/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email": "you@example.com", "password": "securepass123"}'
# → {"access_token": "eyJ...", "token_type": "bearer", "expires_in": 1800}
```

Use the returned token as a `Bearer` header on all subsequent requests:
```
Authorization: Bearer eyJ...
```

---

### Clients

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/clients/` | List all clients |
| `POST` | `/api/v1/clients/` | Create a client |
| `GET` | `/api/v1/clients/{id}` | Get a client by ID |
| `PATCH` | `/api/v1/clients/{id}` | Update a client |
| `DELETE` | `/api/v1/clients/{id}` | Delete a client |

---

### Invoices

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/invoices/stats` | Dashboard statistics |
| `GET` | `/api/v1/invoices/` | Paginated invoice list (`?page=1&size=10&status=sent&search=INV`) |
| `POST` | `/api/v1/invoices/` | Create an invoice with line items |
| `GET` | `/api/v1/invoices/{id}` | Get a full invoice |
| `PATCH` | `/api/v1/invoices/{id}` | Update status, dates, line items |
| `DELETE` | `/api/v1/invoices/{id}` | Delete an invoice (not if paid) |

**Create invoice example:**
```bash
curl -X POST http://localhost:8000/api/v1/invoices/ \
  -H "Authorization: Bearer eyJ..." \
  -H "Content-Type: application/json" \
  -d '{
    "client_id": 1,
    "issue_date": "2025-04-29",
    "due_date": "2025-05-29",
    "tax_rate": 10,
    "discount": 0,
    "notes": "Thank you for your business.",
    "terms": "Payment due within 30 days.",
    "line_items": [
      {"description": "Consulting Services", "quantity": 10, "unit_price": 150.00},
      {"description": "Software License", "quantity": 1, "unit_price": 500.00}
    ]
  }'
```

---

## Invoice Status Lifecycle

```
DRAFT → SENT → PAID
            ↘ OVERDUE
  * → CANCELLED
```

- **DRAFT** — created, not yet sent
- **SENT** — delivered to client, awaiting payment
- **PAID** — payment received (immutable — cannot be edited or deleted)
- **OVERDUE** — past due date without payment
- **CANCELLED** — voided (immutable)

---

## Error Responses

All errors follow a consistent JSON shape:

```json
{
  "error": "NOT_FOUND",
  "detail": "Invoice with id '99' was not found."
}
```

| HTTP Code | Error Code | When |
|---|---|---|
| 400 | `BAD_REQUEST` | Malformed request |
| 401 | `AUTHENTICATION_ERROR` | Missing or invalid credentials |
| 401 | `INVALID_TOKEN` | Expired or malformed JWT |
| 403 | `PERMISSION_DENIED` | Accessing another user's resource |
| 404 | `NOT_FOUND` | Resource does not exist |
| 409 | `CONFLICT` | Duplicate email or resource |
| 422 | `BUSINESS_RULE_VIOLATION` | Editing a paid invoice, etc. |
| 500 | `INTERNAL_ERROR` | Unexpected server error |

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `SECRET_KEY` | *(required)* | JWT signing secret — min 32 chars |
| `ALGORITHM` | `HS256` | JWT signing algorithm |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `30` | Token lifetime in minutes |
| `DATABASE_URL` | `sqlite+aiosqlite:///./einvoice.db` | SQLAlchemy async connection string |
| `ALLOWED_ORIGINS` | `http://localhost:3000,...` | CORS allowed origins (comma-separated) |
| `ENVIRONMENT` | `development` | `development` / `staging` / `production` |
| `DEBUG` | `false` | Enable FastAPI debug mode |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `LOG_FORMAT` | `text` | `text` (dev) or `json` (production) |
| `LOG_FILE` | *(empty)* | Path for rotating file log (optional) |

---

## Running Tests

```bash
pytest -v
```

Tests use an **in-memory SQLite** database — no real database required.

```
tests/test_auth.py::test_register_success           PASSED
tests/test_auth.py::test_register_duplicate_email   PASSED
tests/test_auth.py::test_register_weak_password     PASSED
tests/test_auth.py::test_login_success              PASSED
tests/test_auth.py::test_login_wrong_password       PASSED
tests/test_auth.py::test_login_unknown_email        PASSED
tests/test_auth.py::test_get_me_authenticated       PASSED
tests/test_auth.py::test_get_me_unauthenticated     PASSED
```

---

## Tech Stack

| Layer | Library |
|---|---|
| Web framework | FastAPI 0.115 |
| ASGI server | Uvicorn |
| Database ORM | SQLAlchemy 2.0 (async) |
| Database | SQLite (dev) / PostgreSQL (prod) |
| Auth | python-jose (JWT) + passlib (bcrypt) |
| Validation | Pydantic v2 |
| Config | pydantic-settings |
| Testing | pytest + pytest-asyncio + httpx |
| Linting | Ruff |

---

## License

See [LICENSE](LICENSE).
