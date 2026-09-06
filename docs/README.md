# Technical documentation

Reference material for people working *on* this codebase. The project
[`README.md`](../README.md) is the guide for people *running* it — install,
configure, deploy — and is not repeated here.

| Document | What it covers | Written by |
|---|---|---|
| [`architecture.md`](architecture.md) | How the layers fit together, where a request goes, and why the boundaries are where they are | hand |
| [`api-reference.md`](api-reference.md) | Every HTTP route: parameters, request and response models, status codes, plus every schema | generated |
| [`code-reference.md`](code-reference.md) | Every module, class and function in `app/`, with its real signature and docstring | generated |

## Regenerating

```bash
python docs/generate.py
```

`api-reference.md` is built from the OpenAPI schema FastAPI produces, and
`code-reference.md` from the source's own AST — so both describe what the code
does now rather than what it did when someone last wrote about it. Neither is
edited by hand; run the generator after changing a signature or a route.

The generator reads the AST rather than importing modules, so it works even
without the optional stacks (PaddleOCR, boto3, redis) installed. It does import
the app once, in a subprocess, to read the OpenAPI schema.

## Where things live

```
app/
├── main.py            application factory, middleware order, health checks, SPA mount
├── config.py          every setting, with its default and why it has one
├── database.py        async engine, session dependency, SQLite auto-migration
├── middleware.py      request id, access log, per-request context
├── exceptions.py      the error hierarchy and its HTTP mapping
├── api/v1/endpoints/  one module per resource — thin, HTTP-shaped
├── services/          the business logic; no FastAPI imports
├── core/              cross-cutting machinery (security, permissions, OCR, IRP, storage)
├── models/            SQLAlchemy ORM
├── schemas/           Pydantic request and response models
└── eval/              the extraction quality gate
```

The rule the layout enforces: **endpoints validate and delegate, services
decide, core provides.** A service never imports FastAPI, so it can be called
from the worker or a test without a request; an endpoint never contains a
business rule, so the rule cannot differ between HTTP and any other caller.

## Reading order for a new contributor

1. [`architecture.md`](architecture.md) — the shape of the thing.
2. `app/api/v1/endpoints/invoices.py` — the busiest resource, and the one that
   shows the endpoint/service split most clearly.
3. `app/services/invoice_service.py` and `app/services/einvoice_service.py` —
   the GST arithmetic and the INV-01 mapping, which is where the domain lives.
4. `app/core/irp/` — how a document actually reaches the government portal.
5. [`api-reference.md`](api-reference.md) when you need the exact contract.
