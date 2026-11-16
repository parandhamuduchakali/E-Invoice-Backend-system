# API verification and Pydantic Logfire

Verified locally on 16 November 2026. The backend regression evaluation passed
**506 tests, with 1 skipped**. The frontend passed **85 tests, with 14 optional
live API tests skipped**, and its production build passed. These results are
evidence for the tested behavior, not a guarantee of all production integrations.

The coordinated [production hardening report](production-hardening.md) includes
the subsequent security changes, patched dependencies and live API verification.

## Authentication results

- Login, invalid-credential rejection, refresh rotation and refresh replay
  rejection are covered by isolated API tests.
- Logout now returns 204 when no session exists and on repeated calls. It clears
  the browser refresh cookie and revokes the supplied refresh token. A previously
  issued access token remains valid until expiry; password reset revokes both
  access and refresh tokens by advancing the user's token version.
- The frontend now waits for successful logout before clearing its state. If the
  request fails, it keeps the signed-in page and shows a retry action. Automatic
  session expiry still clears invalid credentials immediately.
- Forgot/reset tests cover generic responses for known and unknown emails,
  token expiry, single use, replacement by a newer reset link, old-password
  rejection, new-password login, and revocation of pre-reset sessions. The form
  now uses the backend's 10-character minimum.
- Live local checks confirmed HTTP 200 for `/health` and `/ready`, repeated
  no-session logout returning 204, refresh without credentials returning 401,
  and invalid forgot-password input returning 422. Existing accounts were not
  reset and real email was not sent as part of verification.

**Current delivery limitation:** `EMAIL_BACKEND=console`; SMTP host and
credentials are unset. Development reset messages go to the local console, not
an inbox. Real delivery requires `EMAIL_BACKEND=smtp`, the `SMTP_*` settings, a
correct `FRONTEND_URL`, and an inbox delivery test. Production refuses console
email for password resets. The current `IRP_BACKEND=mock` also means government
submissions are simulated, not live filings.

## Logging and evaluations

The optional Logfire integration uses a private SDK instance and an explicit
allowlist of API metadata: method, route template, status, duration and failed
flag. It does not export ordinary application logs, headers, cookies, caller
request IDs, query strings, request/response bodies, document text, filenames,
email/reset-message bodies, passwords, keys or exception messages/stacks. Tests
assert that secret markers in these inputs never enter the in-memory exporter.
Auth route names are preserved through a narrow scrubbing allowlist; ordinary
secret scrubbing remains enabled. Telemetry failures do not fail API requests.

The supplied key is stored in the ignored backend `.env` as a Pydantic
`SecretStr`, with `LOGFIRE_ENABLED=true`. It is never a frontend `VITE_*` setting.
Install `pip install -r requirements-observability.txt` in another environment.
The backend was restarted with tracing enabled. Token validation returned HTTP
200; evaluation ingestion was acknowledged by Logfire. API trace metadata was
queried back successfully from the project.

[Open the Logfire project](https://logfire-us.pydantic.dev/cparandhamudu/e-invoice-backed).
Filter Live view by `service_name = 'e-invoice-backend'`. API traces use the
span name `API {method}`; evaluation root spans use `Evaluation {suite}`.
These are deterministic evaluation summaries in traces, not hosted LLM-judge
experiments. They include numeric scores and pass/fail results, not invoice
inputs or expected/actual field values.

```powershell
$env:DEBUG = 'false'
.venv/Scripts/python.exe -m scripts.evaluate_api --logfire
.venv/Scripts/python.exe -m scripts.evaluate_api --auth-only --logfire
.venv/Scripts/python.exe -m app.eval --fail-under 0.99 --logfire
```

`evaluate_api` runs tests in their isolated databases with email capture and
telemetry disabled in the test subprocess. It then publishes only numeric suite
results from the parent process. Its local JSON report is
`.qa-verification/api-evaluation.json`. Skipped checks are reported separately
and never counted as passes. Extraction evaluation still has one golden invoice
and eleven checked fields; its 1.000 F1 result does not establish 99% accuracy
across unseen uploads.

Implementation follows the Pydantic documentation for
[manual tracing](https://pydantic.dev/docs/logfire/instrument/python/manual/),
[credential configuration](https://pydantic.dev/docs/logfire/manage/create-write-tokens/)
and [sensitive-data scrubbing](https://pydantic.dev/docs/logfire/instrument/python/scrubbing/).
