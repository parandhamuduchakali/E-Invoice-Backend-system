"""The pieces that let the API run as more than one process.

Three things are per-process by default and have to become shared before a
second replica exists: where documents are stored, where OCR jobs live, and
where login attempts are counted. Each has a single-process default and a
shared implementation; these tests cover the shared ones and the switch
between them.

The Redis limiter is exercised against ``fakeredis`` — a real implementation of
the commands, in process — rather than a mock, because the thing worth testing
is the sliding-window algorithm, and a mock would only assert that the calls
were made in the order I wrote them.
"""

from __future__ import annotations

import asyncio

import pytest

from app.config import Settings
from app.core import rate_limit
from app.core.rate_limit import RedisSlidingWindowLimiter, SlidingWindowLimiter
from app.core.storage import LocalStorage, get_storage, reset_storage_cache
from app.exceptions import RateLimitedError

fakeredis = pytest.importorskip("fakeredis")


@pytest.fixture()
def redis_client():
    return fakeredis.aioredis.FakeRedis(decode_responses=True)


# ── Storage ────────────────────────────────────────────────────────────────


async def test_local_storage_round_trip(tmp_path) -> None:
    storage = LocalStorage(str(tmp_path))

    assert await storage.exists("1/scan.png") is False
    await storage.write("1/scan.png", b"bytes")
    assert await storage.exists("1/scan.png") is True
    assert await storage.read("1/scan.png") == b"bytes"

    await storage.delete("1/scan.png")
    assert await storage.exists("1/scan.png") is False
    # Deleting what is not there is not an error — callers delete the row first.
    await storage.delete("1/scan.png")

    with pytest.raises(FileNotFoundError):
        await storage.read("1/gone.png")


async def test_local_storage_refuses_keys_that_escape_the_root(tmp_path) -> None:
    """Keys reach the database, where they could be tampered with."""
    storage = LocalStorage(str(tmp_path))
    for key in ("../../etc/passwd", "1/../../secrets.env"):
        with pytest.raises(ValueError, match="escapes the upload root"):
            storage.path(key)

    # A normal nested key is fine.
    assert storage.path("42/abc.pdf").is_relative_to(tmp_path)


def test_storage_backend_follows_configuration(monkeypatch) -> None:
    """`local` by default; `s3` when asked, and only with a bucket to write to."""
    from app.core import storage as storage_module
    from app.exceptions import ServiceUnavailableError

    reset_storage_cache()
    assert get_storage().name == "local"

    monkeypatch.setattr(
        storage_module, "get_settings",
        lambda: Settings(storage_backend="s3", s3_bucket="scans"),
    )
    reset_storage_cache()
    assert get_storage().name == "s3"

    # Selecting s3 without a bucket is a configuration error, caught at startup
    # rather than on the first upload.
    monkeypatch.setattr(
        storage_module, "get_settings", lambda: Settings(storage_backend="s3", s3_bucket="")
    )
    reset_storage_cache()
    with pytest.raises(ServiceUnavailableError, match="S3_BUCKET"):
        get_storage()

    reset_storage_cache()


def test_s3_keys_are_prefixed(monkeypatch) -> None:
    """Objects land under S3_PREFIX so a shared bucket stays navigable."""
    from app.core.storage import S3Storage

    storage = S3Storage(Settings(storage_backend="s3", s3_bucket="scans", s3_prefix="documents"))
    assert storage._object_key("7/abc.pdf") == "documents/7/abc.pdf"

    flat = S3Storage(Settings(storage_backend="s3", s3_bucket="scans", s3_prefix=""))
    assert flat._object_key("7/abc.pdf") == "7/abc.pdf"


# ── Shared rate limiting ───────────────────────────────────────────────────


async def test_redis_limiter_allows_then_blocks(redis_client) -> None:
    limiter = RedisSlidingWindowLimiter(redis_client, max_attempts=3, window_seconds=60)

    for _ in range(3):
        await limiter.check("ip|user")  # inside the allowance

    with pytest.raises(RateLimitedError) as raised:
        await limiter.check("ip|user")
    assert raised.value.retry_after > 0
    assert raised.value.status_code == 429


async def test_redis_limiter_keeps_keys_apart(redis_client) -> None:
    """One user tripping the limit must not lock out another."""
    limiter = RedisSlidingWindowLimiter(redis_client, max_attempts=2, window_seconds=60)

    await limiter.check("ip-a|alice")
    await limiter.check("ip-a|alice")
    with pytest.raises(RateLimitedError):
        await limiter.check("ip-a|alice")

    await limiter.check("ip-b|bob")  # unaffected


async def test_redis_limiter_reset_clears_a_key(redis_client) -> None:
    """A successful login forgives the failures that preceded it."""
    limiter = RedisSlidingWindowLimiter(redis_client, max_attempts=2, window_seconds=60)
    await limiter.check("key")
    await limiter.check("key")

    await limiter.reset("key")
    await limiter.check("key")  # would raise without the reset


async def test_redis_limiter_window_slides(redis_client) -> None:
    """Attempts stop counting once they fall out of the window."""
    limiter = RedisSlidingWindowLimiter(redis_client, max_attempts=2, window_seconds=1)
    await limiter.check("key")
    await limiter.check("key")
    with pytest.raises(RateLimitedError):
        await limiter.check("key")

    await asyncio.sleep(1.1)
    await limiter.check("key")  # the window has moved past both attempts


async def test_concurrent_attempts_cannot_exceed_the_limit(redis_client) -> None:
    """The count and the insert are one pipeline, so requests cannot interleave.

    Counting first and writing after would let several requests all read the
    same 'under the limit' value and every one of them be allowed.
    """
    limiter = RedisSlidingWindowLimiter(redis_client, max_attempts=5, window_seconds=60)

    results = await asyncio.gather(
        *(limiter.check("burst") for _ in range(20)), return_exceptions=True
    )
    allowed = sum(1 for r in results if r is None)
    rejected = sum(1 for r in results if isinstance(r, RateLimitedError))

    assert allowed == 5, f"{allowed} attempts got through a limit of 5"
    assert rejected == 15


async def test_limiter_falls_back_to_in_process_without_redis() -> None:
    """No REDIS_URL means the in-memory limiter, not an error."""
    await rate_limit.reset_redis_limiter()
    limiter = await rate_limit._limiter()
    assert isinstance(limiter, SlidingWindowLimiter)


# ── Queue selection ────────────────────────────────────────────────────────


def test_uses_redis_reflects_configuration() -> None:
    assert Settings(redis_url="").uses_redis is False
    assert Settings(redis_url="   ").uses_redis is False
    assert Settings(redis_url="redis://localhost:6379").uses_redis is True


def test_worker_task_name_matches_what_the_api_enqueues() -> None:
    """A rename on either side would leave jobs sitting in the queue for ever."""
    from app.core.queue import OCR_TASK_NAME
    from app.worker import WorkerSettings, run_document_ocr

    assert run_document_ocr.__name__ == OCR_TASK_NAME
    assert WorkerSettings.functions == [run_document_ocr]
    # The worker must read the queue the API writes to.
    assert WorkerSettings.queue_name == Settings().queue_name


def test_worker_job_options_survive_a_redis_round_trip() -> None:
    """Everything enqueued has to be plain JSON-able data.

    ``PreprocessOptions`` is a frozen dataclass; putting one on the queue
    directly would pickle an app class into Redis and break the moment the
    worker runs a different version.
    """
    import json

    from app.services.ocr_service import PreprocessOptions

    options = {
        "dpi": 200, "max_pages": 20, "max_mb": 20, "use_text_layer": False,
        "preprocess_options": {
            "enabled": True, "deskew": True, "denoise": False, "binarize": False
        },
    }
    # Round-trips as JSON, so it survives any serialiser arq is configured with.
    revived = json.loads(json.dumps(options))
    rebuilt = PreprocessOptions(**revived.pop("preprocess_options"))

    assert rebuilt.enabled and rebuilt.deskew
    assert not rebuilt.denoise and not rebuilt.binarize
    assert revived["dpi"] == 200


# ── The switch actually flips ──────────────────────────────────────────────


async def test_upload_enqueues_to_redis_when_configured(client, monkeypatch) -> None:
    """With REDIS_URL set the endpoint must enqueue, not run OCR in-process.

    Only the in-process branch was covered before: `uses_redis` was tested for
    reading configuration correctly, but nothing asserted the endpoint acted on
    it. A wrong branch here would look fine in development and quietly lose
    every job in production.
    """
    import base64

    from app.api.v1.endpoints import documents as documents_endpoint
    from app.config import get_settings
    from app.core.ocr_engine import get_ocr_engine
    from app.main import app as fastapi_app
    from tests.conftest import register_and_login

    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    fastapi_app.dependency_overrides[get_ocr_engine] = lambda: object()

    enqueued: list[tuple] = []

    async def fake_enqueue(document_id, owner_id, options):
        enqueued.append((document_id, owner_id, options))
        return "job-1"

    def fail_in_process(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("OCR ran in-process while Redis was configured")

    monkeypatch.setattr(documents_endpoint.queue, "enqueue_ocr", fake_enqueue)
    monkeypatch.setattr(documents_endpoint.document_service, "process_document", fail_in_process)

    # Sign in *before* switching Redis on: the login endpoint runs through the
    # rate limiter, which would then try to reach a real Redis and hang.
    headers = await register_and_login(client, "owner@example.com")
    monkeypatch.setattr(get_settings(), "redis_url", "redis://localhost:6379/0")

    try:
        response = await client.post(
            "/api/v1/documents/", files={"file": ("scan.png", png, "image/png")}, headers=headers
        )
        assert response.status_code == 202, response.text

        assert len(enqueued) == 1, "the upload did not reach the queue"
        document_id, owner_id, options = enqueued[0]
        assert document_id == response.json()["id"]
        assert owner_id > 0
        # The worker rebuilds PreprocessOptions from this, so it has to be plain data.
        assert isinstance(options["preprocess_options"], dict)
        assert set(options) == {"dpi", "max_pages", "max_mb", "use_text_layer", "preprocess_options", "pipeline"}
        # The worker resolves the pipeline by name; only a name may cross Redis.
        assert options["pipeline"] == "rules"
    finally:
        monkeypatch.setattr(get_settings(), "redis_url", "")
        fastapi_app.dependency_overrides.pop(get_ocr_engine, None)


# ── S3 backend ─────────────────────────────────────────────────────────────


class _FakeS3:
    """The handful of boto3 calls S3Storage makes, backed by a dict."""

    class exceptions:  # noqa: N801 - mirrors boto3's client.exceptions shape
        class NoSuchKey(Exception):  # noqa: N818 - the name boto3 uses; S3Storage catches it by name
            pass

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def put_object(self, Bucket, Key, Body):  # noqa: N803 - boto3's casing
        self.objects[f"{Bucket}/{Key}"] = Body

    def get_object(self, Bucket, Key):  # noqa: N803
        try:
            body = self.objects[f"{Bucket}/{Key}"]
        except KeyError:
            raise self.exceptions.NoSuchKey(Key) from None
        return {"Body": type("B", (), {"read": staticmethod(lambda: body)})()}

    def delete_object(self, Bucket, Key):  # noqa: N803
        self.objects.pop(f"{Bucket}/{Key}", None)

    def head_object(self, Bucket, Key):  # noqa: N803
        if f"{Bucket}/{Key}" not in self.objects:
            raise self.exceptions.NoSuchKey(Key)


@pytest.fixture()
def s3_storage(monkeypatch):
    """S3Storage wired to a stub client, so the real call paths run."""
    from app.core.storage import S3Storage

    storage = S3Storage(Settings(storage_backend="s3", s3_bucket="scans", s3_prefix="documents"))
    fake = _FakeS3()
    monkeypatch.setattr(storage, "_s3", lambda: fake)
    return storage, fake


async def test_s3_round_trip(s3_storage) -> None:
    storage, fake = s3_storage

    assert await storage.exists("7/scan.pdf") is False
    await storage.write("7/scan.pdf", b"pdf-bytes")

    # Stored under the configured prefix, not at the bucket root.
    assert "scans/documents/7/scan.pdf" in fake.objects
    assert await storage.exists("7/scan.pdf") is True
    assert await storage.read("7/scan.pdf") == b"pdf-bytes"

    await storage.delete("7/scan.pdf")
    assert await storage.exists("7/scan.pdf") is False


async def test_s3_missing_key_raises_filenotfound(s3_storage) -> None:
    """The services catch FileNotFoundError; a boto3 NoSuchKey would escape as a 500."""
    storage, _ = s3_storage
    with pytest.raises(FileNotFoundError):
        await storage.read("7/gone.pdf")


async def test_s3_delete_is_idempotent(s3_storage) -> None:
    """The row is deleted first, so a repeated delete must not raise."""
    storage, _ = s3_storage
    await storage.delete("7/never-existed.pdf")


# ── Retry classification ───────────────────────────────────────────────────


def test_permanent_failures_are_not_retried() -> None:
    """Re-reading a file that is not a PDF produces the same failure every time."""
    from app.services.document_service import PERMANENT_ERROR_CODES

    # These come from AppError subclasses raised by the pipeline itself.
    assert "BAD_REQUEST" in PERMANENT_ERROR_CODES
    assert "PAYLOAD_TOO_LARGE" in PERMANENT_ERROR_CODES
    # An engine crash surfaces as SERVICE_UNAVAILABLE and *is* worth retrying.
    assert "SERVICE_UNAVAILABLE" not in PERMANENT_ERROR_CODES


async def test_worker_retries_only_transient_failures(monkeypatch) -> None:
    """arq retries by re-raising, so the worker must raise selectively.

    Before this, process_document swallowed every exception and the job always
    looked successful — which made the worker's max_tries setting dead code.
    """
    from app.services import document_service
    from app.services.document_service import OcrOutcome
    from app.worker import TransientOcrError, run_document_ocr

    monkeypatch.setattr("app.worker._engine", lambda: object())
    options = {"dpi": 200, "max_pages": 5, "max_mb": 20, "use_text_layer": False,
               "preprocess_options": {"enabled": True, "deskew": True,
                                      "denoise": False, "binarize": False}}

    async def outcome(status, retryable):
        async def _run(*a, **k):
            return OcrOutcome(status, retryable)
        return _run

    # Transient on the first try -> raise so arq schedules another attempt.
    monkeypatch.setattr(document_service, "process_document", await outcome("failed", True))
    with pytest.raises(TransientOcrError):
        await run_document_ocr({"job_try": 1}, 1, 1, options)

    # Same failure on the last try -> stop; the document is already marked failed.
    assert await run_document_ocr({"job_try": 2}, 1, 1, options) == "failed"

    # Permanent failure -> never retried, however early in the attempts.
    monkeypatch.setattr(document_service, "process_document", await outcome("failed", False))
    assert await run_document_ocr({"job_try": 1}, 1, 1, options) == "failed"

    # Success is just reported.
    monkeypatch.setattr(document_service, "process_document", await outcome("processed", False))
    assert await run_document_ocr({"job_try": 1}, 1, 1, options) == "processed"


# ── Metrics ────────────────────────────────────────────────────────────────


async def test_metrics_endpoint_exposes_request_series(client) -> None:
    from app.core import metrics

    if not metrics.AVAILABLE:
        pytest.skip("prometheus-client is not installed")

    await client.get("/health")
    body = (await client.get("/metrics")).text

    assert "einvoice_http_requests_total" in body
    assert "einvoice_http_request_duration_seconds" in body
    assert 'route="/health"' in body


async def test_metrics_label_by_route_not_by_id(client) -> None:
    """One series per route. Labelling by resolved path is how a metrics
    backend gets taken down by its own client — an id per invoice would mint
    an unbounded number of series."""
    from app.core import metrics

    if not metrics.AVAILABLE:
        pytest.skip("prometheus-client is not installed")

    from tests.conftest import register_and_login

    headers = await register_and_login(client, "metrics@example.com")
    for invoice_id in (11, 22, 33):
        await client.get(f"/api/v1/invoices/{invoice_id}", headers=headers)

    body = (await client.get("/metrics")).text
    assert 'route="/api/v1/invoices/{invoice_id}"' in body
    for invoice_id in (11, 22, 33):
        assert f'route="/api/v1/invoices/{invoice_id}"' not in body


def test_metrics_degrade_without_the_package(monkeypatch) -> None:
    """The dependency is optional; the instrumentation must not require it."""
    from app.core import metrics

    monkeypatch.setattr(metrics, "AVAILABLE", False)
    metrics.observe_request("GET", "/x", 200, 0.01)   # no-ops, must not raise
    metrics.observe_ocr("processed", 1.0)
    metrics.ocr_started()
    metrics.ocr_finished()

    payload, content_type = metrics.render()
    assert b"not installed" in payload
    assert content_type.startswith("text/plain")
