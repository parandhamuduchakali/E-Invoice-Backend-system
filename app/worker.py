"""The OCR worker process.

Run alongside the API when ``REDIS_URL`` is set:

    arq app.worker.WorkerSettings

Everything the job needs comes from the database and shared storage, never from
the enqueuing request — the queue carries a document id and plain settings, and
this process reloads the rest.  That is what lets the worker run on a different
machine from the API, and what lets the API restart mid-parse without losing
work.

Scale by running more of these.  ``max_jobs`` bounds how many pages one worker
recognises at once; PaddleOCR is CPU-bound and serialises prediction internally,
so raising it past the core count buys nothing.
"""

from __future__ import annotations

import logging
from typing import Any

from app.config import get_settings
from app.core.queue import OCR_TASK_NAME

logger = logging.getLogger(__name__)

try:  # arq is only needed when Redis is in use
    from arq.connections import RedisSettings
except ImportError:  # pragma: no cover - exercised by not installing arq
    RedisSettings = None  # type: ignore[assignment]


class TransientOcrError(RuntimeError):
    """Raised so arq retries a job that failed for a reason that may pass.

    An engine crash or a resource problem is worth another attempt; a document
    the pipeline cannot read is not, and is never raised for.
    """


def _engine() -> Any:
    """The OCR backend for this worker process.

    Built once per process and reused: loading PaddleOCR takes several seconds
    and holds the model in memory, so doing it per job would dominate the work.
    """
    from app.core.ocr_engine import get_ocr_engine

    return get_ocr_engine()


async def run_document_ocr(
    ctx: dict[str, Any], document_id: int, owner_id: int, options: dict[str, Any]
) -> str:
    """Runs the OCR pipeline for one stored document.

    Args:
        ctx: arq's job context (unused; the job carries everything it needs).
        document_id: Document to process.
        owner_id: Workspace it belongs to, re-checked against the row so a
            queued id cannot reach another workspace's file.
        options: Plain-data pipeline settings from the enqueuer.

    Returns:
        The document's terminal status, which arq stores as the job result.
    """
    from app.exceptions import AppError
    from app.models.document import DocumentStatus
    from app.services import document_service, ocr_service

    # PreprocessOptions is a frozen dataclass and cannot cross Redis, so it
    # travels as a dict and is rebuilt here.
    job_options = dict(options)
    preprocess = job_options.pop("preprocess_options", None)
    if preprocess is not None:
        job_options["options"] = ocr_service.PreprocessOptions(**preprocess)

    # The enqueuer chose a pipeline by name; only a name crosses Redis. The
    # engine factory is a callable so the AI pipeline with Azure Vision never
    # pays for loading PaddleOCR.
    from app.core import pipelines

    requested = job_options.pop("pipeline", None)
    try:
        resolved = pipelines.resolve(requested, _engine)
    except AppError as exc:
        # The API accepted the pipeline, so this worker's environment differs
        # from the API's — a split deployment where only one side has the Azure
        # keys. Nothing here can fix that, and re-running would fail the same
        # way, so the row is failed with the reason instead of being abandoned
        # as 'pending' for ever.
        logger.error("Worker cannot run the '%s' pipeline: %s", requested, exc.message)
        await document_service.fail_document(
            document_id, owner_id, f"The worker cannot run the '{requested}' pipeline: {exc.message}"
        )
        return DocumentStatus.FAILED.value

    outcome = await document_service.process_document(
        document_id, owner_id, resolved.engine, llm=resolved.llm, **job_options
    )

    # arq retries a job by re-raising, and only up to max_tries. Raising for a
    # permanent failure — bytes that are not a readable PDF, an encrypted file —
    # would just re-read the same scan and fail identically, so those are
    # reported as finished and left for a human to retry from /documents.
    if outcome.retryable and ctx.get("job_try", 1) < WorkerSettings.max_tries:
        logger.warning(
            "Document id=%d failed transiently on try %s; letting arq retry.",
            document_id, ctx.get("job_try", 1),
        )
        raise TransientOcrError(f"Document {document_id} failed transiently.")

    logger.info("Job finished for document id=%d: %s.", document_id, outcome.status)
    return outcome.status


# arq registers a task under its function's name while the API enqueues by
# string, so the two must not drift apart.
if run_document_ocr.__name__ != OCR_TASK_NAME:  # pragma: no cover
    raise RuntimeError(
        f"Worker task is named {run_document_ocr.__name__!r} but the API enqueues "
        f"{OCR_TASK_NAME!r}; jobs would never be picked up."
    )


async def startup(ctx: dict[str, Any]) -> None:
    """Configures logging and warms the OCR engine before the first job."""
    from app.logging_config import setup_logging

    settings = get_settings()
    setup_logging(level=settings.log_level, fmt=settings.log_format, log_file=settings.log_file)
    logger.info(
        "OCR worker starting (queue=%s, storage=%s, ocr=%s/%s).",
        settings.queue_name, settings.storage_backend,
        settings.ocr_backend, settings.ocr_model_profile,
    )
    # Load the model now rather than on the first job, so a worker that cannot
    # start its engine fails visibly at boot instead of failing a user's upload.
    try:
        _engine()
    except Exception:
        logger.exception("OCR engine could not be initialised; jobs will fail until this is fixed.")


async def shutdown(ctx: dict[str, Any]) -> None:
    logger.info("OCR worker shutting down.")


def redis_settings() -> Any:
    """Connection settings for the queue.

    Falls back to arq's localhost default when ``REDIS_URL`` is unset — running
    this worker without Redis is a mistake, and a connection error names it more
    clearly than an import-time crash would.
    """
    if RedisSettings is None:
        raise RuntimeError("arq is not installed: pip install -r requirements.txt")
    settings = get_settings()
    return RedisSettings.from_dsn(settings.redis_url) if settings.uses_redis else RedisSettings()


_settings = get_settings()


class WorkerSettings:
    """arq entry point — ``arq app.worker.WorkerSettings``."""

    functions = [run_document_ocr]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = redis_settings() if RedisSettings is not None else None
    queue_name = _settings.queue_name
    # A page takes tens of seconds and a long PDF takes minutes; cutting a job
    # off early would fail a document for no reason.
    job_timeout = _settings.job_timeout_seconds
    # OCR is CPU-bound, so concurrency past the core count only adds contention.
    max_jobs = _settings.ocr_max_concurrent_jobs
    # A failed parse is usually the document, not a blip. One retry covers a
    # worker restart; more would burn CPU re-reading the same bad scan.
    max_tries = 2
    keep_result = 3600
