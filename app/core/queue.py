"""Where OCR jobs go.

Without ``REDIS_URL`` a job is a FastAPI background task: it runs in the API
process, so a restart abandons it and a second replica cannot help with the
backlog.  That is fine for one worker on one box and wrong for anything else.

With ``REDIS_URL`` set, the job is enqueued to Redis and picked up by
``app.worker``.  The API then does nothing but write a row and push an id —
it can restart mid-parse without losing the work, and workers scale
independently of web traffic.

Which backend is live is decided once, by configuration; nothing that enqueues
a job needs to know.  :func:`enqueue_ocr` is the whole interface.
"""

from __future__ import annotations

import logging
from typing import Any

from app.config import get_settings

logger = logging.getLogger(__name__)

OCR_TASK_NAME = "run_document_ocr"
"""Name the worker registers the OCR job under; the enqueuer must match it."""

_pool: Any = None


async def get_pool() -> Any:
    """Returns the shared arq Redis pool, creating it on first use.

    Raises:
        ServiceUnavailableError: When arq or redis is not installed.
    """
    global _pool
    if _pool is None:
        settings = get_settings()
        try:
            from arq import create_pool
            from arq.connections import RedisSettings
        except ImportError as exc:  # deferred: single-process mode needs neither
            from app.exceptions import ServiceUnavailableError

            raise ServiceUnavailableError(
                "REDIS_URL is set but arq is not installed: pip install -r requirements.txt"
            ) from exc

        _pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
        logger.info("Connected to Redis for job queueing (queue=%s).", settings.queue_name)
    return _pool


async def close_pool() -> None:
    """Closes the Redis pool at shutdown."""
    global _pool
    if _pool is not None:
        await _pool.aclose()
        _pool = None


async def enqueue_ocr(document_id: int, owner_id: int, options: dict[str, Any]) -> str | None:
    """Hands an OCR job to Redis.

    Args:
        document_id: The stored document to process.
        owner_id: Workspace the document belongs to — re-checked by the worker
            so a queued id cannot be used to reach another workspace's file.
        options: Pipeline settings (dpi, max_pages, preprocessing flags).
            Passed as plain data because everything on the queue must survive
            a round trip through Redis; the worker rebuilds the objects.

    Returns:
        The arq job id, or None when the job could not be enqueued.
    """
    settings = get_settings()
    pool = await get_pool()
    job = await pool.enqueue_job(
        OCR_TASK_NAME,
        document_id,
        owner_id,
        options,
        _queue_name=settings.queue_name,
    )
    if job is None:
        # arq returns None when a job with the same id already exists.
        logger.info("Document id=%d is already queued; not enqueuing twice.", document_id)
        return None
    logger.info("Document id=%d enqueued as job %s.", document_id, job.job_id)
    return str(job.job_id)
