"""Structured logging configuration for the E-Invoice backend.

One configuration covers the whole process:

* **Application loggers** (``app.*``), **uvicorn** (server + access lines) and
  **Python warnings** all go through the same handlers and formatter, so the
  console and the log file have one consistent format instead of uvicorn's
  ``INFO:     …`` lines mixed with ours.
* **Two formats**: ``text`` (coloured, for a terminal) and ``json`` (one object
  per line, for log aggregators).  Both include the request id when a record
  is emitted while handling an HTTP request (see :mod:`app.middleware`).
* **Optional rotating file** (``LOG_FILE``): 10 MB × 5 backups, UTF-8.
* **Noise control**: known-harmless third-party warnings (PaddleX's pydantic
  namespace notice, Paddle's ccache hint, PyMuPDF's ``fitz`` alias) are
  dropped; SQLAlchemy engine chatter stays at WARNING.

Usage::

    from app.logging_config import setup_logging
    setup_logging(level="INFO", fmt="text", log_file="logs/app.log")
    logger = logging.getLogger(__name__)
    logger.info("Server started", extra={"port": 8000})
"""

from __future__ import annotations

import contextvars
import json
import logging
import logging.handlers
import sys
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Set by RequestContextMiddleware for the duration of a request.
request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)

_STANDARD_RECORD_KEYS = {
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename", "module",
    "exc_info", "exc_text", "stack_info", "lineno", "funcName", "created", "msecs",
    "relativeCreated", "thread", "threadName", "processName", "process", "message",
    "taskName", "request_id",
}

# Third-party warnings that are known and harmless in this application.
_IGNORED_WARNINGS: tuple[tuple[type[Warning], str], ...] = (
    (UserWarning, r'Field "model_\w+" in \w+ has conflict with protected namespace "model_"'),
    (UserWarning, r"No ccache found"),
    (UserWarning, r"`lang` and `ocr_version` will be ignored"),
    (DeprecationWarning, r"The `fitz` API is deprecated"),
    (UserWarning, r"The `fitz` API is deprecated"),
)


class _RequestIdFilter(logging.Filter):
    """Stamps every record with the current request id (or ``None``)."""

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        record.request_id = request_id_var.get()
        return True


class _JsonFormatter(logging.Formatter):
    """Renders a log record as a single JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:  # noqa: A003
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        request_id = getattr(record, "request_id", None)
        if request_id:
            payload["request_id"] = request_id
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        for key, value in record.__dict__.items():
            if key not in _STANDARD_RECORD_KEYS and not key.startswith("_"):
                payload[key] = value
        return json.dumps(payload, default=str)


class _TextFormatter(logging.Formatter):
    """Human-readable formatter with level colours and the request id."""

    _COLOURS = {
        "DEBUG": "\033[36m",
        "INFO": "\033[32m",
        "WARNING": "\033[33m",
        "ERROR": "\033[31m",
        "CRITICAL": "\033[35m",
    }
    _RESET = "\033[0m"

    def __init__(self, colour: bool = True) -> None:
        super().__init__()
        self._colour = colour

    def format(self, record: logging.LogRecord) -> str:  # noqa: A003
        colour = self._COLOURS.get(record.levelname, "") if self._colour else ""
        reset = self._RESET if colour else ""
        ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
        request_id = getattr(record, "request_id", None)
        rid = f" [{request_id[:8]}]" if request_id else ""
        line = f"{ts} {colour}[{record.levelname:<8}]{reset}{rid} {record.name}: {record.getMessage()}"
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def setup_logging(
    level: str = "INFO",
    fmt: str = "text",
    log_file: str = "",
    *,
    access_log_level: str = "INFO",
) -> None:
    """Configures logging for the whole process.

    Should be called once at application startup, before any loggers are used.

    Args:
        level: Root logging level name (``DEBUG``, ``INFO`` …).
        fmt: ``"json"`` for structured logs, ``"text"`` for human-readable output.
        log_file: Optional path for a rotating file handler (10 MB × 5). The
            parent directory is created. Empty → stdout only.
        access_log_level: Level for uvicorn's per-request access lines. Use
            ``WARNING`` in production to keep only errors, ``INFO`` in
            development to see every request.
    """
    root_level = getattr(logging, level.upper(), logging.INFO)

    handlers: list[logging.Handler] = []
    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setFormatter(_JsonFormatter() if fmt == "json" else _TextFormatter(colour=sys.stdout.isatty()))
    handlers.append(stdout_handler)

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        # Files never get ANSI colour codes.
        file_handler.setFormatter(_JsonFormatter() if fmt == "json" else _TextFormatter(colour=False))
        handlers.append(file_handler)

    request_filter = _RequestIdFilter()
    for handler in handlers:
        handler.addFilter(request_filter)

    logging.basicConfig(level=root_level, handlers=handlers, force=True)

    # Route uvicorn through our handlers so every line shares one format.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True
    logging.getLogger("uvicorn.access").setLevel(getattr(logging, access_log_level.upper(), logging.INFO))

    # Third-party noise.
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("paddlex").setLevel(logging.WARNING)
    logging.getLogger("ppocr").setLevel(logging.WARNING)

    # warnings.warn(...) → the "py.warnings" logger, minus the known-harmless ones.
    # Toggle off/on so the hook is (re)installed even if something replaced
    # warnings.showwarning since the last call.
    logging.captureWarnings(False)
    logging.captureWarnings(True)
    for category, pattern in _IGNORED_WARNINGS:
        warnings.filterwarnings("ignore", message=pattern, category=category)
