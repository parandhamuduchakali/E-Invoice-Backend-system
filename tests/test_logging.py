"""Tests for the logging system: formats, file output, request ids, access lines."""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.logging_config import request_id_var, setup_logging
from app.middleware import RequestContextMiddleware


def _app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)

    @app.get("/ping")
    async def ping() -> dict[str, str | None]:
        logging.getLogger("app.test").info("inside handler")
        return {"request_id": request_id_var.get()}

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("boom")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


def test_json_logs_to_file_with_request_id_and_extras(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "app.log"
    setup_logging(level="INFO", fmt="json", log_file=str(log_file))
    try:
        client = TestClient(_app())
        response = client.get("/ping?x=1", headers={"X-Request-ID": "abc123"})
        assert response.status_code == 200
        assert response.headers["x-request-id"] == "abc123"
        assert response.json()["request_id"] == "abc123"

        for handler in logging.getLogger().handlers:
            handler.flush()
        lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]

        handler_line = next(entry for entry in lines if entry["message"] == "inside handler")
        assert handler_line["request_id"] == "abc123"
        assert handler_line["logger"] == "app.test"

        access = next(entry for entry in lines if entry["logger"] == "app.access")
        assert access["message"].startswith("GET /ping?x=1 -> 200 in ")
        assert access["method"] == "GET" and access["status"] == 200 and access["duration_ms"] >= 0
        assert access["request_id"] == "abc123"
    finally:
        setup_logging(level="WARNING", fmt="text")


def test_generated_request_id_error_level_and_health_skipped(tmp_path: Path) -> None:
    log_file = tmp_path / "app.log"
    setup_logging(level="INFO", fmt="text", log_file=str(log_file))
    try:
        client = TestClient(_app(), raise_server_exceptions=False)
        ok = client.get("/health")
        assert ok.status_code == 200
        generated = client.get("/ping")
        assert len(generated.headers["x-request-id"]) == 32  # generated uuid4 hex
        boom = client.get("/boom")
        assert boom.status_code == 500  # answered by Starlette's outermost error middleware

        for handler in logging.getLogger().handlers:
            handler.flush()
        text = log_file.read_text(encoding="utf-8")
        assert "/health" not in text  # skipped path
        assert "[ERROR   ]" in text and "GET /boom -> 500" in text
        assert "\033[" not in text  # no ANSI colour in files
    finally:
        setup_logging(level="WARNING", fmt="text")


def test_known_third_party_warnings_are_suppressed(tmp_path: Path) -> None:
    log_file = tmp_path / "app.log"
    setup_logging(level="INFO", fmt="text", log_file=str(log_file))
    try:
        warnings.warn('Field "model_kwargs" in TransformersEngineConfig has conflict with protected namespace "model_".', UserWarning, stacklevel=1)
        warnings.warn("No ccache found. Please be aware …", UserWarning, stacklevel=1)
        warnings.warn("Something genuinely unexpected", UserWarning, stacklevel=1)
        for handler in logging.getLogger().handlers:
            handler.flush()
        text = log_file.read_text(encoding="utf-8")
        assert "protected namespace" not in text
        assert "ccache" not in text
        assert "genuinely unexpected" in text and "py.warnings" in text
    finally:
        warnings.resetwarnings()
        logging.captureWarnings(False)
        setup_logging(level="WARNING", fmt="text")
