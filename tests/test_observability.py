"""Telemetry uses an allowlist; secret values never reach the SDK exporter."""

import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core import observability
from app.logging_config import request_id_var
from app.middleware import RequestContextMiddleware


def test_disabled_configuration_does_not_load_exporter(monkeypatch):
    monkeypatch.setattr(observability, "_client", None)
    assert not observability.configure(SimpleNamespace(logfire_enabled=False))
    assert observability.start_request("GET") is None


def test_ingestion_hook_counts_only_telemetry_responses(monkeypatch):
    monkeypatch.setattr(observability, "_delivery", {"accepted": 0, "rejected": 0})
    for path, status in [("/v1/info", 200), ("/v1/traces", 200), ("/v1/logs", 401)]:
        observability._response(
            SimpleNamespace(
                response=SimpleNamespace(request=SimpleNamespace(path_url=path), status_code=status)
            )
        )
    assert observability.delivery_status() == {"accepted": 1, "rejected": 1}


def test_initialization_failure_never_exposes_token(monkeypatch, caplog):
    import logfire

    monkeypatch.setattr(observability, "_client", None)

    def fail(**kwargs):
        raise RuntimeError("PRIVATE_SENTINEL")

    monkeypatch.setattr(logfire, "configure", fail)
    settings = SimpleNamespace(
        logfire_enabled=True,
        logfire_token=SecretStr("PRIVATE_SENTINEL"),
        logfire_service_name="test",
        app_version="test",
        environment="test",
    )
    assert not observability.configure(settings)
    assert "PRIVATE_SENTINEL" not in caplog.text


def test_exported_spans_exclude_payloads_queries_headers_paths_and_exceptions(monkeypatch):
    import logfire
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    client = logfire.configure(
        local=True,
        send_to_logfire=False,
        console=False,
        metrics=False,
        inspect_arguments=False,
        add_baggage_to_attributes=False,
        scrubbing=logfire.ScrubbingOptions(callback=observability.scrub_match),
        additional_span_processors=[SimpleSpanProcessor(exporter)],
    )
    monkeypatch.setattr(observability, "_client", client)
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)

    @app.post("/private/{value}")
    async def endpoint(value: str, payload: dict):
        return payload

    @app.get("/boom")
    async def boom():
        raise RuntimeError("PRIVATE_EXCEPTION")

    @app.post("/auth/forgot-password")
    async def recover(payload: dict):
        return {"ok": True}

    http = TestClient(app, raise_server_exceptions=False)
    response = http.post(
        "/private/PRIVATE_PATH?token=PRIVATE_QUERY",
        json={"password": "PRIVATE_BODY"},
        headers={
            "Authorization": "Bearer PRIVATE_AUTH",
            "X-Request-ID": "PRIVATE_ID",
            "Cookie": "session=PRIVATE_COOKIE",
        },
    )
    assert response.status_code == 200
    assert http.get("/PRIVATE_UNKNOWN").status_code == 404
    assert http.get("/boom").status_code == 500
    assert http.post("/private/PRIVATE_VALIDATION", json=[]).status_code == 422
    assert http.post("/auth/forgot-password", json={"email": "PRIVATE_EMAIL"}).status_code == 200
    finished = exporter.get_finished_spans()
    wire = json.dumps(
        [
            {"name": s.name, "attributes": dict(s.attributes), "events": [str(e) for e in s.events]}
            for s in finished
        ]
    )
    assert "PRIVATE_" not in wire
    assert "/private/{value}" in wire and "unmatched" in wire
    assert "/auth/forgot-password" in wire
    statuses = {span.attributes.get("status_code") for span in finished}
    assert {200, 404, 500, 422} <= statuses
    assert request_id_var.get() is None


@pytest.mark.parametrize("failure", ["start", "attributes", "exit"])
def test_sdk_failures_do_not_break_requests(monkeypatch, failure):
    class Span:
        def __enter__(self):
            if failure == "start":
                raise RuntimeError("SDK")

        def set_attributes(self, attributes):
            if failure == "attributes":
                raise RuntimeError("SDK")

        def __exit__(self, *args):
            if failure == "exit":
                raise RuntimeError("SDK")

    monkeypatch.setattr(observability, "_client", SimpleNamespace(span=lambda *a, **kw: Span()))
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)

    @app.get("/ok")
    def ok():
        return {"ok": True}

    assert TestClient(app).get("/ok").json() == {"ok": True}
    assert request_id_var.get() is None
