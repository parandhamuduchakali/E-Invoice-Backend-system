"""Production transport, ingress and browser response protections."""
import logging

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.config import Settings
from app.core import metrics
from app.exceptions import register_exception_handlers
from app.logging_config import request_id_var
from app.main import mount_frontend
from app.middleware import RequestBodyLimitMiddleware, RequestContextMiddleware


@pytest.mark.parametrize("options", [
    {"debug": True}, {"refresh_cookie_secure": False},
    {"email_backend": "smtp", "smtp_use_tls": False, "smtp_port": 587},
])
def test_non_development_rejects_unsafe_transport(options):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, environment="staging", secret_key="x" * 64, **options)


@pytest.mark.parametrize("options", [
    {"algorithm": "none"}, {"algorithm": "RS256"}, {"ocr_max_pages": 0},
    {"access_token_expire_minutes": -1}, {"allowed_origins": "https://good.example/path"},
    {"frontend_url": "https://user:pass@example.com"},
])
def test_invalid_security_configuration_is_rejected(options):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **options)


def ingress_app():
    app = FastAPI()
    app.add_middleware(RequestBodyLimitMiddleware, max_bytes=32)
    app.add_middleware(RequestContextMiddleware)
    @app.post("/api/echo")
    async def echo(request: Request):
        return {"bytes": len(await request.body())}
    return app


def test_content_length_is_rejected_before_body_is_read():
    response = TestClient(ingress_app()).post("/api/echo", content=b"x" * 33)
    assert response.status_code == 413
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["cache-control"] == "no-store"


async def test_chunked_body_cannot_bypass_limit():
    async def body():
        yield b"x" * 20
        yield b"x" * 20
    async with AsyncClient(transport=ASGITransport(app=ingress_app()), base_url="http://test") as client:
        response = await client.post("/api/echo", content=body())
    assert response.status_code == 413


def test_access_log_excludes_query_secrets_and_invalid_request_ids(caplog, monkeypatch):
    monkeypatch.setattr(metrics, "observe_request", lambda *a: (_ for _ in ()).throw(RuntimeError("metrics down")))
    with caplog.at_level(logging.INFO, logger="app.access"):
        response = TestClient(ingress_app()).post("/api/echo?token=PRIVATE_QUERY", content=b"ok", headers={"X-Request-ID": "bad\x1b-id"})
    assert response.status_code == 200
    assert response.headers["x-request-id"] != "bad\x1b-id"
    assert "PRIVATE_QUERY" not in caplog.text
    assert request_id_var.get() is None


def test_spa_does_not_serve_hidden_configuration_files(tmp_path):
    (tmp_path / "index.html").write_text("app")
    (tmp_path / ".env").write_text("PRIVATE_CONFIGURATION")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / ".env").write_text("PRIVATE_CONFIGURATION")
    app = FastAPI()
    mount_frontend(app, str(tmp_path))
    response = TestClient(app).get("/.env")
    assert response.status_code == 404
    assert "PRIVATE_CONFIGURATION" not in response.text
    assert TestClient(app).get("/assets/.env").status_code == 404


def test_validation_response_does_not_echo_rejected_credentials():
    from pydantic import BaseModel, Field
    class Credentials(BaseModel):
        password: str = Field(min_length=30)
    app = FastAPI()
    register_exception_handlers(app)
    @app.post("/validate")
    def validate(credentials: Credentials):
        return {"ok": True}
    response = TestClient(app).post("/validate", json={"password": "PRIVATE_PASSWORD"})
    assert response.status_code == 422
    assert "PRIVATE_PASSWORD" not in response.text
    assert response.json()["detail"][0]["loc"] == ["body", "password"]
