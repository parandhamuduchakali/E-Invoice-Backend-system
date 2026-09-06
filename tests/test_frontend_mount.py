"""Tests for serving the built frontend (SPA) from the API."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.main import mount_frontend


@pytest.fixture()
def dist(tmp_path: Path) -> Path:
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<!doctype html><title>E-Invoice</title><div id=root></div>", encoding="utf-8")
    (tmp_path / "assets" / "app.js").write_text("console.log('hi')", encoding="utf-8")
    (tmp_path / "favicon.svg").write_text("<svg/>", encoding="utf-8")
    return tmp_path


def _app_with_frontend(dist: Path) -> TestClient:
    app = FastAPI()

    @app.get("/api/v1/ping")
    async def ping() -> dict[str, str]:
        return {"pong": "ok"}

    assert mount_frontend(app, str(dist)) is True
    return TestClient(app)


def test_serves_index_assets_and_history_fallback(dist: Path) -> None:
    client = _app_with_frontend(dist)

    assert client.get("/").status_code == 200
    assert "E-Invoice" in client.get("/").text
    # Client-side route → SPA shell, not 404.
    deep = client.get("/invoices/42")
    assert deep.status_code == 200 and "id=root" in deep.text
    # Real files are served as themselves.
    assert client.get("/assets/app.js").text == "console.log('hi')"
    assert client.get("/favicon.svg").text == "<svg/>"
    # API keeps priority over the catch-all.
    assert client.get("/api/v1/ping").json() == {"pong": "ok"}


def test_missing_dist_is_ignored(tmp_path: Path) -> None:
    app = FastAPI()
    assert mount_frontend(app, "") is False
    assert mount_frontend(app, str(tmp_path / "nope")) is False
    assert TestClient(app).get("/").status_code == 404


def test_path_traversal_falls_back_to_index(dist: Path) -> None:
    client = _app_with_frontend(dist)
    response = client.get("/../../etc/passwd")
    assert response.status_code == 200
    assert "id=root" in response.text
