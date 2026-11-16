"""Exercise a real upload, extraction, indexing, preview and Q&A in a disposable DB.

    python -m scripts.verify_document_flow C:/path/document.png --pipeline ai --visual --model

Only the named file is processed. AI options send it to the configured Azure
services. Account, upload and SQL records exist only inside a temporary directory.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path


async def verify(args, temporary: str):
    from httpx import ASGITransport, AsyncClient
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from app.database import Base, get_db
    from app.main import app
    from app.services import audit_service, document_service

    engine = create_async_engine(
        "sqlite+aiosqlite:///" + Path(temporary, "verification.db").as_posix()
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    document_service.session_factory = sessions
    audit_service.session_factory = sessions

    async def db():
        async with sessions() as session:
            yield session
            await session.commit()

    app.dependency_overrides[get_db] = db
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test", timeout=300
    ) as client:
        response = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "flow@example.com",
                "full_name": "Flow verification",
                "password": "TemporaryCheck-72946-strong",
            },
        )
        assert response.status_code == 201, response.text
        response = await client.post(
            "/api/v1/auth/login",
            json={"email": "flow@example.com", "password": "TemporaryCheck-72946-strong"},
        )
        assert response.status_code == 200, response.text
        headers = {"Authorization": "Bearer " + response.json()["access_token"]}
        print("Uploading", args.file.name, "with pipeline", args.pipeline, flush=True)
        response = await client.post(
            "/api/v1/ocr/extract",
            headers=headers,
            params={"pipeline": args.pipeline},
            files={"file": (args.file.name, args.file.read_bytes(), "application/octet-stream")},
        )
        assert response.status_code == 200, response.text
        extraction = response.json()
        url = f"/api/v1/documents/{extraction['document_id']}"
        report = {
            "filename": args.file.name,
            "pages": extraction["page_count"],
            "engine": extraction["engine"],
            "full_text": extraction["full_text"],
            "classification": extraction["extracted_fields"]["classification"],
            "extraction_notes": extraction["extracted_fields"]["extraction_notes"],
            "ocr_pages": extraction["pages"],
            "extracted_fields": extraction["extracted_fields"],
        }
        if args.golden:
            from app.eval.metrics import format_report, score_document

            expected = json.loads(args.golden.read_text(encoding="utf-8"))["expected"]
            actual = dict(extraction["extracted_fields"])
            actual["line_item_count"] = len(actual["line_items"])
            scored = score_document(args.file.name, expected, actual)
            report["accuracy"] = {
                "macro_f1": scored.macro_f1,
                "exact_match_rate": scored.exact_match_rate,
                "scope": "Only the fields in this single golden document; not population accuracy.",
            }
            print(format_report(scored), flush=True)
        if args.visual:
            print("Building local CLIP index", flush=True)
            response = await client.post(url + "/index-visual", headers=headers)
            assert response.status_code == 200, response.text
            report["visual_index"] = response.json()
        response = await client.get(url + "/pages/1", headers=headers)
        assert response.status_code == 200 and response.content.startswith(
            b"\x89PNG"
        ), response.text[:100]
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "page-1.png").write_bytes(response.content)
        print("Asking document question", flush=True)
        response = await client.post(
            url + "/ask",
            headers=headers,
            json={"question": args.question, "mode": "auto", "use_model": args.model},
        )
        assert response.status_code == 200, response.text
        report["qa"] = response.json()
        (args.output / "report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            json.dumps(
                {"pages": report["pages"], "engine": report["engine"], "qa": report["qa"]},
                indent=2,
                ensure_ascii=True,
            )
        )
    app.dependency_overrides.clear()
    await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--pipeline", choices=["ai", "rules"], default="rules")
    parser.add_argument("--visual", action="store_true")
    parser.add_argument("--model", action="store_true")
    parser.add_argument("--golden", type=Path)
    parser.add_argument(
        "--question",
        default="Describe the data flow in this diagram, including its three retrieval branches and final output.",
    )
    parser.add_argument("--output", type=Path, default=Path(".qa-verification"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="einvoice-flow-") as temporary:
        os.environ["UPLOAD_DIR"] = str(Path(temporary, "uploads"))
        os.environ["DEBUG"] = "false"
        os.environ["LOG_LEVEL"] = "WARNING"
        os.environ["LOG_FILE"] = ""
        asyncio.run(verify(args, temporary))
