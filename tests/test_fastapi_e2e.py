"""End-to-end FastAPI tests with lifespan, real ASGI transport, mocked LLM + APIs.

Corresponds to docs/E2E_TESTS.md case #6: upload → poll → report.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from docx import Document

import config
import graph.workflows as workflows


# ---------------------------------------------------------------------------
# Fixtures: thesis docx + a lifespan-managed httpx client
# ---------------------------------------------------------------------------

def _make_synthetic_thesis(path: Path) -> str:
    doc = Document()
    doc.add_heading("Einleitung", level=1)
    doc.add_paragraph("Fließtext.")
    doc.add_heading("Literaturverzeichnis", level=1)
    doc.add_paragraph("Doe, J. (2020). DOI Paper. doi:10.1/foo")
    doc.save(str(path))
    return str(path)


@pytest.fixture
def thesis_docx(tmp_path):
    return _make_synthetic_thesis(tmp_path / "thesis.docx")


@pytest.fixture
async def fastapi_client(monkeypatch, tmp_path, fake_llm):
    """Boot the FastAPI app's lifespan against tmp paths, wire mocks for the
    LLM and external services, and hand back an httpx client over ASGI."""
    # Steer the lifespan at temp dirs (must happen BEFORE lifespan_context runs).
    monkeypatch.setattr(config, "CHECKPOINT_DB_PATH", str(tmp_path / "ck.db"))
    monkeypatch.setattr(config, "UPLOAD_DIR", str(tmp_path / "uploads"))

    # Queue LLM responses: extract + classify for one DOI ref.
    extracted = [{
        "raw_text": "Doe, J. (2020). DOI Paper. doi:10.1/foo",
        "authors": ["Doe, J."],
        "title": "DOI Paper",
        "year": 2020,
        "doi": "10.1/foo",
        "url": None, "journal": None, "volume": None, "pages": None,
        "publisher": None, "isbn": None, "ref_type": "article",
    }]
    fake_llm(
        json.dumps(extracted),
        json.dumps({"status": "verified", "final_confidence": 0.95, "reasoning": "ok"}),
    )

    async def fake_crossref(doi):
        return {
            "DOI": doi,
            "title": ["DOI Paper"],
            "issued": {"date-parts": [[2020]]},
            "author": [{"family": "Doe", "given": "Jane"}],
        }

    monkeypatch.setattr(workflows, "fetch_crossref_metadata", fake_crossref)

    # Import the FastAPI app lazily so the env patches above are visible
    # when its lifespan runs (the app object itself is module-level, but
    # all config lookups happen inside the lifespan body).
    from main import app

    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            yield client


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _wait_for_done(client: httpx.AsyncClient, job_id: str, timeout: float = 5.0):
    """Poll the fragment endpoint until it sets HX-Redirect (job done) or the
    timeout elapses. Returns the final fragment response."""
    deadline = asyncio.get_event_loop().time() + timeout
    while True:
        resp = await client.get(f"/status/{job_id}/fragment")
        if resp.headers.get("HX-Redirect"):
            return resp
        if asyncio.get_event_loop().time() > deadline:
            pytest.fail(
                f"job {job_id} did not finish within {timeout}s — "
                f"last status: {resp.status_code}, body[:200]={resp.text[:200]!r}"
            )
        await asyncio.sleep(0.05)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

async def test_full_upload_poll_report_flow(fastapi_client, thesis_docx):
    """The complete happy path through every route."""
    with open(thesis_docx, "rb") as f:
        upload = await fastapi_client.post(
            "/verify",
            files={"file": (
                "thesis.docx",
                f.read(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )},
        )

    # 1. /verify returns 303 → /status/{id}
    assert upload.status_code == 303
    location = upload.headers["location"]
    assert location.startswith("/status/")
    job_id = location.split("/")[-1]

    # 2. /status/{id}/fragment while running returns 200 with the progress HTML
    early = await fastapi_client.get(f"/status/{job_id}/fragment")
    assert early.status_code == 200
    # While running: no HX-Redirect header yet
    # (it may or may not have finished by now — both are valid; we just poll on)

    # 3. Poll until done, then assert HX-Redirect header
    done_resp = await _wait_for_done(fastapi_client, job_id)
    assert done_resp.headers["HX-Redirect"] == f"/report/{job_id}"
    assert done_resp.text == ""

    # 4. /report/{id} returns 200 with the summary and the single row
    report = await fastapi_client.get(f"/report/{job_id}")
    assert report.status_code == 200
    body = report.text
    assert "Verifikationsbericht" in body
    assert "DOI Paper" in body
    # run_config header should be rendered (model/threshold)
    assert "LLM-Modell" in body
    # Summary should show 1 verified
    assert "verifiziert" in body.lower() or "Verifiziert" in body


async def test_verify_rejects_unsupported_extension(fastapi_client):
    """The file-extension guard returns 400 + the index template for formats
    other than .docx/.pdf."""
    resp = await fastapi_client.post(
        "/verify",
        files={"file": ("essay.txt", b"plain text bibliography", "text/plain")},
    )
    assert resp.status_code == 400
    assert "Bitte eine .docx" in resp.text


async def test_report_for_unfinished_job_returns_425(fastapi_client, monkeypatch):
    """/report/{id} while status == running must return 425, not 200 with junk."""
    # Drive the lifespan by issuing one request first, then plant a fake job.
    await fastapi_client.get("/")
    from main import app
    app.state.jobs["pending-id"] = {
        "status": "running",
        "progress": {"current": 0, "total": None},
        "current_ref": None,
        "phase": "",
        "phase_node": None,
        "result": None,
        "error": None,
        "created_at": 0.0,
        "finished_at": None,
    }
    resp = await fastapi_client.get("/report/pending-id")
    assert resp.status_code == 425
