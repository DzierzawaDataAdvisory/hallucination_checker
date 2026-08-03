"""Tests for the Markdown report renderer and the /report/{id}/download route."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from graph.state import Reference, VerificationResult
from services.report_markdown import render_markdown_report


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _result(
    status: str,
    *,
    title: str = "Some Paper",
    authors: list[str] | None = None,
    year: int | None = 2021,
    doi: str | None = None,
    url: str | None = None,
    workflow_used: str = "doi",
    confidence: float = 1.0,
    reasoning: str = "ok",
    raw_text: str | None = None,
    discrepancies: list[str] | None = None,
    trace: list[str] | None = None,
    found_metadata: dict | None = None,
) -> VerificationResult:
    return VerificationResult(
        reference=Reference(
            raw_text=raw_text or f"{(authors or ['Anon'])[0]} ({year}). {title}.",
            title=title,
            authors=authors or [],
            year=year,
            doi=doi,
            url=url,
        ),
        status=status,
        confidence=confidence,
        workflow_used=workflow_used,
        found_metadata=found_metadata,
        discrepancies=discrepancies or [],
        reasoning=reasoning,
        trace=trace or [],
    )


# ---------------------------------------------------------------------------
# render_markdown_report — pure rendering
# ---------------------------------------------------------------------------

def test_renders_summary_header():
    md = render_markdown_report(
        summary={"total": 5, "verified": 3, "mismatch": 1, "not_found": 1, "skipped": 0},
        results=[],
    )
    assert "# Verifikationsbericht" in md
    assert "**Geprüft:** 5 Quellen" in md
    assert "✓ Verifiziert: 3" in md
    assert "⚠ Abweichungen: 1" in md
    assert "✗ Nicht gefunden: 1" in md
    assert "– Übersprungen: 0" in md


def test_renders_empty_state_without_crashing():
    md = render_markdown_report()
    assert "# Verifikationsbericht" in md
    assert "**Geprüft:** 0 Quellen" in md


def test_renders_run_config_when_present():
    md = render_markdown_report(
        summary={"total": 0},
        run_config={
            "llm_model": "gemma4:e4b",
            "llm_base_url": "http://localhost:11434/v1",
            "llm_temperature": 0.0,
            "fuzzy_match_threshold": 0.75,
            "max_api_retries": 3,
            "llm_json_max_retries": 2,
        },
    )
    assert "## Lauf-Konfiguration" in md
    assert "gemma4:e4b" in md
    assert "http://localhost:11434/v1" in md
    assert "0.75" in md


def test_omits_run_config_section_when_missing():
    md = render_markdown_report(summary={"total": 0})
    assert "## Lauf-Konfiguration" not in md


def test_renders_errors_section():
    md = render_markdown_report(
        summary={"total": 0},
        errors=["CrossRef HTTP 503", "URL timeout: example.com"],
    )
    assert "## Warnungen" in md
    assert "CrossRef HTTP 503" in md
    assert "URL timeout: example.com" in md


def test_omits_errors_section_when_empty():
    md = render_markdown_report(summary={"total": 0}, errors=[])
    assert "## Warnungen" not in md


def test_renders_result_with_all_fields():
    r = _result(
        "verified",
        title="Attention Is All You Need",
        authors=["Vaswani, A.", "Shazeer, N."],
        year=2017,
        doi="10.5555/transformer",
        url="https://example.com/paper",
        workflow_used="title_search",
        confidence=0.92,
        reasoning="Titel und Jahr stimmen.",
        raw_text="Vaswani et al. (2017). Attention Is All You Need.",
        trace=["Suche gestartet", "Treffer ausgewählt"],
        found_metadata={"title": "Attention Is All You Need", "year": 2017},
    )
    md = render_markdown_report(
        summary={"total": 1, "verified": 1, "mismatch": 0, "not_found": 0, "skipped": 0},
        results=[r],
    )
    # Heading
    assert "### 1. ✓ Attention Is All You Need" in md
    # Status + workflow
    assert "**Status:** verified" in md
    assert "title_search" in md
    # Authors joined with semicolons
    assert "Vaswani, A.; Shazeer, N." in md
    # Year, DOI, URL formatted
    assert "**Jahr:** 2017" in md
    assert "10.5555/transformer" in md
    assert "<https://example.com/paper>" in md
    # Reasoning + raw text as blockquote
    assert "**Begründung:** Titel und Jahr stimmen." in md
    assert "> Vaswani et al. (2017). Attention Is All You Need." in md
    # Trace as ordered list
    assert "1. Suche gestartet" in md
    assert "2. Treffer ausgewählt" in md
    # Metadata in collapsed json block
    assert "<details>" in md
    assert '"title": "Attention Is All You Need"' in md


def test_status_symbols_match_each_status():
    results = [
        _result("verified",  title="A"),
        _result("mismatch",  title="B"),
        _result("not_found", title="C"),
        _result("skipped",   title="D"),
    ]
    md = render_markdown_report(summary={"total": 4}, results=results)
    assert "### 1. ✓ A" in md
    assert "### 2. ⚠ B" in md
    assert "### 3. ✗ C" in md
    assert "### 4. – D" in md


def test_renders_discrepancies_as_list():
    r = _result(
        "mismatch",
        title="Paper",
        discrepancies=["Jahr unterschiedlich: 2019 vs. 2021", "Autor weicht ab"],
    )
    md = render_markdown_report(summary={"total": 1}, results=[r])
    assert "**Abweichungen:**" in md
    assert "- Jahr unterschiedlich: 2019 vs. 2021" in md
    assert "- Autor weicht ab" in md


def test_long_raw_text_is_used_as_heading_when_no_title():
    r = _result("skipped", title=None, raw_text="A" * 200)
    md = render_markdown_report(summary={"total": 1}, results=[r])
    # The heading falls back to a truncated raw_text with ellipsis
    heading_line = next(l for l in md.splitlines() if l.startswith("### 1."))
    assert "…" in heading_line
    assert len(heading_line) < 200


def test_authors_section_omitted_when_empty():
    r = _result("verified", title="Foo", authors=[], year=2020)
    md = render_markdown_report(summary={"total": 1}, results=[r])
    assert "**Autoren:**" not in md
    assert "**Jahr:** 2020" in md


# ---------------------------------------------------------------------------
# /report/{job_id}/download — route function called directly
# ---------------------------------------------------------------------------

def _finished_job() -> dict:
    return {
        "status": "done",
        "result": {
            "summary": {"total": 1, "verified": 1, "mismatch": 0, "not_found": 0, "skipped": 0},
            "results": [_result("verified", title="Sample", authors=["Doe, J."])],
            "errors": [],
            "run_config": {
                "llm_model": "gemma4:e4b",
                "llm_base_url": "http://localhost:11434/v1",
                "llm_temperature": 0.0,
                "fuzzy_match_threshold": 0.75,
                "max_api_retries": 3,
                "llm_json_max_retries": 2,
            },
        },
    }


async def test_download_route_returns_markdown_with_attachment_headers():
    from main import report_download

    request = MagicMock()
    request.app.state.jobs = {"abcdef1234": _finished_job()}
    resp = await report_download(request, "abcdef1234")

    assert resp.status_code == 200
    assert "text/markdown" in resp.media_type
    cd = resp.headers["content-disposition"]
    assert "attachment" in cd
    # filename uses the first 8 chars of the job id
    assert 'filename="referenzbericht-abcdef12.md"' in cd
    body = resp.body.decode("utf-8")
    assert "# Verifikationsbericht" in body
    assert "Sample" in body


async def test_download_route_404_for_unknown_job():
    from main import report_download

    request = MagicMock()
    request.app.state.jobs = {}
    with pytest.raises(HTTPException) as exc:
        await report_download(request, "missing")
    assert exc.value.status_code == 404


async def test_download_route_425_for_unfinished_job():
    from main import report_download

    request = MagicMock()
    request.app.state.jobs = {"running1": {"status": "running", "result": None}}
    with pytest.raises(HTTPException) as exc:
        await report_download(request, "running1")
    assert exc.value.status_code == 425


def test_report_lists_the_phase_timings():
    """Wall clock and cumulative time must both appear: under the fan-out the
    phases add up to more than the run took, and one number alone misleads."""
    body = render_markdown_report(
        summary={"total": 1, "verified": 1, "mismatch": 0,
                 "not_found": 0, "skipped": 0},
        results=[],
        timings={
            "wall_seconds": 120.0,
            "cumulative_seconds": 400.0,
            "phases": {
                "llm:pick": {"count": 46, "seconds": 300.0, "max_seconds": 30.0},
                "gate:pick": {"count": 67, "seconds": 0.0, "max_seconds": 0.0},
            },
        },
    )
    assert "llm:pick" in body
    assert "46" in body
    assert "120" in body and "400" in body


def test_report_omits_the_timing_section_when_nothing_was_measured():
    body = render_markdown_report(
        summary={"total": 0, "verified": 0, "mismatch": 0,
                 "not_found": 0, "skipped": 0},
        results=[],
    )
    assert "Laufzeit" not in body
