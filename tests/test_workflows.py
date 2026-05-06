"""Tests for the DOI and URL workflows with mocked external clients."""
from __future__ import annotations

import pytest

from graph.state import Reference
import graph.workflows as workflows
from services.external_apis import ExternalAPIError
from services.url_fetcher import URLFetchError


def _state(ref: Reference) -> dict:
    return {"raw_references": [ref], "current_index": 0}


async def test_doi_workflow_success(monkeypatch):
    captured = {}

    async def fake_fetch(doi):
        captured["doi"] = doi
        return {
            "DOI": doi,
            "title": ["A Title"],
            "issued": {"date-parts": [[2020]]},
            "author": [{"family": "Doe", "given": "Jane"}],
        }

    monkeypatch.setattr(workflows, "fetch_crossref_metadata", fake_fetch)

    ref = Reference(raw_text="Doe (2020). A Title.", doi="10.1/foo", year=2020)
    out = await workflows.doi_workflow(_state(ref))

    assert captured["doi"] == "10.1/foo"
    pending = out["pending"]
    assert pending.workflow == "doi"
    assert pending.found_metadata is not None
    assert pending.found_metadata["title"] == "A Title"
    assert pending.discrepancies == []
    assert pending.confidence == 1.0


async def test_doi_workflow_year_discrepancy(monkeypatch):
    async def fake_fetch(doi):
        return {
            "DOI": doi,
            "title": ["A Title"],
            "issued": {"date-parts": [[2019]]},
        }

    monkeypatch.setattr(workflows, "fetch_crossref_metadata", fake_fetch)
    ref = Reference(raw_text="...", doi="10.1/foo", year=2021)
    out = await workflows.doi_workflow(_state(ref))

    discrepancies = out["pending"].discrepancies
    assert any("Jahr" in d for d in discrepancies)
    assert any("2021" in d and "2019" in d for d in discrepancies)


async def test_doi_workflow_not_found(monkeypatch):
    async def fake_fetch(doi):
        return None  # 404 from CrossRef

    monkeypatch.setattr(workflows, "fetch_crossref_metadata", fake_fetch)
    ref = Reference(raw_text="...", doi="10.1/missing")
    out = await workflows.doi_workflow(_state(ref))

    pending = out["pending"]
    assert pending.found_metadata is None
    assert pending.confidence == 0.0
    assert any("nicht auffindbar" in d for d in pending.discrepancies)


async def test_doi_workflow_api_error_records_error(monkeypatch):
    async def fake_fetch(doi):
        raise ExternalAPIError("CrossRef HTTP 503")

    monkeypatch.setattr(workflows, "fetch_crossref_metadata", fake_fetch)
    ref = Reference(raw_text="...", doi="10.1/x")
    out = await workflows.doi_workflow(_state(ref))

    pending = out["pending"]
    assert pending.found_metadata is None
    assert pending.confidence == 0.0
    assert "errors" in out
    assert any("CrossRef HTTP 503" in e for e in out["errors"])


async def test_doi_workflow_strips_whitespace_around_doi(monkeypatch):
    """Citations sometimes contain '  10.1/foo  ' with stray whitespace."""
    seen = {}

    async def fake_fetch(doi):
        seen["doi"] = doi
        return None

    monkeypatch.setattr(workflows, "fetch_crossref_metadata", fake_fetch)
    ref = Reference(raw_text="...", doi="  10.1/foo  ")
    await workflows.doi_workflow(_state(ref))
    assert seen["doi"] == "10.1/foo"


# ---------------------------------------------------------------------------
# URL workflow
# ---------------------------------------------------------------------------

async def test_url_workflow_success(monkeypatch):
    captured = {}

    async def fake_fetch(url):
        captured["url"] = url
        return {
            "title": "Eine Studie",
            "authors": ["Müller, Anna"],
            "year": 2021,
            "publisher": "Springer",
            "container_title": "Journal X",
            "doi": None,
            "url": url,
            "type": "ScholarlyArticle",
            "_source": "url_workflow",
        }

    monkeypatch.setattr(workflows, "fetch_url_metadata", fake_fetch)
    ref = Reference(raw_text="...", url="https://example.com/article", year=2021)
    out = await workflows.url_workflow(_state(ref))

    assert captured["url"] == "https://example.com/article"
    pending = out["pending"]
    assert pending.workflow == "url"
    assert pending.found_metadata is not None
    assert pending.found_metadata["title"] == "Eine Studie"
    assert pending.discrepancies == []
    assert pending.confidence == 1.0


async def test_url_workflow_year_discrepancy(monkeypatch):
    async def fake_fetch(url):
        return {
            "title": "x", "authors": [], "year": 2018,
            "publisher": None, "container_title": None,
            "doi": None, "url": url, "type": None,
        }

    monkeypatch.setattr(workflows, "fetch_url_metadata", fake_fetch)
    ref = Reference(raw_text="...", url="https://example.com/", year=2021)
    out = await workflows.url_workflow(_state(ref))

    assert any("Jahr" in d for d in out["pending"].discrepancies)


async def test_url_workflow_404(monkeypatch):
    async def fake_fetch(url):
        return None  # 4xx

    monkeypatch.setattr(workflows, "fetch_url_metadata", fake_fetch)
    ref = Reference(raw_text="...", url="https://example.com/missing")
    out = await workflows.url_workflow(_state(ref))

    pending = out["pending"]
    assert pending.found_metadata is None
    assert pending.confidence == 0.0
    assert any("kein abrufbares Dokument" in d for d in pending.discrepancies)


async def test_url_workflow_fetch_error_records_error(monkeypatch):
    async def fake_fetch(url):
        raise URLFetchError("Connection timed out")

    monkeypatch.setattr(workflows, "fetch_url_metadata", fake_fetch)
    ref = Reference(raw_text="...", url="https://timeout.example.com/")
    out = await workflows.url_workflow(_state(ref))

    pending = out["pending"]
    assert pending.found_metadata is None
    assert pending.confidence == 0.0
    assert "errors" in out
    assert any("Connection timed out" in e for e in out["errors"])
    assert any("nicht erreichbar" in d for d in pending.discrepancies)


# ---------------------------------------------------------------------------
# Title-search workflow
# ---------------------------------------------------------------------------

def _stub_candidates() -> list[dict]:
    return [
        {
            "title": "Eine Studie über Etwas",
            "authors": ["Müller, A."],
            "year": 2021,
            "doi": "10.1/foo",
            "container_title": "Journal X",
            "publisher": None,
            "url": "https://example.com/1",
            "type": None,
            "_source": "semantic_scholar",
        },
        {
            "title": "Different Paper",
            "authors": ["Other, B."],
            "year": 2018,
            "doi": None,
            "container_title": "Other Journal",
            "publisher": None,
            "url": "https://example.com/2",
            "type": None,
            "_source": "openalex",
        },
    ]


async def test_title_search_picks_best_candidate(monkeypatch):
    async def fake_gather(title, ref_type):
        return _stub_candidates()

    async def fake_pick(ref, candidates):
        return workflows._PickResult(
            best_match_index=0, confidence=0.92,
            discrepancies=[], reasoning="passt",
        )

    monkeypatch.setattr(workflows, "gather_title_candidates", fake_gather)
    monkeypatch.setattr(workflows, "_pick_best_candidate", fake_pick)

    ref = Reference(raw_text="...", title="Eine Studie über Etwas", year=2021)
    out = await workflows.title_search_workflow(_state(ref))

    pending = out["pending"]
    assert pending.workflow == "title_search"
    assert pending.found_metadata is not None
    assert pending.found_metadata["title"] == "Eine Studie über Etwas"
    assert pending.confidence == 0.92


async def test_title_search_rejects_below_threshold(monkeypatch):
    """When the LLM's confidence is below FUZZY_MATCH_THRESHOLD, the workflow
    drops the match (found_metadata=None) so classify_result emits not_found."""
    async def fake_gather(title, ref_type):
        return _stub_candidates()

    async def fake_pick(ref, candidates):
        return workflows._PickResult(
            best_match_index=1, confidence=0.4,  # below 0.75 default
            discrepancies=["Autoren weichen ab"],
            reasoning="unsicher",
        )

    monkeypatch.setattr(workflows, "gather_title_candidates", fake_gather)
    monkeypatch.setattr(workflows, "_pick_best_candidate", fake_pick)

    ref = Reference(raw_text="...", title="Foo", year=2021)
    out = await workflows.title_search_workflow(_state(ref))

    assert out["pending"].found_metadata is None
    assert out["pending"].confidence == 0.4
    assert any("Konfidenz" in d for d in out["pending"].discrepancies)
    assert any("Autoren weichen" in d for d in out["pending"].discrepancies)


async def test_title_search_no_candidates(monkeypatch):
    async def fake_gather(title, ref_type):
        return []

    monkeypatch.setattr(workflows, "gather_title_candidates", fake_gather)

    ref = Reference(raw_text="...", title="Obscure Paper", year=2021)
    out = await workflows.title_search_workflow(_state(ref))
    assert out["pending"].found_metadata is None
    assert out["pending"].confidence == 0.0
    assert any("Keine Treffer" in d for d in out["pending"].discrepancies)


async def test_title_search_no_title():
    """Defensive guard: if route_decision somehow lets a title-less ref reach
    the workflow, fail soft instead of querying APIs with empty strings."""
    ref = Reference(raw_text="...", year=2021)
    out = await workflows.title_search_workflow(_state(ref))
    assert out["pending"].found_metadata is None
    assert any("Kein Titel" in d for d in out["pending"].discrepancies)


async def test_title_search_handles_invalid_index_from_llm(monkeypatch):
    """Guard: LLM returns an out-of-bounds index → treat as no match."""
    async def fake_gather(title, ref_type):
        return _stub_candidates()

    async def fake_pick(ref, candidates):
        return workflows._PickResult(
            best_match_index=99, confidence=0.95,
            discrepancies=[], reasoning="...",
        )

    monkeypatch.setattr(workflows, "gather_title_candidates", fake_gather)
    monkeypatch.setattr(workflows, "_pick_best_candidate", fake_pick)

    ref = Reference(raw_text="...", title="Foo")
    out = await workflows.title_search_workflow(_state(ref))
    assert out["pending"].found_metadata is None


async def test_title_search_handles_llm_pick_failure(monkeypatch):
    from graph.llm import LLMJSONError

    async def fake_gather(title, ref_type):
        return _stub_candidates()

    async def fake_pick(ref, candidates):
        raise LLMJSONError("kein valides JSON")

    monkeypatch.setattr(workflows, "gather_title_candidates", fake_gather)
    monkeypatch.setattr(workflows, "_pick_best_candidate", fake_pick)

    ref = Reference(raw_text="...", title="Foo")
    out = await workflows.title_search_workflow(_state(ref))
    assert out["pending"].found_metadata is None
    assert "errors" in out
    assert any("kein valides JSON" in e for e in out["errors"])
