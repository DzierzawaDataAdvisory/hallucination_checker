"""Tests for the DOI and URL workflows with mocked external clients."""
from __future__ import annotations

import pytest

import config
from graph.state import Reference
import graph.workflows as workflows
import services.timing as timing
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
    # This fixture's title matches candidate 0 exactly, so the deterministic
    # gate would settle it without ever reaching the model. Switch the gate
    # off — this test is about the LLM path.
    monkeypatch.setattr(config, "DETERMINISTIC_PICK", False)

    async def fake_gather(title, ref_type):
        return _stub_candidates()

    async def fake_pick(ref, candidates):
        return workflows._PickResult(
            best_match_index=0, confidence=0.92,
            discrepancies=[], reasoning="passt",
        )

    async def no_enrich(doi):  # picked candidate has a DOI → keep lookup hermetic
        return None

    monkeypatch.setattr(workflows, "gather_title_candidates", fake_gather)
    monkeypatch.setattr(workflows, "_pick_best_candidate", fake_pick)
    monkeypatch.setattr(workflows, "fetch_crossref_metadata", no_enrich)

    ref = Reference(raw_text="...", title="Eine Studie über Etwas", year=2021)
    out = await workflows.title_search_workflow(_state(ref))

    pending = out["pending"]
    assert pending.workflow == "title_search"
    assert pending.found_metadata is not None
    assert pending.found_metadata["title"] == "Eine Studie über Etwas"
    assert pending.confidence == 0.92


# ---------------------------------------------------------------------------
# CrossRef DOI-lookup enrichment of the chosen candidate (_enrich_from_crossref)
# ---------------------------------------------------------------------------

async def test_pick_prompt_carries_apa7_name_rule(monkeypatch):
    """The candidate-picker prompt must tell the LLM not to treat an APA7
    initial vs. spelled-out given name as a discrepancy."""
    seen = {}

    async def capture_llm(system, user, schema, max_retries=None, label="unlabelled"):
        seen["user"] = user
        return schema(best_match_index=0, confidence=0.9,
                      discrepancies=[], reasoning="ok")

    monkeypatch.setattr(workflows, "llm_json_call", capture_llm)

    ref = Reference(raw_text="...", title="Foo", authors=["Müller, A."])
    await workflows._pick_best_candidate(ref, _stub_candidates())

    prompt = seen["user"]
    assert "APA7" in prompt
    assert "DIESELBE Person" in prompt


async def test_enrich_overlays_authoritative_fields(monkeypatch):
    """A thin S2 pick with a DOI is upgraded with CrossRef's fuller record,
    while its _source, url and _alternates are preserved."""
    calls = []

    async def fake_meta(doi):
        calls.append(doi)
        return {
            "title": ["Eine Studie über Etwas"],
            "container-title": ["Journal X (Full Name)"],
            "publisher": "Publisher of Record",
            "issued": {"date-parts": [[2021, 3]]},
            "author": [{"family": "Müller", "given": "Anna"}],
            "DOI": "10.1/foo",
            "volume": "12",
            "page": "1-30",
        }

    monkeypatch.setattr(workflows, "fetch_crossref_metadata", fake_meta)

    best = {
        "title": "Eine Studie über Etwas", "authors": ["Müller, A."],
        "year": 2021, "doi": "10.1/foo", "container_title": "J. X",
        "publisher": None, "url": "https://example.com/1", "type": None,
        "_source": "semantic_scholar", "_alternates": [{"index": 1}],
    }
    trace: list[str] = []
    out = await workflows._enrich_from_crossref(best, 0, trace)

    assert calls == ["10.1/foo"]
    assert out["container_title"] == "Journal X (Full Name)"  # abbrev → full
    assert out["publisher"] == "Publisher of Record"          # None → filled
    assert out["authors"] == ["Müller, Anna"]                  # authoritative
    assert out["_source"] == "semantic_scholar"               # tag preserved
    assert out["url"] == "https://example.com/1"              # kept (CrossRef has none)
    assert out["_alternates"] == [{"index": 1}]               # kept
    assert any("angereichert" in t for t in trace)


async def test_enrich_skips_crossref_source(monkeypatch):
    async def fail(doi):  # must not be called
        raise AssertionError("crossref pick should not be re-fetched")

    monkeypatch.setattr(workflows, "fetch_crossref_metadata", fail)
    best = {"doi": "10.1/foo", "_source": "crossref"}
    out = await workflows._enrich_from_crossref(best, 0, [])
    assert out is best


async def test_enrich_skips_without_resolvable_doi(monkeypatch):
    async def fail(doi):
        raise AssertionError("no DOI to look up")

    monkeypatch.setattr(workflows, "fetch_crossref_metadata", fail)
    best = {"doi": None, "_source": "arxiv"}
    out = await workflows._enrich_from_crossref(best, 0, [])
    assert out is best


async def test_enrich_survives_lookup_failure(monkeypatch):
    async def boom(doi):
        raise workflows.ExternalAPIError("CrossRef down")

    monkeypatch.setattr(workflows, "fetch_crossref_metadata", boom)
    best = {"doi": "10.1/foo", "_source": "openalex", "title": "keep me"}
    trace: list[str] = []
    out = await workflows._enrich_from_crossref(best, 0, trace)
    assert out is best
    assert any("fehlgeschlagen" in t for t in trace)


async def test_enrich_notes_unresolvable_doi(monkeypatch):
    async def not_found(doi):
        return None

    monkeypatch.setattr(workflows, "fetch_crossref_metadata", not_found)
    best = {"doi": "10.1/foo", "_source": "openalex", "title": "keep me"}
    trace: list[str] = []
    out = await workflows._enrich_from_crossref(best, 0, trace)
    assert out is best
    assert any("nicht auflösbar" in t for t in trace)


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


# ---------------------------------------------------------------------------
# Deterministic pick gate — skips the LLM when one candidate clearly matches
# ---------------------------------------------------------------------------

def _no_llm_pick(called: list):
    async def fake_pick(ref, candidates):
        called.append(True)
        return workflows._PickResult(
            best_match_index=0, confidence=0.9, discrepancies=[], reasoning="x",
        )
    return fake_pick


async def no_enrich(doi):  # keep the CrossRef lookup out of these tests
    return None


async def test_title_search_picks_deterministically_without_llm(monkeypatch):
    """One candidate matches the title exactly, the runner-up is far behind —
    nothing for the LLM to decide. Replayed against 126 real references this
    settled 67 of 113 picks and never chose a different work than the model."""
    called: list = []

    async def fake_gather(title, ref_type):
        return _stub_candidates()

    monkeypatch.setattr(workflows, "gather_title_candidates", fake_gather)
    monkeypatch.setattr(workflows, "_pick_best_candidate", _no_llm_pick(called))
    monkeypatch.setattr(workflows, "fetch_crossref_metadata", no_enrich)

    ref = Reference(raw_text="...", title="Eine Studie über Etwas", year=2021)
    out = await workflows.title_search_workflow(_state(ref))

    assert not called, "LLM picker was called despite an unambiguous match"
    assert out["pending"].found_metadata["title"] == "Eine Studie über Etwas"
    assert out["pending"].confidence == 1.0
    assert any("Deterministisch" in t for t in out["pending"].trace)


async def test_title_search_falls_back_to_llm_when_candidates_are_close(monkeypatch):
    """Two near-identical candidates are exactly what the LLM picker is for."""
    called: list = []

    async def fake_gather(title, ref_type):
        return [
            {"title": "Anomaly detection with convolutional neural networks",
             "authors": [], "year": 2019, "doi": None, "_source": "crossref"},
            {"title": "Anomaly detection with convolutional neural network",
             "authors": [], "year": 2019, "doi": None, "_source": "openalex"},
        ]

    monkeypatch.setattr(workflows, "gather_title_candidates", fake_gather)
    monkeypatch.setattr(workflows, "_pick_best_candidate", _no_llm_pick(called))
    monkeypatch.setattr(workflows, "fetch_crossref_metadata", no_enrich)

    ref = Reference(
        raw_text="...",
        title="Anomaly detection with convolutional neural networks",
    )
    out = await workflows.title_search_workflow(_state(ref))

    assert called, "ambiguous candidates must go to the LLM picker"
    assert out["pending"].confidence == 0.9


async def test_title_search_dedupes_before_the_gate(monkeypatch):
    """CrossRef returns the same work more than once. Undeduped, the duplicate
    ties the margin and forces an LLM call to choose between two identical
    records."""
    called: list = []

    async def fake_gather(title, ref_type):
        dup = {"title": "Eine Studie über Etwas", "authors": ["Müller, A."],
               "year": 2021, "doi": "10.1/foo", "_source": "crossref"}
        return [dict(dup), dict(dup, _source="openalex")]

    monkeypatch.setattr(workflows, "gather_title_candidates", fake_gather)
    monkeypatch.setattr(workflows, "_pick_best_candidate", _no_llm_pick(called))
    monkeypatch.setattr(workflows, "fetch_crossref_metadata", no_enrich)

    ref = Reference(raw_text="...", title="Eine Studie über Etwas", year=2021)
    out = await workflows.title_search_workflow(_state(ref))

    assert not called
    assert out["pending"].found_metadata["_alternates"] == []


async def test_deterministic_pick_can_be_switched_off(monkeypatch):
    called: list = []

    async def fake_gather(title, ref_type):
        return _stub_candidates()

    monkeypatch.setattr(config, "DETERMINISTIC_PICK", False)
    monkeypatch.setattr(workflows, "gather_title_candidates", fake_gather)
    monkeypatch.setattr(workflows, "_pick_best_candidate", _no_llm_pick(called))
    monkeypatch.setattr(workflows, "fetch_crossref_metadata", no_enrich)

    ref = Reference(raw_text="...", title="Eine Studie über Etwas", year=2021)
    await workflows.title_search_workflow(_state(ref))

    assert called, "DETERMINISTIC_PICK=0 must restore the LLM-only path"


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


async def test_deterministic_pick_is_counted_for_the_report(monkeypatch):
    """The report should be able to say how many LLM calls the gate avoided."""
    async def fake_gather(title, ref_type):
        return _stub_candidates()

    monkeypatch.setattr(workflows, "gather_title_candidates", fake_gather)
    monkeypatch.setattr(workflows, "fetch_crossref_metadata", no_enrich)

    run = timing.RunTimings()
    timing.set_timings(run)
    try:
        ref = Reference(raw_text="...", title="Eine Studie über Etwas", year=2021)
        await workflows.title_search_workflow(_state(ref))
    finally:
        timing.set_timings(None)

    phases = run.snapshot()["phases"]
    assert phases["gate:pick"]["count"] == 1
    assert "http:candidates" in phases


# ---------------------------------------------------------------------------
# Reparatur beschädigter Identifier (PDF-Silbentrennung)
# ---------------------------------------------------------------------------

async def test_doi_workflow_repairs_a_broken_doi(monkeypatch):
    """"10.1007/s12525021-00475-2" ist der Umbruchschaden von
    "…/s12525-021-00475-2" — CrossRef antwortet erst auf die Reparatur."""
    tried: list[str] = []

    async def fake_crossref(doi):
        tried.append(doi)
        if doi != "10.1007/s12525-021-00475-2":
            return None
        return {"DOI": doi, "title": ["Ein Titel"], "issued": {"date-parts": [[2021]]}}

    monkeypatch.setattr(workflows, "fetch_crossref_metadata", fake_crossref)
    ref = Reference(raw_text="...", doi="10.1007/s12525021-00475-2",
                    title="Ein Titel", year=2021)
    out = await workflows.doi_workflow(
        {"raw_references": [ref], "current_index": 0}
    )
    pending = out["pending"]
    assert pending.found_metadata["title"] == "Ein Titel"
    assert tried[0] == "10.1007/s12525021-00475-2"  # Original zuerst
    assert any("DOI repariert" in step for step in pending.trace)


async def test_doi_repair_can_be_switched_off(monkeypatch):
    calls: list[str] = []

    async def fake_crossref(doi):
        calls.append(doi)
        return None

    monkeypatch.setattr(workflows, "fetch_crossref_metadata", fake_crossref)
    monkeypatch.setattr(workflows.config, "REPAIR_IDENTIFIERS", False)
    ref = Reference(raw_text="...", doi="10.1007/s12525021-00475-2")
    out = await workflows.doi_workflow(
        {"raw_references": [ref], "current_index": 0}
    )
    assert calls == ["10.1007/s12525021-00475-2"]  # keine Varianten probiert
    assert out["pending"].found_metadata is None


async def test_url_workflow_repairs_a_broken_host(monkeypatch):
    async def fake_url(url):
        if "uni-leipzig" not in url:
            raise workflows.URLFetchError("getaddrinfo failed")
        return {"title": "Ein Titel", "year": 2000, "authors": ["Rahm, E."]}

    async def fake_resolves(host):
        return "uni-leipzig" in host

    monkeypatch.setattr(workflows, "fetch_url_metadata", fake_url)
    monkeypatch.setattr(workflows, "host_resolves", fake_resolves)
    ref = Reference(raw_text="...", url="http://dbs.unileipzig.de/file/x.pdf",
                    title="Ein Titel", year=2000)
    out = await workflows.url_workflow(
        {"raw_references": [ref], "current_index": 0}
    )
    pending = out["pending"]
    assert pending.found_metadata["title"] == "Ein Titel"
    assert any("Adresse repariert" in step for step in pending.trace)
    assert "errors" not in out
