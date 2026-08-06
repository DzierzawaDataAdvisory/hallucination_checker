"""Tests for the deterministic graph nodes (routing, skip, classify, aggregate)."""
from __future__ import annotations

import pytest

import graph.nodes as nodes
import services.timing as timing
from graph.nodes import (
    aggregate_results,
    classify_result,
    route_decision,
    skip_node,
)
from graph.state import Pending, Reference, VerificationResult


# ---------------------------------------------------------------------------
# route_decision
# ---------------------------------------------------------------------------

def test_route_returns_doi_when_doi_present():
    state = {
        "current_index": 0,
        "raw_references": [Reference(raw_text="...", doi="10.1/x")],
    }
    assert route_decision(state) == "doi"


def test_route_returns_url_when_url_present_no_doi():
    state = {
        "current_index": 0,
        "raw_references": [Reference(raw_text="...", url="https://example.com")],
    }
    assert route_decision(state) == "url"


def test_route_doi_takes_precedence_over_url():
    state = {
        "current_index": 0,
        "raw_references": [Reference(
            raw_text="...", doi="10.1/x", url="https://example.com")],
    }
    assert route_decision(state) == "doi"


def test_route_returns_title_when_only_title_present():
    state = {
        "current_index": 0,
        "raw_references": [Reference(raw_text="...", title="A book")],
    }
    assert route_decision(state) == "title"


def test_route_url_takes_precedence_over_title():
    state = {
        "current_index": 0,
        "raw_references": [Reference(
            raw_text="...", url="https://example.com", title="A book")],
    }
    assert route_decision(state) == "url"


def test_route_returns_skip_when_no_searchable_fields():
    state = {
        "current_index": 0,
        "raw_references": [Reference(raw_text="orphan citation text")],
    }
    assert route_decision(state) == "skip"


def test_route_returns_done_when_index_past_end():
    state = {"current_index": 1, "raw_references": [Reference(raw_text="...")]}
    assert route_decision(state) == "done"


def test_route_returns_done_for_empty_references():
    state = {"current_index": 0, "raw_references": []}
    assert route_decision(state) == "done"


# ---------------------------------------------------------------------------
# skip_node
# ---------------------------------------------------------------------------

def test_skip_node_used_for_orphan_refs_with_no_searchable_fields():
    """After title-search workflow landed, skip_node is reached only for refs
    with no DOI, no URL, and no title — nothing the APIs can search for."""
    ref = Reference(raw_text="orphan citation text with no fields")
    state = {"current_index": 0, "raw_references": [ref]}
    out = skip_node(state)
    assert len(out["results"]) == 1
    result = out["results"][0]
    assert result.status == "skipped"
    assert result.workflow_used == "none"
    assert out["current_index"] == 1
    assert out["pending"] is None
    assert "Keine durchsuchbaren Felder" in result.reasoning


# ---------------------------------------------------------------------------
# aggregate_results
# ---------------------------------------------------------------------------

def test_aggregate_counts_each_status():
    def _r(status):
        return VerificationResult(
            reference=Reference(raw_text=""),
            status=status,
            confidence=0.5,
            workflow_used="doi",
        )

    state = {
        "results": [
            _r("verified"), _r("verified"), _r("verified"),
            _r("mismatch"),
            _r("not_found"), _r("not_found"),
            _r("skipped"),
        ],
    }
    out = aggregate_results(state)
    summary = out["summary"]
    assert summary["total"] == 7
    assert summary["verified"] == 3
    assert summary["mismatch"] == 1
    assert summary["not_found"] == 2
    assert summary["skipped"] == 1


def test_aggregate_handles_empty_results():
    out = aggregate_results({"results": []})
    assert out["summary"]["total"] == 0


# ---------------------------------------------------------------------------
# classify_result
# ---------------------------------------------------------------------------

async def test_classify_no_metadata_skips_llm(monkeypatch):
    """When no metadata was found, no LLM call is made and status is not_found."""
    called = []

    async def boom(*args, **kwargs):
        called.append(True)
        raise AssertionError("LLM should not be called when metadata is None")

    monkeypatch.setattr(nodes, "llm_json_call", boom)

    ref = Reference(raw_text="...", doi="10.1/x")
    state = {
        "current_index": 0,
        "raw_references": [ref],
        "pending": Pending(
            workflow="doi",
            found_metadata=None,
            discrepancies=["DOI nicht auffindbar."],
            confidence=0.0,
        ),
    }
    out = await classify_result(state)

    assert called == []
    result = out["results"][0]
    assert result.status == "not_found"
    assert result.workflow_used == "doi"
    assert "nicht auffindbar" in result.reasoning
    assert out["current_index"] == 1
    assert out["pending"] is None


async def test_classify_with_metadata_calls_llm_and_uses_result(monkeypatch):
    """With metadata present, the LLM verdict drives status and reasoning."""
    async def fake_llm(system, user, schema, max_retries=None, label="unlabelled"):
        return schema(status="verified", final_confidence=0.95, reasoning="passt")

    monkeypatch.setattr(nodes, "llm_json_call", fake_llm)

    # Titelsuche: dort greift keine Lockerung, der Nachweis muss sich erst als
    # die zitierte Quelle ausweisen — und ein anderer Titel tut das nicht.
    ref = Reference(raw_text="...", title="X", year=2020)
    state = {
        "current_index": 0,
        "raw_references": [ref],
        "pending": Pending(
            workflow="title_search",
            found_metadata={"title": "Ein anderer Titel", "year": 2020},
            discrepancies=[],
            confidence=1.0,
        ),
    }
    out = await classify_result(state)
    result = out["results"][0]
    assert result.status == "verified"
    assert result.confidence == 0.95
    assert result.reasoning == "passt"
    assert result.workflow_used == "title_search"
    assert out["current_index"] == 1


async def test_classify_handles_llm_failure_gracefully(monkeypatch):
    from graph.llm import LLMJSONError

    async def boom(*args, **kwargs):
        raise LLMJSONError("kein valides JSON")

    monkeypatch.setattr(nodes, "llm_json_call", boom)

    ref = Reference(raw_text="...", doi="10.1/x")
    state = {
        "current_index": 0,
        "raw_references": [ref],
        "pending": Pending(
            workflow="doi",
            found_metadata={"title": "X"},
            discrepancies=[],
            confidence=1.0,
        ),
    }
    out = await classify_result(state)
    result = out["results"][0]
    assert result.status == "skipped"
    assert "LLM-Klassifikation fehlgeschlagen" in result.reasoning


async def test_classify_prompt_carries_apa7_name_rule(monkeypatch):
    """The classify prompt must instruct the LLM that an APA7 initial
    ("Müller, A.") and the spelled-out name ("Müller, Anna") are the same
    person — otherwise small models flag the format difference as a mismatch.
    Both spellings must reach the model so it can apply the rule."""
    seen = {}

    async def capture_llm(system, user, schema, max_retries=None, label="unlabelled"):
        seen["user"] = user
        return schema(status="verified", final_confidence=0.95, reasoning="passt")

    monkeypatch.setattr(nodes, "llm_json_call", capture_llm)
    # The fixture is a clean match, which the deterministic gate would settle
    # without an LLM call — but this test is about the LLM prompt's content.
    monkeypatch.setattr(nodes.config, "DETERMINISTIC_VERIFY", False)

    ref = Reference(raw_text="...", doi="10.1/x", title="X", year=2020,
                    authors=["Müller, A."])
    state = {
        "current_index": 0,
        "raw_references": [ref],
        "pending": Pending(
            workflow="doi",
            found_metadata={"title": "X", "year": 2020,
                            "authors": ["Müller, Anna"], "doi": "10.1/x"},
            discrepancies=[],
            confidence=1.0,
        ),
    }
    out = await classify_result(state)

    prompt = seen["user"]
    assert "APA7" in prompt
    assert "KEINE Abweichung" in prompt
    assert "Müller, A." in prompt        # reference initial present
    assert "Müller, Anna" in prompt      # full name from metadata present
    assert out["results"][0].status == "verified"


async def test_classify_clamps_invalid_status_to_mismatch(monkeypatch):
    async def fake_llm(system, user, schema, max_retries=None, label="unlabelled"):
        return schema(status="something-else", final_confidence=0.7, reasoning="...")

    monkeypatch.setattr(nodes, "llm_json_call", fake_llm)

    ref = Reference(raw_text="...", doi="10.1/x")
    state = {
        "current_index": 0,
        "raw_references": [ref],
        "pending": Pending(
            workflow="doi",
            found_metadata={"title": "X"},
            discrepancies=[],
            confidence=1.0,
        ),
    }
    out = await classify_result(state)
    assert out["results"][0].status == "mismatch"


# ---------------------------------------------------------------------------
# classify_result: hardened deterministic gate (verify_match)
# ---------------------------------------------------------------------------

def _classify_state(ref: Reference, meta: dict) -> dict:
    return {
        "current_index": 0,
        "raw_references": [ref],
        "pending": Pending(
            workflow="title_search", found_metadata=meta,
            discrepancies=[], confidence=0.95,
        ),
    }


async def test_classify_gate_settles_a_clean_match_without_the_llm(monkeypatch):
    """Real case: Turken 2023, which gemma4:e2b called not_found claiming the
    authors differed — they are identical."""
    async def no_llm(*args, **kwargs):
        raise AssertionError("LLM must not be called for a clean match")

    monkeypatch.setattr(nodes, "llm_json_call", no_llm)

    ref = Reference(
        raw_text="...", title="Research and Development of Enterprise Data Warehouse",
        year=2023, authors=["Turken, G.", "Naizabayeva, L."],
    )
    out = await classify_result(_classify_state(ref, {
        "title": "Research and Development of Enterprise Data Warehouse",
        "year": 2023, "authors": ["Turken, Gulzat", "Naizabayeva, Lyazat"],
        "doi": "10.1109/sist58284.2023.10223551",
    }))
    result = out["results"][0]
    assert result.status == "verified"
    assert result.discrepancies == []
    assert "Deterministisch" in result.reasoning


async def test_classify_gate_hands_a_wrong_author_initial_to_the_llm(monkeypatch):
    """Real case: Singhal 2022 — document 'Singhal, W.', record
    'Singhal, Bharat'. The old first-author-surname-only gate passed this."""
    called = []

    async def fake_llm(system, user, schema, max_retries=None, label="unlabelled"):
        called.append(True)
        return schema(status="mismatch", final_confidence=0.8, reasoning="Autoren")

    monkeypatch.setattr(nodes, "llm_json_call", fake_llm)

    ref = Reference(raw_text="...", title="ETL, ELT and Reverse ETL: A business case Study",
                    year=2022, authors=["Singhal, W.", "Aggarwal A."])
    out = await classify_result(_classify_state(ref, {
        "title": "ETL, ELT and Reverse ETL: A business case Study",
        "year": 2022, "authors": ["Singhal, Bharat", "Aggarwal, Alok"],
    }))
    assert called, "a wrong initial must not be settled deterministically"
    assert out["results"][0].status == "mismatch"


async def test_classify_gate_verifies_but_notes_a_volume_difference(monkeypatch):
    """Real case: Gandomi/Haider 2015. The source demonstrably exists, so the
    verdict stays 'verified'; the band difference is recorded as a note."""
    async def no_llm(*args, **kwargs):
        raise AssertionError("LLM must not be called")

    monkeypatch.setattr(nodes, "llm_json_call", no_llm)

    ref = Reference(raw_text="...",
                    title="Beyond the hype: Big data concepts, methods, and analytics",
                    year=2015, authors=["Gandomi, A.", "Haider, M"], volume="33")
    out = await classify_result(_classify_state(ref, {
        "title": "Beyond the hype: Big data concepts, methods, and analytics",
        "year": 2015, "authors": ["Gandomi, Amir", "Haider, Murtaza"],
        "volume": "35", "doi": "10.1016/j.ijinfomgt.2014.10.007",
    }))
    result = out["results"][0]
    assert result.status == "verified"
    assert result.discrepancies == ["Band: Dokument 33, Nachweis 35"]


async def test_deterministic_classify_is_counted_for_the_report(monkeypatch):
    async def no_llm(*args, **kwargs):
        raise AssertionError("LLM must not be called")

    monkeypatch.setattr(nodes, "llm_json_call", no_llm)

    run = timing.RunTimings()
    timing.set_timings(run)
    try:
        ref = Reference(raw_text="...", title="Outlier Analysis", year=2017,
                        authors=["Aggarwal, C."])
        await classify_result(_classify_state(ref, {
            "title": "Outlier Analysis", "year": 2017,
            "authors": ["Aggarwal, Charu"], "doi": "10.1/x",
        }))
    finally:
        timing.set_timings(None)

    assert run.snapshot()["phases"]["gate:classify"]["count"] == 1


def test_aggregate_results_reports_the_run_timings():
    """The figures have to reach the report, otherwise the next optimisation
    is guesswork again."""
    run = timing.RunTimings()
    timing.set_timings(run)
    try:
        timing.count("gate:pick")
        out = nodes.aggregate_results({"results": []})
    finally:
        timing.set_timings(None)

    assert out["timings"]["phases"]["gate:pick"]["count"] == 1
    assert "wall_seconds" in out["timings"]
    assert "cumulative_seconds" in out["timings"]


def test_aggregate_results_without_a_collector_omits_timings():
    timing.set_timings(None)
    assert "timings" not in nodes.aggregate_results({"results": []})
