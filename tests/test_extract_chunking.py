"""Tests for chunked extraction and the deterministic classify gate."""
from __future__ import annotations

import re

import pytest

import graph.nodes as nodes
from graph.llm import LLMJSONError
from graph.nodes import classify_result
from graph.state import Pending, Reference
from services.candidate_match import verify_match


# ---------------------------------------------------------------------------
# deterministic classify gate (skip the LLM on clean matches)
# ---------------------------------------------------------------------------

def _clean_pending(**overrides):
    meta = {
        "title": "Profiling relational data: a survey",
        "year": 2016,
        "authors": ["Abedjan, Ziawasch", "Golab, Lukasz"],
        "doi": "10.1/x",
    }
    meta.update(overrides)
    return Pending(workflow="doi", found_metadata=meta,
                   discrepancies=[], confidence=1.0)


def _clean_ref():
    return Reference(
        raw_text="...",
        doi="10.1/x",
        title="Profiling relational data: a survey",
        year=2016,
        authors=["Abedjan, Z.", "Golab, L."],
    )


async def test_classify_deterministic_match_skips_llm(monkeypatch):
    async def must_not_call(*a, **k):
        raise AssertionError("LLM was called despite deterministic match")

    monkeypatch.setattr(nodes, "llm_json_call", must_not_call)
    state = {"current_index": 0, "raw_references": [_clean_ref()],
             "pending": _clean_pending()}
    out = await classify_result(state)
    result = out["results"][0]
    assert result.status == "verified"
    assert result.confidence >= 0.95
    assert "Deterministisch verifiziert" in result.reasoning
    assert any("LLM-Vergleich übersprungen" in t for t in result.trace)


async def test_classify_gate_disabled_uses_llm(monkeypatch):
    async def fake_llm(system, user, schema, max_retries=None, label="unlabelled"):
        return schema(status="verified", final_confidence=0.8, reasoning="ok")

    monkeypatch.setattr(nodes, "llm_json_call", fake_llm)
    monkeypatch.setattr(nodes.config, "DETERMINISTIC_VERIFY", False)
    state = {"current_index": 0, "raw_references": [_clean_ref()],
             "pending": _clean_pending()}
    out = await classify_result(state)
    assert out["results"][0].reasoning == "ok"  # came from the LLM


async def test_classify_year_mismatch_falls_through_to_llm(monkeypatch):
    async def fake_llm(system, user, schema, max_retries=None, label="unlabelled"):
        return schema(status="mismatch", final_confidence=0.6,
                      reasoning="Jahr weicht ab")

    monkeypatch.setattr(nodes, "llm_json_call", fake_llm)
    state = {"current_index": 0, "raw_references": [_clean_ref()],
             "pending": _clean_pending(year=2017)}
    out = await classify_result(state)
    assert out["results"][0].status == "mismatch"


async def test_classify_title_divergence_falls_through_to_llm(monkeypatch):
    called = {}

    async def fake_llm(system, user, schema, max_retries=None, label="unlabelled"):
        called["yes"] = True
        return schema(status="mismatch", final_confidence=0.5,
                      reasoning="Titel anders")

    monkeypatch.setattr(nodes, "llm_json_call", fake_llm)
    state = {"current_index": 0, "raw_references": [_clean_ref()],
             "pending": _clean_pending(title="Outlier Analysis: Second Edition")}
    await classify_result(state)
    assert called.get("yes")


async def test_classify_workflow_discrepancies_fall_through_to_llm(monkeypatch):
    """Pre-detected discrepancies mean the case is not clean — LLM decides."""
    called = {}

    async def fake_llm(system, user, schema, max_retries=None, label="unlabelled"):
        called["yes"] = True
        return schema(status="mismatch", final_confidence=0.5, reasoning="...")

    monkeypatch.setattr(nodes, "llm_json_call", fake_llm)
    pending = _clean_pending().model_copy(
        update={"discrepancies": ["Jahr unterschiedlich: 2016 vs. 2017"]}
    )
    state = {"current_index": 0, "raw_references": [_clean_ref()],
             "pending": pending}
    await classify_result(state)
    assert called.get("yes")


async def test_classify_missing_authors_falls_through_to_llm(monkeypatch):
    called = {}

    async def fake_llm(system, user, schema, max_retries=None, label="unlabelled"):
        called["yes"] = True
        return schema(status="verified", final_confidence=0.8, reasoning="...")

    monkeypatch.setattr(nodes, "llm_json_call", fake_llm)
    state = {"current_index": 0, "raw_references": [_clean_ref()],
             "pending": _clean_pending(authors=[])}
    await classify_result(state)
    assert called.get("yes")


def test_deterministic_match_tolerates_diacritics_and_name_order():
    # The matcher moved to services/candidate_match.verify_match; it takes
    # plain dicts so the module stays independent of the graph layer.
    ref = Reference(raw_text="...", title="Über Datenqualität",
                    year=2020, authors=["Müller, A."])
    meta = {"title": "Uber Datenqualitat", "year": 2020,
            "authors": ["Anna Müller"]}
    assert verify_match(ref.model_dump(), meta, threshold=0.92) is not None


def test_deterministic_match_rejects_different_surname():
    ref = Reference(raw_text="...", title="Ein Titel", year=2020,
                    authors=["Meier, A."])
    meta = {"title": "Ein Titel", "year": 2020, "authors": ["Anna Schulz"]}
    assert verify_match(ref.model_dump(), meta, threshold=0.92) is None


# ---------------------------------------------------------------------------
# chunked extraction
# ---------------------------------------------------------------------------

SEGMENTABLE_TEXT = "\n".join([
    "Albers, A. (2000), Titel Null, Ort 2000",
    "Bergmann, B. (2001), Titel Eins, Ort 2001",
    "Conrad, C. (2002), Titel Zwei, Ort 2002",
    "Dietrich, D. (2003), Titel Drei, Ort 2003",
    "Ebert, E. (2004), Titel Vier, Ort 2004",
    "Fischer, F. (2005), Titel Fünf, Ort 2005",
])


def _fake_chunk_llm(seen_prompts=None):
    """Parses the numbered-entries block like a well-behaved model would."""

    async def fake(system, user, schema, max_retries=None, label="unlabelled"):
        if seen_prompts is not None:
            seen_prompts.append(user)
        nums = [int(n) for n in re.findall(r"^\[(\d+)\]", user, re.M)]
        return schema.validate_python(
            [{"entry": n, "title": f"Titel {n}", "year": 2000 + n,
              "authors": [f"Autor{n}, X."]} for n in nums]
        )
    return fake


async def test_extract_chunked_maps_raw_text_from_source(monkeypatch):
    prompts = []
    monkeypatch.setattr(nodes, "llm_json_call", _fake_chunk_llm(prompts))
    monkeypatch.setattr(nodes.config, "EXTRACT_CHUNK_CHARS", 100)  # → several chunks

    out = await nodes.extract_references({"literature_text": SEGMENTABLE_TEXT})
    refs = out["raw_references"]
    assert len(refs) == 6
    assert len(prompts) > 1  # actually chunked
    # raw_text comes from the source entry, not from the LLM.
    assert refs[0].raw_text == "Albers, A. (2000), Titel Null, Ort 2000"
    assert refs[5].raw_text == "Fischer, F. (2005), Titel Fünf, Ort 2005"
    # Document order survives chunking.
    assert [r.title for r in refs] == [f"Titel {i}" for i in range(6)]
    assert "errors" not in out
    # The prompt must NOT ask the model to echo raw_text.
    assert "raw_text" not in prompts[0]


async def test_extract_chunk_failure_is_isolated(monkeypatch):
    async def flaky(system, user, schema, max_retries=None, label="unlabelled"):
        nums = [int(n) for n in re.findall(r"^\[(\d+)\]", user, re.M)]
        if 0 in nums:  # first chunk fails
            raise LLMJSONError("kaputt")
        return schema.validate_python([{"entry": n, "title": f"T{n}"} for n in nums])

    monkeypatch.setattr(nodes, "llm_json_call", flaky)
    monkeypatch.setattr(nodes.config, "EXTRACT_CHUNK_CHARS", 100)

    out = await nodes.extract_references({"literature_text": SEGMENTABLE_TEXT})
    assert 0 < len(out["raw_references"]) < 6   # later chunks survived
    assert len(out["errors"]) == 1
    assert "fehlgeschlagen" in out["errors"][0]


async def test_extract_multiple_refs_per_entry_share_raw_text(monkeypatch):
    async def fake(system, user, schema, max_retries=None, label="unlabelled"):
        return schema.validate_python(
            [{"entry": 0, "title": "A"}, {"entry": 0, "title": "B"},
             {"entry": 1, "title": "C"}, {"entry": 2, "title": "D"},
             {"entry": 3, "title": "E"}, {"entry": 4, "title": "F"},
             {"entry": 5, "title": "G"}]
        )

    monkeypatch.setattr(nodes, "llm_json_call", fake)
    out = await nodes.extract_references({"literature_text": SEGMENTABLE_TEXT})
    refs = out["raw_references"]
    assert refs[0].raw_text == refs[1].raw_text  # glued entry, two citations


async def test_extract_falls_back_to_single_call_when_unsegmentable(monkeypatch):
    prompts = []

    async def fake(system, user, schema, max_retries=None, label="unlabelled"):
        prompts.append(user)
        return schema.validate_python(
            [{"raw_text": "Prosa-Quelle", "title": "Irgendwas"}]
        )

    monkeypatch.setattr(nodes, "llm_json_call", fake)
    out = await nodes.extract_references(
        {"literature_text": "Nur Prosa ohne Zitierstil.\nKeine Einträge."}
    )
    assert len(prompts) == 1
    assert "TEXT:" in prompts[0]           # legacy whole-text prompt
    assert out["raw_references"][0].raw_text == "Prosa-Quelle"
