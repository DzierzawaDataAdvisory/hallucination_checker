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

def _clean_pending(workflow="doi", **overrides):
    meta = {
        "title": "Profiling relational data: a survey",
        "year": 2016,
        "authors": ["Abedjan, Ziawasch", "Golab, Lukasz"],
        "doi": "10.1/x",
    }
    meta.update(overrides)
    return Pending(workflow=workflow, found_metadata=meta,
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


async def test_classify_year_mismatch_on_the_doi_route_is_only_a_note(monkeypatch):
    """Über den DOI ist die Quelle identifiziert, bevor verglichen wird — ein
    abweichendes Jahr ist dann ein Zitierfehler, keine erfundene Quelle."""
    async def must_not_call(*a, **k):
        raise AssertionError("LLM was called despite an identified source")

    monkeypatch.setattr(nodes, "llm_json_call", must_not_call)
    state = {"current_index": 0, "raw_references": [_clean_ref()],
             "pending": _clean_pending(year=2017)}
    result = (await classify_result(state))["results"][0]
    assert result.status == "verified"
    assert any("Jahr" in d for d in result.discrepancies)


async def test_classify_year_mismatch_falls_through_to_llm_on_title_search(monkeypatch):
    """Ein Suchtreffer muss dagegen erst beweisen, dass er die zitierte Quelle
    ist — dort bleibt jede Abweichung ein Fall für das Modell."""
    called = {}

    async def fake_llm(system, user, schema, max_retries=None, label="unlabelled"):
        called["yes"] = True
        return schema(status="mismatch", final_confidence=0.6,
                      reasoning="Jahr weicht ab")

    monkeypatch.setattr(nodes, "llm_json_call", fake_llm)
    state = {"current_index": 0, "raw_references": [_clean_ref()],
             "pending": _clean_pending(workflow="title_search", year=2017)}
    out = await classify_result(state)
    # Das Modell hat entschieden (0.6 Konfidenz liegt unter der Fuzzy-Schwelle,
    # deshalb stuft die Titelsuche zusätzlich auf not_found herab).
    assert called.get("yes")
    assert out["results"][0].status == "not_found"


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
    """Pre-detected discrepancies mean the case is not clean — LLM decides.
    Gilt für die Titelsuche; über einen Identifier gefundene Nachweise
    behandelt die Lockerung weiter oben."""
    called = {}

    async def fake_llm(system, user, schema, max_retries=None, label="unlabelled"):
        called["yes"] = True
        return schema(status="mismatch", final_confidence=0.5, reasoning="...")

    monkeypatch.setattr(nodes, "llm_json_call", fake_llm)
    pending = _clean_pending(workflow="title_search").model_copy(
        update={"discrepancies": ["Jahr unterschiedlich: 2016 vs. 2017"]}
    )
    state = {"current_index": 0, "raw_references": [_clean_ref()],
             "pending": pending}
    await classify_result(state)
    assert called.get("yes")


async def test_classify_missing_authors_on_the_doi_route_is_only_a_note(monkeypatch):
    """CrossRef führt bei Konferenzbeiträgen oft nur den Erstautor oder keinen.
    Die Quelle ist über den DOI trotzdem belegt."""
    async def must_not_call(*a, **k):
        raise AssertionError("LLM was called despite an identified source")

    monkeypatch.setattr(nodes, "llm_json_call", must_not_call)
    state = {"current_index": 0, "raw_references": [_clean_ref()],
             "pending": _clean_pending(authors=[])}
    result = (await classify_result(state))["results"][0]
    assert result.status == "verified"
    assert any("Autoren" in d for d in result.discrepancies)


async def test_classify_missing_authors_falls_through_to_llm_on_title_search(monkeypatch):
    called = {}

    async def fake_llm(system, user, schema, max_retries=None, label="unlabelled"):
        called["yes"] = True
        return schema(status="verified", final_confidence=0.8, reasoning="...")

    monkeypatch.setattr(nodes, "llm_json_call", fake_llm)
    state = {"current_index": 0, "raw_references": [_clean_ref()],
             "pending": _clean_pending(workflow="title_search", authors=[])}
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
    monkeypatch.setattr(nodes.config, "DETERMINISTIC_EXTRACT", False)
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
    monkeypatch.setattr(nodes.config, "DETERMINISTIC_EXTRACT", False)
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
    monkeypatch.setattr(nodes.config, "DETERMINISTIC_EXTRACT", False)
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


# ---------------------------------------------------------------------------
# deterministic extraction (the parser does the work, the LLM only the rest)
# ---------------------------------------------------------------------------

APA_TEXT = "\n".join([
    "Abel, A. (2019). Erster Titel. Journal Of Tests, 9(2), 1–9. "
    "https://doi.org/10.1234/a",
    "Berg, B. (2020). Zweiter Titel. Journal Of Tests, 10(1), 11–19. "
    "https://doi.org/10.1234/b",
    "Conrad, C. (2021). Dritter Titel. MIT Press.",
    "Dietrich, D. (2022). Vierter Titel. Journal Of Tests, 12(4), 21–29. "
    "https://doi.org/10.1234/d",
])


async def test_extract_deterministic_needs_no_llm(monkeypatch):
    async def must_not_call(*a, **k):
        raise AssertionError("LLM was called despite a clean bibliography")

    monkeypatch.setattr(nodes, "llm_json_call", must_not_call)
    out = await nodes.extract_references({"literature_text": APA_TEXT})
    refs = out["raw_references"]
    assert len(refs) == 4
    assert [r.title for r in refs] == [
        "Erster Titel", "Zweiter Titel", "Dritter Titel", "Vierter Titel",
    ]
    assert refs[0].doi == "10.1234/a"
    assert refs[2].ref_type == "book"
    assert "errors" not in out


async def test_extract_sends_only_the_open_entries_to_the_llm(monkeypatch):
    """Ein Sammelwerksbeitrag ist deterministisch nicht zu entscheiden — er
    geht ans Modell, alle anderen nicht, und er bleibt an seiner Stelle."""
    seen = []

    async def fake(system, user, schema, max_retries=None, label="unlabelled"):
        seen.append(user)
        nums = [int(n) for n in re.findall(r"^\[(\d+)\]", user, re.M)]
        return schema.validate_python(
            [{"entry": n, "title": "Aus dem Sammelwerk", "year": 2021} for n in nums]
        )

    monkeypatch.setattr(nodes, "llm_json_call", fake)
    text = APA_TEXT + (
        "\nEbert, E. (2021). Beitrag im Sammelwerk. In Lecture notes in "
        "computer science (S. 67–77). https://doi.org/10.1007/x"
    )
    out = await nodes.extract_references({"literature_text": text})
    refs = out["raw_references"]
    assert len(refs) == 5
    assert len(seen) == 1                      # genau ein Chunk, ein Aufruf
    # …mit genau einem Eintrag darin: die vier sauberen tauchen im Prompt
    # nicht auf, nur der Sammelwerksbeitrag.
    assert re.findall(r"^\[(\d+)\]", seen[0], re.M) == ["0"]
    assert "Sammelwerk" in seen[0] and "Erster Titel" not in seen[0]
    assert refs[4].title == "Aus dem Sammelwerk"   # an seiner Position
    assert refs[0].title == "Erster Titel"


async def test_extract_falls_back_when_the_parser_finds_too_little(monkeypatch):
    """Unter MIN_ENTRIES trägt die Mustererkennung nicht — dann übernimmt der
    LLM-Extraktor wieder alles."""
    prompts = []

    async def fake(system, user, schema, max_retries=None, label="unlabelled"):
        prompts.append(user)
        return schema.validate_python([{"raw_text": "X", "title": "Y"}])

    monkeypatch.setattr(nodes, "llm_json_call", fake)
    out = await nodes.extract_references(
        {"literature_text": "Abel, A. (2019). Nur ein Eintrag. MIT Press."}
    )
    assert prompts and out["raw_references"][0].title == "Y"


async def test_extract_deterministic_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(nodes.config, "DETERMINISTIC_EXTRACT", False)
    monkeypatch.setattr(nodes, "llm_json_call", _fake_chunk_llm())
    out = await nodes.extract_references({"literature_text": SEGMENTABLE_TEXT})
    # Titel kommen jetzt vom (gefälschten) Modell, nicht vom Parser.
    assert out["raw_references"][0].title == "Titel 0"
