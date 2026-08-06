"""End-to-end LangGraph tests with a real compiled graph and mocked LLM + APIs.

Drives `graph.astream` directly (no FastAPI). Use these to catch wiring bugs
between nodes (routing, the per-reference loop, the operator.add reducer on
`results`) that unit tests on individual nodes can't.

Corresponds to docs/E2E_TESTS.md cases #1 and #3.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from docx import Document
from langgraph.checkpoint.memory import MemorySaver

import graph.workflows as workflows
from graph.graph import build_graph
from graph.llm import LLMJSONError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_synthetic_thesis(path: Path) -> str:
    doc = Document()
    doc.add_heading("Einleitung", level=1)
    doc.add_paragraph("Hier stünde Fließtext.")
    doc.add_heading("Literaturverzeichnis", level=1)
    doc.add_paragraph("Doe, J. (2020). DOI Paper. doi:10.1/foo")
    doc.add_paragraph("Roe, R. (2021). URL Paper. https://example.com/article")
    doc.add_paragraph("Mystery, M. (2018). Obskures Buch ohne Treffer.")
    doc.save(str(path))
    return str(path)


@pytest.fixture
def thesis_docx(tmp_path):
    return _make_synthetic_thesis(tmp_path / "thesis.docx")


def _initial_state(docx_path: str) -> dict:
    return {
        "docx_path": docx_path,
        "literature_text": "",
        "raw_references": [],
        "results": [],
        "errors": [],
        "current_index": 0,
    }


class _Msg:
    def __init__(self, content: str):
        self.content = content


class RoutingFakeLLM:
    """Content-routing stand-in for ChatOpenAI.

    The old positional FakeLLM assumed LLM calls happen in a fixed order. Under
    the Send fan-out the per-reference calls (classify / title-pick) interleave
    nondeterministically, so a positional queue would hand the wrong response to
    the wrong worker. This keys responses on prompt content instead, which is
    order-independent and therefore correct under any concurrency.
    """

    def __init__(self, responder):
        self._responder = responder
        self.calls: list[str] = []

    async def ainvoke(self, messages):
        prompt = "\n".join(m.content for m in messages)
        self.calls.append(prompt)
        return _Msg(self._responder(prompt))


def _graph_config(thread_id: str) -> dict:
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 100,
    }


# ---------------------------------------------------------------------------
# E2E #1 — full happy path with mixed routing
# ---------------------------------------------------------------------------

async def test_full_graph_happy_path_with_mixed_routing(
    thesis_docx, monkeypatch
):
    """parse → extract → fan out (doi | url | title) concurrently → aggregate.

    Three refs route differently:
      - doi → CrossRef → verified
      - url → URL fetch → mismatch (year off)
      - title → S2/OA/arXiv → not_found (LLM picks none)

    Because verify_one runs the three references concurrently, the LLM calls
    interleave in a nondeterministic order — so the fake LLM routes by prompt
    content, and results are asserted by source_index (restored by the reducer),
    not by arrival order.
    """
    # Refs the LLM "extracts" from the docx.
    extracted = [
        {
            "raw_text": "Doe, J. (2020). DOI Paper. doi:10.1/foo",
            "authors": ["Doe, J."],
            "title": "DOI Paper",
            "year": 2020,
            "doi": "10.1/foo",
            "url": None,
            "journal": None,
            "volume": None,
            "pages": None,
            "publisher": None,
            "isbn": None,
            "ref_type": "article",
        },
        {
            "raw_text": "Roe, R. (2021). URL Paper. https://example.com/article",
            "authors": ["Roe, R."],
            "title": "URL Paper",
            "year": 2021,
            "doi": None,
            "url": "https://example.com/article",
            "journal": None,
            "volume": None,
            "pages": None,
            "publisher": None,
            "isbn": None,
            "ref_type": "article",
        },
        {
            "raw_text": "Mystery, M. (2018). Obskures Buch ohne Treffer.",
            "authors": ["Mystery, M."],
            "title": "Obskures Buch ohne Treffer",
            "year": 2018,
            "doi": None,
            "url": None,
            "journal": None,
            "volume": None,
            "pages": None,
            "publisher": None,
            "isbn": None,
            "ref_type": "book",
        },
    ]

    # LLM calls during the run, routed by prompt content (order is not stable
    # under the concurrent fan-out):
    #   - extract_references          → list of refs
    #   - classify ref0 (DOI Paper)   → "verified"
    #   - classify ref1 (URL Paper)   → "mismatch"
    #   - title_search pick for ref2  → no good match (best_match_index = null)
    #     (ref2 then has found_metadata=None → classify skips its LLM call)
    def responder(prompt: str) -> str:
        if "Extrahiere alle Literaturangaben" in prompt:
            return json.dumps(extracted)
        if "Wähle aus den Suchtreffern" in prompt:  # title-search pick
            return json.dumps({
                "best_match_index": None, "confidence": 0.2,
                "discrepancies": ["Kein passender Treffer"],
                "reasoning": "keine Übereinstimmung",
            })
        if "Vergleiche die im Dokument" in prompt:  # classify
            if "DOI Paper" in prompt:
                return json.dumps({"status": "verified", "final_confidence": 0.95,
                                   "reasoning": "passt"})
            if "URL Paper" in prompt:
                return json.dumps({"status": "mismatch", "final_confidence": 0.6,
                                   "reasoning": "Jahr weicht ab"})
        raise AssertionError(f"unexpected LLM prompt: {prompt[:150]!r}")

    monkeypatch.setattr("graph.llm.get_llm", lambda: RoutingFakeLLM(responder))

    async def fake_crossref(doi):
        assert doi == "10.1/foo"
        return {
            "DOI": doi,
            "title": ["DOI Paper"],
            "issued": {"date-parts": [[2020]]},
            "author": [{"family": "Doe", "given": "Jane"}],
            "publisher": "Test Press",
            "container-title": ["Journal X"],
        }

    async def fake_url(url):
        return {
            "title": "URL Paper",
            "authors": ["Roe, R."],
            "year": 2019,  # mismatch vs ref.year=2021
            "publisher": "Webhaus",
            "container_title": "example.com",
            "doi": None,
            "url": url,
            "type": "Article",
            "_source": "url_workflow",
        }

    async def fake_gather(title, ref_type):
        return [
            {
                "title": "Wholly unrelated paper",
                "authors": ["Other, O."],
                "year": 1999,
                "doi": None,
                "container_title": "Other Journal",
                "publisher": None,
                "url": "https://oa.example.com/",
                "type": None,
                "_source": "openalex",
            },
        ]

    monkeypatch.setattr(workflows, "fetch_crossref_metadata", fake_crossref)
    monkeypatch.setattr(workflows, "fetch_url_metadata", fake_url)
    monkeypatch.setattr(workflows, "gather_title_candidates", fake_gather)

    graph = build_graph().compile(checkpointer=MemorySaver())

    final_state = None
    async for state in graph.astream(
        _initial_state(thesis_docx),
        config=_graph_config("happy-path"),
        stream_mode="values",
    ):
        final_state = state

    assert final_state is not None
    results = final_state["results"]
    assert len(results) == 3

    # Ref 0 — DOI, verified
    assert results[0].workflow_used == "doi"
    assert results[0].status == "verified"
    assert results[0].found_metadata["title"] == "DOI Paper"

    # Ref 1 — URL: die zitierte Adresse trägt denselben Titel, also ist die
    # Quelle belegt; das abweichende Jahr wird als Hinweis vermerkt, nicht als
    # Ablehnung (dieselbe Regel wie beim DOI, siehe verify_identified_match).
    assert results[1].workflow_used == "url"
    assert results[1].status == "verified"
    assert any("Jahr" in d for d in results[1].discrepancies)

    # Ref 2 — title_search, LLM rejected → not_found, no LLM-classify call
    assert results[2].workflow_used == "title_search"
    assert results[2].status == "not_found"
    assert results[2].found_metadata is None

    summary = final_state["summary"]
    assert summary == {
        "total": 3, "verified": 2, "mismatch": 0, "not_found": 1, "skipped": 0,
    }
    # Results fan in out of order but the reducer restores document order.
    assert [r.source_index for r in results] == [0, 1, 2]

    # Run-config snapshot from aggregate_results should be attached.
    assert "run_config" in final_state
    assert final_state["run_config"]["llm_model"]

    # Trace was wired up — pick one result and check it has steps.
    assert results[0].trace, "DOI result should carry a non-empty trace"
    assert results[2].trace, "title_search reject should carry a non-empty trace"


# ---------------------------------------------------------------------------
# E2E #3 — extraction failure surfaces as LLMJSONError
# ---------------------------------------------------------------------------

async def test_extraction_failure_raises_llm_json_error(thesis_docx, fake_llm):
    """When the LLM repeatedly emits non-JSON for extract_references, the
    graph run aborts with LLMJSONError (which the FastAPI runner catches
    and surfaces as job.status == 'error')."""
    # 3 junk responses = initial + LLM_JSON_MAX_RETRIES (default 2) = exhausted.
    fake_llm("absolutely not json", "still nope", "junk three")

    graph = build_graph().compile(checkpointer=MemorySaver())

    with pytest.raises(LLMJSONError):
        async for _state in graph.astream(
            _initial_state(thesis_docx),
            config=_graph_config("extract-fail"),
            stream_mode="values",
        ):
            pass
