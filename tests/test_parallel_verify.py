"""Tests for the Send-based parallel verification machinery:
  - fan_out_references (one Send per reference; empty → aggregate)
  - verify_one (route → workflow → classify threaded locally; source_index)
  - the results reducer that restores document order after out-of-order fan-in.
  - a real compiled graph proving the fan-out actually runs concurrently and
    that max_concurrency bounds it (with =1 reproducing sequential execution).
"""
from __future__ import annotations

import asyncio

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

import graph.nodes as nodes
from graph.nodes import aggregate_results, fan_out_references, verify_one
from graph.state import GraphState, Pending, Reference, VerificationResult, _merge_results


# ---------------------------------------------------------------------------
# fan_out_references
# ---------------------------------------------------------------------------

def test_fan_out_one_send_per_reference():
    refs = [
        Reference(raw_text="a", doi="10.1/a"),
        Reference(raw_text="b", url="https://x"),
    ]
    sends = fan_out_references({"raw_references": refs})
    assert len(sends) == 2
    assert all(isinstance(s, Send) for s in sends)
    assert [s.node for s in sends] == ["verify_one", "verify_one"]
    assert sends[0].arg == {"ref": refs[0], "index": 0}
    assert sends[1].arg == {"ref": refs[1], "index": 1}


def test_fan_out_empty_routes_straight_to_aggregate():
    assert fan_out_references({"raw_references": []}) == ["aggregate_results"]
    assert fan_out_references({}) == ["aggregate_results"]


# ---------------------------------------------------------------------------
# verify_one
# ---------------------------------------------------------------------------

async def test_verify_one_threads_workflow_output_into_classify(monkeypatch):
    """The workflow's Pending is handed to classify as a LOCAL value (via the
    mini-state's `pending`), never through a shared channel; the returned result
    carries the reference's document index and only the `results` channel."""
    ref = Reference(raw_text="...", doi="10.1/x", title="T", year=2020)

    async def fake_doi(state):
        assert state["raw_references"][0] is ref
        assert state["current_index"] == 0
        return {"pending": Pending(
            workflow="doi", found_metadata={"title": "T", "year": 2020},
            confidence=1.0,
        )}

    async def fake_classify(state):
        assert state["pending"].workflow == "doi"  # threaded in locally
        return {
            "results": [VerificationResult(
                reference=state["raw_references"][0], status="verified",
                confidence=0.9, workflow_used="doi",
            )],
            "current_index": 1,   # verify_one must ignore this
            "pending": None,      # ...and this
        }

    monkeypatch.setitem(nodes._ROUTE_WORKFLOWS, "doi", fake_doi)
    monkeypatch.setattr(nodes, "classify_result", fake_classify)

    out = await verify_one({"ref": ref, "index": 7})

    assert set(out.keys()) == {"results"}          # no current_index / pending leak
    assert len(out["results"]) == 1
    assert out["results"][0].status == "verified"
    assert out["results"][0].source_index == 7


async def test_verify_one_skip_branch_for_orphan_ref():
    """A reference with no DOI/URL/title routes to the skip path (real
    skip_node), yielding a skipped result tagged with its index and no errors."""
    ref = Reference(raw_text="orphan citation, nothing searchable")
    out = await verify_one({"ref": ref, "index": 3})

    assert set(out.keys()) == {"results"}
    result = out["results"][0]
    assert result.status == "skipped"
    assert result.workflow_used == "none"
    assert result.source_index == 3


async def test_verify_one_propagates_workflow_errors(monkeypatch):
    """A workflow's `errors` side-channel must reach verify_one's return so the
    global operator.add errors reducer still records transport failures."""
    ref = Reference(raw_text="...", doi="10.1/x")

    async def fake_doi(state):
        return {
            "pending": Pending(
                workflow="doi", found_metadata=None,
                discrepancies=["DOI nicht auffindbar."], confidence=0.0,
            ),
            "errors": ["DOI-Workflow für 10.1/x: CrossRef HTTP 503"],
        }

    monkeypatch.setitem(nodes._ROUTE_WORKFLOWS, "doi", fake_doi)
    # Real classify_result: found_metadata is None → not_found, no LLM call.
    out = await verify_one({"ref": ref, "index": 0})

    assert out["errors"] == ["DOI-Workflow für 10.1/x: CrossRef HTTP 503"]
    assert out["results"][0].status == "not_found"
    assert out["results"][0].source_index == 0


# ---------------------------------------------------------------------------
# results reducer (_merge_results)
# ---------------------------------------------------------------------------

def _res(idx, raw="x"):
    return VerificationResult(
        reference=Reference(raw_text=raw), status="verified",
        confidence=1.0, workflow_used="doi", source_index=idx,
    )


def test_merge_results_restores_document_order():
    # Simulate two out-of-order fan-in folds: [2, 0] then [1].
    merged = _merge_results([_res(2), _res(0)], [_res(1)])
    assert [r.source_index for r in merged] == [0, 1, 2]


def test_merge_results_none_index_sorts_last_and_stable():
    def _none(tag):
        return VerificationResult(
            reference=Reference(raw_text=tag), status="skipped",
            confidence=0.0, workflow_used="none",
        )

    merged = _merge_results([_none("a"), _res(1)], [_none("b"), _res(0)])
    # Indexed results first (in index order), None-index results last (keeping
    # their insertion order: a before b).
    assert [r.source_index for r in merged[:2]] == [0, 1]
    assert [r.reference.raw_text for r in merged[2:]] == ["a", "b"]


# ---------------------------------------------------------------------------
# Real compiled graph: fan-out actually runs concurrently, bounded by
# max_concurrency, and order is restored. This is the regression guard for the
# headline invariant — without it, serializing the fan-out would still pass the
# order/status assertions (those only depend on the Send index + reducer sort).
# ---------------------------------------------------------------------------

async def _run_instrumented(conc: int, n: int):
    """Build a minimal graph reusing the REAL fan_out_references / verify_one /
    aggregate_results / results reducer, with a workflow stub that records how
    many workers are in flight at once. Returns (result_order, peak_in_flight).
    """
    tracker = {"in_flight": 0, "peak": 0}

    async def instrumented_doi(state):
        tracker["in_flight"] += 1
        tracker["peak"] = max(tracker["peak"], tracker["in_flight"])
        try:
            await asyncio.sleep(0.03)  # hold the slot so overlap is observable
        finally:
            tracker["in_flight"] -= 1
        return {"pending": Pending(
            workflow="doi", found_metadata=None, discrepancies=["stub"],
            confidence=0.0,
        )}

    def seed(state):
        refs = [Reference(raw_text=f"r{i}", doi=f"10.1/{i}") for i in range(n)]
        return {"raw_references": refs, "current_index": 0}

    # Patch the route table for the duration of this run (restored in finally).
    original = nodes._ROUTE_WORKFLOWS["doi"]
    nodes._ROUTE_WORKFLOWS["doi"] = instrumented_doi
    try:
        b = StateGraph(GraphState)
        b.add_node("seed", seed)
        b.add_node("verify_one", verify_one)
        b.add_node("aggregate_results", aggregate_results)
        b.add_edge(START, "seed")
        b.add_conditional_edges("seed", fan_out_references,
                                ["verify_one", "aggregate_results"])
        b.add_edge("verify_one", "aggregate_results")
        b.add_edge("aggregate_results", END)
        graph = b.compile()

        init = {"docx_path": "", "literature_text": "", "raw_references": [],
                "results": [], "errors": [], "current_index": 0}
        out = await graph.ainvoke(init, config={"max_concurrency": conc})
    finally:
        nodes._ROUTE_WORKFLOWS["doi"] = original

    order = [r.source_index for r in out["results"]]
    return order, tracker["peak"]


async def test_fan_out_runs_concurrently_and_preserves_order():
    """max_concurrency=3 over 6 refs: more than one worker is genuinely in
    flight (proves the fan-out isn't serialized), never more than 3 (proves the
    bound), and results come back in document order despite out-of-order finish."""
    order, peak = await _run_instrumented(conc=3, n=6)
    assert order == list(range(6))
    assert peak >= 2, "fan-out did not run concurrently — is the Send map broken?"
    assert peak <= 3, f"max_concurrency=3 exceeded: {peak} workers in flight"


async def test_max_concurrency_one_is_sequential():
    """VERIFY_CONCURRENCY=1 must reproduce the old strictly-sequential behaviour:
    exactly one worker in flight at any time, order preserved."""
    order, peak = await _run_instrumented(conc=1, n=5)
    assert order == list(range(5))
    assert peak == 1, f"expected serial execution, saw {peak} workers in flight"
