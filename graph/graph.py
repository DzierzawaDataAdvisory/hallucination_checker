"""Graph wiring. Compilation with a checkpointer happens in main.py's
lifespan so the saver's connection lifecycle is bound to the FastAPI app.

Topology is a map-reduce: parse → extract → (fan out one `verify_one` per
reference, run concurrently) → aggregate. `verify_one` internally does the
route → workflow → classify that the old sequential loop spread across separate
nodes; see graph/nodes.py:verify_one.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from graph.nodes import (
    aggregate_results,
    extract_references,
    fan_out_references,
    parse_docx,
    verify_one,
)
from graph.state import GraphState


def build_graph() -> StateGraph:
    builder = StateGraph(GraphState)

    builder.add_node("parse_docx", parse_docx)
    builder.add_node("extract_references", extract_references)
    builder.add_node("verify_one", verify_one)
    builder.add_node("aggregate_results", aggregate_results)

    builder.add_edge(START, "parse_docx")
    builder.add_edge("parse_docx", "extract_references")
    # Fan out: one parallel verify_one per reference (or straight to aggregate
    # when there are none). The path_map lets fan_out_references return either a
    # list of Send objects or the plain "aggregate_results" node name.
    builder.add_conditional_edges(
        "extract_references",
        fan_out_references,
        ["verify_one", "aggregate_results"],
    )
    # Fan in: aggregate_results runs exactly once, after every verify_one branch
    # of the super-step has completed (barrier edge).
    builder.add_edge("verify_one", "aggregate_results")
    builder.add_edge("aggregate_results", END)

    return builder
