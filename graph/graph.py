"""Graph wiring. Compilation with a checkpointer happens in main.py's
lifespan so the saver's connection lifecycle is bound to the FastAPI app."""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from graph.nodes import (
    aggregate_results,
    classify_result,
    extract_references,
    parse_docx,
    route_decision,
    skip_node,
    verification_router_node,
)
from graph.state import GraphState
from graph.workflows import doi_workflow, title_search_workflow, url_workflow


def build_graph() -> StateGraph:
    builder = StateGraph(GraphState)

    builder.add_node("parse_docx", parse_docx)
    builder.add_node("extract_references", extract_references)
    builder.add_node("verification_router", verification_router_node)
    builder.add_node("workflow_doi", doi_workflow)
    builder.add_node("workflow_url", url_workflow)
    builder.add_node("workflow_title", title_search_workflow)
    builder.add_node("skip_node", skip_node)
    builder.add_node("classify_result", classify_result)
    builder.add_node("aggregate_results", aggregate_results)

    builder.add_edge(START, "parse_docx")
    builder.add_edge("parse_docx", "extract_references")
    builder.add_edge("extract_references", "verification_router")
    builder.add_conditional_edges(
        "verification_router",
        route_decision,
        {
            "doi": "workflow_doi",
            "url": "workflow_url",
            "title": "workflow_title",
            "skip": "skip_node",
            "done": "aggregate_results",
        },
    )
    builder.add_edge("workflow_doi", "classify_result")
    builder.add_edge("workflow_url", "classify_result")
    builder.add_edge("workflow_title", "classify_result")
    builder.add_edge("classify_result", "verification_router")
    builder.add_edge("skip_node", "verification_router")
    builder.add_edge("aggregate_results", END)

    return builder
