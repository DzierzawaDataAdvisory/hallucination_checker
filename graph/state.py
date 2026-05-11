"""LangGraph state schema and the Pydantic models that flow through it."""
from __future__ import annotations

import operator
from typing import Annotated, Literal, Optional, TypedDict

from pydantic import BaseModel, Field


RefType = Literal["article", "book", "website", "conference", "unknown"]
Status = Literal["verified", "mismatch", "not_found", "skipped"]
WorkflowName = Literal["doi", "url", "title_search", "none"]


class Reference(BaseModel):
    """A single citation as extracted from the document."""

    raw_text: str
    authors: list[str] = Field(default_factory=list)
    title: Optional[str] = None
    year: Optional[int] = None
    doi: Optional[str] = None
    url: Optional[str] = None
    journal: Optional[str] = None
    volume: Optional[str] = None
    pages: Optional[str] = None
    publisher: Optional[str] = None
    isbn: Optional[str] = None
    ref_type: RefType = "unknown"


class VerificationResult(BaseModel):
    """Outcome of verifying one reference."""

    reference: Reference
    status: Status
    confidence: float
    workflow_used: WorkflowName
    found_metadata: Optional[dict] = None
    discrepancies: list[str] = Field(default_factory=list)
    reasoning: str = ""
    # Human-readable step log for this reference, surfaced in the report so
    # reviewers can audit *why* the system reached its verdict.
    trace: list[str] = Field(default_factory=list)


class Pending(BaseModel):
    """Workflow output handed to classify_result. Cleared per reference."""

    workflow: WorkflowName
    found_metadata: Optional[dict] = None
    discrepancies: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    # Steps the workflow performed (API calls, candidate counts, picks).
    # Carried over into VerificationResult.trace by classify_result.
    trace: list[str] = Field(default_factory=list)


class GraphState(TypedDict, total=False):
    docx_path: str
    literature_text: str
    raw_references: list[Reference]
    results: Annotated[list[VerificationResult], operator.add]
    errors: Annotated[list[str], operator.add]
    current_index: int
    pending: Optional[Pending]
    summary: Optional[dict]
    # Snapshot of the runtime config (model, thresholds, …) taken at the
    # end of the run so the report is reproducible even if env vars change.
    run_config: Optional[dict]
