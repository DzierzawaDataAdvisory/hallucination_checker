"""LangGraph state schema and the Pydantic models that flow through it."""
from __future__ import annotations

import operator
from typing import Annotated, Literal, Optional, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator


RefType = Literal["article", "book", "website", "conference", "unknown"]
Status = Literal["verified", "mismatch", "not_found", "skipped"]
WorkflowName = Literal["doi", "url", "title_search", "none"]

# LLMs invent plausible-but-off-enum ref_type values ("journal", "webpage") —
# and one bad enum on one reference would fail the whole extraction batch and
# burn an expensive retry. Map the common synonyms, default the rest.
_REF_TYPE_SYNONYMS = {
    "journal": "article",
    "journal-article": "article",
    "journalarticle": "article",
    "paper": "article",
    "preprint": "article",
    "proceedings": "conference",
    "inproceedings": "conference",
    "conference-paper": "conference",
    "webpage": "website",
    "web": "website",
    "online": "website",
    "monograph": "book",
    "buch": "book",
}
_VALID_REF_TYPES = {"article", "book", "website", "conference", "unknown"}


def coerce_ref_type(value: object) -> str:
    """Normalize an LLM-emitted ref_type to the RefType enum (never raises)."""
    if not isinstance(value, str):
        return "unknown"
    s = value.strip().lower()
    if s in _VALID_REF_TYPES:
        return s
    return _REF_TYPE_SYNONYMS.get(s, "unknown")


class Reference(BaseModel):
    """A single citation as extracted from the document."""

    # LLMs routinely emit numeric-looking fields (volume, pages) as JSON ints.
    # Coerce them to str instead of failing the whole batch on a type error —
    # otherwise a single int `volume` discards every reference in the response.
    model_config = ConfigDict(coerce_numbers_to_str=True)

    _coerce_ref_type = field_validator("ref_type", mode="before")(coerce_ref_type)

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
    # Position of this reference in the document's bibliography. References are
    # verified concurrently (Send fan-out), so results arrive out of order; the
    # `results` reducer sorts on this to restore document order for the report.
    source_index: Optional[int] = None


class Pending(BaseModel):
    """Workflow output handed to the classifier. Threaded as a LOCAL value
    inside `verify_one` — deliberately NOT a graph channel, because under the
    Send fan-out multiple references are verified in the same super-step and a
    single shared `pending` slot would raise InvalidUpdateError on concurrent
    writes. The Pydantic model stays as the workflow → classify contract."""

    workflow: WorkflowName
    found_metadata: Optional[dict] = None
    discrepancies: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    # Steps the workflow performed (API calls, candidate counts, picks).
    # Carried over into VerificationResult.trace by classify_result.
    trace: list[str] = Field(default_factory=list)


def _merge_results(
    existing: list[VerificationResult], new: list[VerificationResult]
) -> list[VerificationResult]:
    """Reducer for the `results` channel.

    References fan out to concurrent `verify_one` workers whose writes land in
    completion order, not document order. We accumulate (like `operator.add`)
    and then stable-sort by `source_index` so the report lists sources in the
    order they appear in the bibliography. Results without a `source_index`
    (e.g. hand-built in tests) sort last while keeping their insertion order.
    """
    combined = list(existing) + list(new)
    return sorted(
        combined,
        key=lambda r: (
            getattr(r, "source_index", None) is None,
            getattr(r, "source_index", None) or 0,
        ),
    )


class GraphState(TypedDict, total=False):
    docx_path: str
    literature_text: str
    raw_references: list[Reference]
    results: Annotated[list[VerificationResult], _merge_results]
    errors: Annotated[list[str], operator.add]
    # Vestigial cursor from the old sequential loop: `extract_references` sets it
    # to 0 and nothing advances it under the fan-out. Kept only so the input
    # schema and legacy readers stay stable; progress is derived from
    # len(results) instead. (`verify_one` passes its own current_index=0 in a
    # local mini-state to the per-ref functions — that is not this channel.)
    current_index: int
    summary: Optional[dict]
    # Snapshot of the runtime config (model, thresholds, …) taken at the
    # end of the run so the report is reproducible even if env vars change.
    run_config: Optional[dict]
    # Phase timings for this run (services/timing.py). Absent when no collector
    # was installed — see aggregate_results.
    timings: Optional[dict]
