"""Verification workflows: DOI, URL, and title-search."""
from __future__ import annotations

import json
from typing import Optional

from pydantic import BaseModel, Field

import config
from graph.llm import LLMJSONError, llm_json_call
from graph.state import GraphState, Pending, Reference
from services.external_apis import (
    ExternalAPIError,
    fetch_crossref_metadata,
    normalize_crossref,
)
from services.title_search import gather_title_candidates
from services.url_fetcher import URLFetchError, fetch_url_metadata


async def doi_workflow(state: GraphState) -> dict:
    ref = state["raw_references"][state["current_index"]]
    doi = (ref.doi or "").strip()
    try:
        message = await fetch_crossref_metadata(doi)
    except ExternalAPIError as e:
        return {
            "pending": Pending(
                workflow="doi",
                found_metadata=None,
                discrepancies=[],
                confidence=0.0,
            ),
            "errors": [f"DOI-Workflow für {doi}: {e}"],
        }

    if message is None:
        return {
            "pending": Pending(
                workflow="doi",
                found_metadata=None,
                discrepancies=[f"DOI {doi} bei CrossRef nicht auffindbar."],
                confidence=0.0,
            )
        }

    normalized = normalize_crossref(message)
    return {
        "pending": Pending(
            workflow="doi",
            found_metadata=normalized,
            discrepancies=_deterministic_doi_checks(ref, normalized),
            confidence=1.0,
        )
    }


def _deterministic_doi_checks(ref: Reference, found: dict) -> list[str]:
    """Cheap pre-LLM checks. Keep conservative — false positives here
    cost the user trust. Semantic checks (title equivalence, author
    match across notations) are left to the LLM."""
    out: list[str] = []
    if ref.year and found.get("year") and ref.year != found["year"]:
        out.append(f"Jahr unterschiedlich: {ref.year} vs. {found['year']}")
    return out


# ---------------------------------------------------------------------------
# Workflow B: URL / Handle
# ---------------------------------------------------------------------------

async def url_workflow(state: GraphState) -> dict:
    """Fetch the URL, extract page metadata (OG/JSON-LD/citation_*),
    and hand off to classify_result for the LLM-based comparison."""
    ref = state["raw_references"][state["current_index"]]
    url = (ref.url or "").strip()

    try:
        metadata = await fetch_url_metadata(url)
    except URLFetchError as e:
        return {
            "pending": Pending(
                workflow="url",
                found_metadata=None,
                discrepancies=[f"URL nicht erreichbar: {e}"],
                confidence=0.0,
            ),
            "errors": [f"URL-Workflow für {url}: {e}"],
        }

    if metadata is None:
        return {
            "pending": Pending(
                workflow="url",
                found_metadata=None,
                discrepancies=[f"URL liefert kein abrufbares Dokument: {url}"],
                confidence=0.0,
            )
        }

    return {
        "pending": Pending(
            workflow="url",
            found_metadata=metadata,
            discrepancies=_deterministic_url_checks(ref, metadata),
            confidence=1.0,
        )
    }


def _deterministic_url_checks(ref: Reference, found: dict) -> list[str]:
    out: list[str] = []
    if ref.year and found.get("year") and ref.year != found["year"]:
        out.append(f"Jahr unterschiedlich: {ref.year} vs. {found['year']}")
    return out


# ---------------------------------------------------------------------------
# Workflow C: title-search (Semantic Scholar + OpenAlex + arXiv → LLM picks one)
# ---------------------------------------------------------------------------

class _PickResult(BaseModel):
    best_match_index: Optional[int] = None
    confidence: float = Field(ge=0.0, le=1.0)
    discrepancies: list[str] = Field(default_factory=list)
    reasoning: str = ""


_PICK_SYSTEM_PROMPT = (
    "Du bist ein akademischer Quellenprüfer.\n"
    "Antworte AUSSCHLIESSLICH mit JSON. Kein Markdown, keine Erklärung außerhalb."
)

_PICK_USER_TEMPLATE = """Wähle aus den Suchtreffern denjenigen, der am besten zur angegebenen Referenz passt.
Berücksichtige Titel (semantisch, nicht zeichengenau), Autoren und Jahr.
Wenn keiner überzeugt, gib best_match_index = null zurück.

Zu prüfende Referenz:
{reference_json}

Suchtreffer (Index, Quelle, Titel, Autoren, Jahr, DOI):
{candidates_block}

Antworte als JSON-Objekt:
{{ "best_match_index": int oder null,
   "confidence": float zwischen 0.0 und 1.0,
   "discrepancies": [...],
   "reasoning": "ein kurzer Satz auf Deutsch" }}"""


async def title_search_workflow(state: GraphState) -> dict:
    ref = state["raw_references"][state["current_index"]]
    title = (ref.title or "").strip()

    if not title:
        return {
            "pending": Pending(
                workflow="title_search",
                found_metadata=None,
                discrepancies=["Kein Titel vorhanden — Titelsuche nicht möglich."],
                confidence=0.0,
            )
        }

    candidates = await gather_title_candidates(title, ref.ref_type)
    if not candidates:
        return {
            "pending": Pending(
                workflow="title_search",
                found_metadata=None,
                discrepancies=["Keine Treffer in Semantic Scholar / OpenAlex / arXiv."],
                confidence=0.0,
            )
        }

    try:
        pick = await _pick_best_candidate(ref, candidates)
    except LLMJSONError as e:
        return {
            "pending": Pending(
                workflow="title_search",
                found_metadata=None,
                discrepancies=[f"LLM-Auswahl fehlgeschlagen: {e}"],
                confidence=0.0,
            ),
            "errors": [f"Titelsuche-Auswahl: {e}"],
        }

    if (
        pick.best_match_index is None
        or pick.best_match_index < 0
        or pick.best_match_index >= len(candidates)
        or pick.confidence < config.FUZZY_MATCH_THRESHOLD
    ):
        return {
            "pending": Pending(
                workflow="title_search",
                found_metadata=None,
                discrepancies=pick.discrepancies + [
                    f"Kein Treffer mit Konfidenz ≥ {config.FUZZY_MATCH_THRESHOLD:.2f}."
                ],
                confidence=pick.confidence,
            )
        }

    best = candidates[pick.best_match_index]
    return {
        "pending": Pending(
            workflow="title_search",
            found_metadata=best,
            discrepancies=pick.discrepancies,
            confidence=pick.confidence,
        )
    }


async def _pick_best_candidate(
    ref: Reference, candidates: list[dict]
) -> _PickResult:
    block_lines = []
    for idx, c in enumerate(candidates):
        authors = "; ".join(c.get("authors") or []) or "—"
        block_lines.append(
            f"[{idx}] {c.get('_source', '?')} | "
            f"Titel: {c.get('title') or '—'} | "
            f"Autoren: {authors} | "
            f"Jahr: {c.get('year') or '—'} | "
            f"DOI: {c.get('doi') or '—'}"
        )

    return await llm_json_call(
        _PICK_SYSTEM_PROMPT,
        _PICK_USER_TEMPLATE.format(
            reference_json=ref.model_dump_json(),
            candidates_block="\n".join(block_lines),
        ),
        _PickResult,
    )
