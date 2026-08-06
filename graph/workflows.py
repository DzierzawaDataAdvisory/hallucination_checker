"""Verification workflows: DOI, URL, and title-search."""
from __future__ import annotations

import json
import logging
from typing import Optional
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

import config
from graph.llm import LLMJSONError, llm_json_call
from graph.state import GraphState, Pending, Reference
from services.candidate_match import dedupe_candidates, pick_unambiguous, title_ratio
from services.external_apis import (
    ExternalAPIError,
    fetch_crossref_metadata,
    normalize_crossref,
    normalize_doi,
)
from services.lookup import doi_repair_variants, host_repair_variants, host_resolves
from services.timing import count as count_event, timed
from services.title_search import gather_title_candidates
from services.url_fetcher import URLFetchError, fetch_url_metadata


log = logging.getLogger("referenzpruefer.workflows")


async def doi_workflow(state: GraphState) -> dict:
    ref = state["raw_references"][state["current_index"]]
    idx = state["current_index"]
    raw = ref.doi or ""
    doi = normalize_doi(raw)
    trace: list[str] = []
    if doi != raw.strip():
        trace.append(f"DOI normalisiert: {raw!r} → {doi!r}")
    trace.append(f"DOI-Workflow gestartet (DOI: {doi})")
    log.info("ref %d: DOI workflow — raw=%r normalized=%s", idx, raw, doi)

    if not doi.startswith("10."):
        trace.append(
            f"DOI {doi!r} entspricht nicht dem Muster 10.<Prefix>/… — Abbruch ohne Abruf."
        )
        log.info("ref %d: DOI %r is not a valid identifier — skipping fetch", idx, doi)
        return {
            "pending": Pending(
                workflow="doi",
                found_metadata=None,
                discrepancies=[f"DOI {doi!r} ist kein gültiger Identifier."],
                confidence=0.0,
                trace=trace,
            )
        }
    try:
        message = await fetch_crossref_metadata(doi)
    except ExternalAPIError as e:
        trace.append(f"CrossRef-Abruf fehlgeschlagen: {e}")
        log.warning("ref %d: CrossRef transport error — %s", idx, e)
        return {
            "pending": Pending(
                workflow="doi",
                found_metadata=None,
                discrepancies=[],
                confidence=0.0,
                trace=trace,
            ),
            "errors": [f"DOI-Workflow für {doi}: {e}"],
        }

    if message is None and config.REPAIR_IDENTIFIERS:
        # Die PDF-Silbentrennung verschluckt den Bindestrich im DOI
        # ("…/s12525021-00475-2"). Jede Variante ist ein eigener Abruf,
        # deshalb nur bei einem 404 und gedeckelt.
        for variant in doi_repair_variants(doi):
            try:
                message = await fetch_crossref_metadata(variant)
            except ExternalAPIError:
                break
            if message is not None:
                trace.append(f"DOI repariert: {doi} → {variant}")
                log.info("ref %d: DOI repaired %s → %s", idx, doi, variant)
                doi = variant
                break

    if message is None:
        trace.append("CrossRef: DOI nicht auffindbar (HTTP 404)")
        log.info("ref %d: CrossRef 404 for doi=%s", idx, doi)
        return {
            "pending": Pending(
                workflow="doi",
                found_metadata=None,
                discrepancies=[f"DOI {doi} bei CrossRef nicht auffindbar."],
                confidence=0.0,
                trace=trace,
            )
        }

    normalized = normalize_crossref(message)
    discrepancies = _deterministic_doi_checks(ref, normalized)
    trace.append(
        f"CrossRef-Treffer: Titel={normalized.get('title') or '—'} · "
        f"Jahr={normalized.get('year') or '—'} · "
        f"Autoren={len(normalized.get('authors') or [])}"
    )
    if discrepancies:
        trace.append(f"Deterministische Vorprüfung meldet: {'; '.join(discrepancies)}")
    log.info(
        "ref %d: CrossRef hit — title=%r year=%s discrepancies=%d",
        idx, normalized.get("title"), normalized.get("year"), len(discrepancies),
    )
    return {
        "pending": Pending(
            workflow="doi",
            found_metadata=normalized,
            discrepancies=discrepancies,
            confidence=1.0,
            trace=trace,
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
    idx = state["current_index"]
    url = (ref.url or "").strip()
    trace = [f"URL-Workflow gestartet (URL: {url})"]
    log.info("ref %d: URL workflow — url=%s", idx, url)

    try:
        metadata = await fetch_url_metadata(url)
    except URLFetchError as e:
        # Derselbe Schaden wie beim DOI, nur in der Adresse: aus
        # "dbs.uni-leipzig.de" wurde beim Umbruch "dbs.unileipzig.de".
        # Probiert werden nur Varianten, deren Hostname überhaupt auflöst.
        metadata, url = await _retry_with_repaired_host(url, trace, idx)
        if metadata is None:
            trace.append(f"URL-Abruf fehlgeschlagen: {e}")
            log.warning("ref %d: URL transport error — %s", idx, e)
            return {
                "pending": Pending(
                    workflow="url",
                    found_metadata=None,
                    discrepancies=[f"URL nicht erreichbar: {e}"],
                    confidence=0.0,
                    trace=trace,
                ),
                "errors": [f"URL-Workflow für {url}: {e}"],
            }

    if metadata is None:
        trace.append("URL liefert kein abrufbares Dokument (4xx)")
        log.info("ref %d: URL 4xx — %s", idx, url)
        return {
            "pending": Pending(
                workflow="url",
                found_metadata=None,
                discrepancies=[f"URL liefert kein abrufbares Dokument: {url}"],
                confidence=0.0,
                trace=trace,
            )
        }

    discrepancies = _deterministic_url_checks(ref, metadata)
    trace.append(
        f"Seitenmetadaten extrahiert: Titel={metadata.get('title') or '—'} · "
        f"Jahr={metadata.get('year') or '—'} · "
        f"Autoren={len(metadata.get('authors') or [])} · "
        f"DOI={metadata.get('doi') or '—'}"
    )
    if discrepancies:
        trace.append(f"Deterministische Vorprüfung meldet: {'; '.join(discrepancies)}")
    log.info(
        "ref %d: URL parsed — title=%r year=%s discrepancies=%d",
        idx, metadata.get("title"), metadata.get("year"), len(discrepancies),
    )
    return {
        "pending": Pending(
            workflow="url",
            found_metadata=metadata,
            discrepancies=discrepancies,
            confidence=1.0,
            trace=trace,
        )
    }


async def _retry_with_repaired_host(
    url: str, trace: list[str], idx: int
) -> tuple[Optional[dict], str]:
    """Den Abruf mit reparierten Hostnamen wiederholen. (Metadaten, Adresse)."""
    if not config.REPAIR_IDENTIFIERS:
        return None, url
    for variant in host_repair_variants(url):
        host = urlsplit(variant).hostname or ""
        if not await host_resolves(host):
            continue
        try:
            metadata = await fetch_url_metadata(variant)
        except URLFetchError:
            continue
        if metadata:
            trace.append(f"Adresse repariert: {url} → {variant}")
            log.info("ref %d: host repaired %s → %s", idx, url, variant)
            return metadata, variant
    return None, url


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

Autoren-Vergleich (das Dokument folgt APA7): Ein abgekürzter Vorname ("Müller, A.")
und der ausgeschriebene ("Müller, Anna") sind DIESELBE Person — keine Abweichung.
Ebenso keine Abweichung: mit "et al." gekürzte Listen, abweichende Reihenfolge,
diakritische Zeichen. Nur ein anderer Nachname oder ein falscher Initial zählt als
Abweichung — nimm solche Formatunterschiede NICHT in "discrepancies" auf.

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
    idx = state["current_index"]
    title = (ref.title or "").strip()
    trace = [f"Titelsuche-Workflow gestartet (Titel: {title!r}, Typ: {ref.ref_type})"]
    log.info("ref %d: title search — title=%r type=%s", idx, title, ref.ref_type)

    if not title:
        trace.append("Kein Titel vorhanden — Abbruch.")
        return {
            "pending": Pending(
                workflow="title_search",
                found_metadata=None,
                discrepancies=["Kein Titel vorhanden — Titelsuche nicht möglich."],
                confidence=0.0,
                trace=trace,
            )
        }

    with timed("http:candidates"):
        candidates = await gather_title_candidates(title, ref.ref_type)
    by_source: dict[str, int] = {}
    for c in candidates:
        by_source[c.get("_source") or "?"] = by_source.get(c.get("_source") or "?", 0) + 1
    trace.append(
        "Kandidaten gesammelt: " + (
            ", ".join(f"{src}={n}" for src, n in sorted(by_source.items()))
            if by_source else "keine"
        )
    )
    log.info("ref %d: title search → %d candidates (%s)", idx, len(candidates), by_source)

    if not candidates:
        return {
            "pending": Pending(
                workflow="title_search",
                found_metadata=None,
                discrepancies=["Keine Treffer in Semantic Scholar / OpenAlex / arXiv."],
                confidence=0.0,
                trace=trace,
            )
        }

    # Duplicates are routine (CrossRef repeats works, OpenAlex and CrossRef
    # overlap) and each one ties the deterministic gate's margin, forcing an
    # LLM call to choose between two identical records.
    n_raw = len(candidates)
    candidates = dedupe_candidates(candidates)
    if len(candidates) < n_raw:
        trace.append(
            f"{n_raw - len(candidates)} doppelte Kandidaten zusammengefasst "
            f"({len(candidates)} verbleiben)."
        )

    pick = _deterministic_pick(ref, candidates)
    if pick is not None:
        count_event("gate:pick")
        trace.append(
            f"Deterministisch gewählt: Kandidat [{pick.best_match_index}], "
            f"Titelähnlichkeit {pick.confidence:.2f} — kein LLM-Call nötig."
        )
        log.info(
            "ref %d: deterministic pick idx=%d ratio=%.2f",
            idx, pick.best_match_index, pick.confidence,
        )
    else:
        try:
            pick = await _pick_best_candidate(ref, candidates)  # label: "pick"
        except LLMJSONError as e:
            trace.append(f"LLM-Auswahl fehlgeschlagen: {e}")
            log.warning("ref %d: title-search LLM pick failed — %s", idx, e)
            return {
                "pending": Pending(
                    workflow="title_search",
                    found_metadata=None,
                    discrepancies=[f"LLM-Auswahl fehlgeschlagen: {e}"],
                    confidence=0.0,
                    trace=trace,
                ),
                "errors": [f"Titelsuche-Auswahl: {e}"],
            }

        trace.append(
            f"LLM-Auswahl: best_match_index={pick.best_match_index}, "
            f"Konfidenz={pick.confidence:.2f} — {pick.reasoning or '—'}"
        )

    if (
        pick.best_match_index is None
        or pick.best_match_index < 0
        or pick.best_match_index >= len(candidates)
        or pick.confidence < config.FUZZY_MATCH_THRESHOLD
    ):
        trace.append(
            f"Kein Treffer mit Konfidenz ≥ {config.FUZZY_MATCH_THRESHOLD:.2f} — "
            "Workflow ohne Match abgeschlossen."
        )
        log.info(
            "ref %d: title-search pick rejected (idx=%s, conf=%.2f)",
            idx, pick.best_match_index, pick.confidence,
        )
        return {
            "pending": Pending(
                workflow="title_search",
                found_metadata=None,
                discrepancies=pick.discrepancies + [
                    f"Kein Treffer mit Konfidenz ≥ {config.FUZZY_MATCH_THRESHOLD:.2f}."
                ],
                confidence=pick.confidence,
                trace=trace,
            )
        }

    best = dict(candidates[pick.best_match_index])
    # Attach the non-chosen candidates so the report can show what else
    # the LLM considered. Without this the reviewer can't second-guess the pick.
    best["_alternates"] = [
        _summarize_candidate(c, i)
        for i, c in enumerate(candidates)
        if i != pick.best_match_index
    ]
    trace.append(
        f"Gewählt: [{pick.best_match_index}] {best.get('_source', '?')} — "
        f"{best.get('title') or '—'}"
    )
    log.info(
        "ref %d: title-search picked idx=%d source=%s title=%r conf=%.2f",
        idx, pick.best_match_index, best.get("_source"), best.get("title"), pick.confidence,
    )

    best = await _enrich_from_crossref(best, idx, trace)

    return {
        "pending": Pending(
            workflow="title_search",
            found_metadata=best,
            discrepancies=pick.discrepancies,
            confidence=pick.confidence,
            trace=trace,
        )
    }


async def _enrich_from_crossref(best: dict, idx: int, trace: list[str]) -> dict:
    """Upgrade a chosen title-search candidate to CrossRef's authoritative
    record via a DOI lookup.

    Search hits from Semantic Scholar / OpenAlex / arXiv often carry thin or
    abbreviated metadata (truncated authors, abbreviated venue, online-first
    year, no publisher), which makes `classify_result` report false
    discrepancies. When the pick has a DOI we fetch the canonical CrossRef
    record and overlay its non-empty fields. Skipped when the pick already came
    from CrossRef search (nothing to gain) or has no resolvable DOI. Lookup
    failures are non-fatal — the original candidate is kept.
    """
    if best.get("_source") == "crossref":
        return best
    doi = normalize_doi(best.get("doi") or "")
    if not doi.startswith("10."):
        return best

    try:
        message = await fetch_crossref_metadata(doi)
    except ExternalAPIError as e:
        trace.append(f"CrossRef-Nachladung übersprungen (Abruf fehlgeschlagen): {e}")
        log.info("ref %d: crossref enrichment failed for doi=%s — %s", idx, doi, e)
        return best
    if not message:
        trace.append(f"CrossRef-Nachladung: DOI {doi} nicht auflösbar — Kandidat unverändert.")
        return best

    authoritative = normalize_crossref(message)
    enriched = dict(best)
    enriched.update({k: v for k, v in authoritative.items() if v is not None})
    trace.append(
        f"Metadaten via CrossRef-DOI-Lookup ({doi}) angereichert "
        f"(Quelle: {best.get('_source', '?')} → crossref)."
    )
    log.info("ref %d: enriched pick from crossref doi=%s", idx, doi)
    return enriched


def _summarize_candidate(c: dict, idx: int) -> dict:
    """Compact, JSON-friendly view of an alternative candidate for the report."""
    return {
        "index": idx,
        "source": c.get("_source"),
        "title": c.get("title"),
        "authors": c.get("authors") or [],
        "year": c.get("year"),
        "doi": c.get("doi"),
        "url": c.get("url"),
    }


def _deterministic_pick(
    ref: Reference, candidates: list[dict]
) -> Optional[_PickResult]:
    """The non-LLM sibling of `_pick_best_candidate`: settle the choice by
    title similarity when exactly one candidate stands out, otherwise hand the
    decision back to the model.

    Returns None on every unclear case — nothing here guesses. A wrong pick
    would still be caught downstream (`classify_result` compares the chosen
    metadata against the reference), but the point of the gate is that it only
    fires where there is nothing left to decide.
    """
    if not config.DETERMINISTIC_PICK:
        return None
    title = ref.title or ""
    index = pick_unambiguous(
        title,
        candidates,
        threshold=config.PICK_MATCH_RATIO,
        margin=config.PICK_MATCH_MARGIN,
    )
    if index is None:
        return None
    return _PickResult(
        best_match_index=index,
        confidence=title_ratio(title, str(candidates[index].get("title") or "")),
        discrepancies=[],
        reasoning="Deterministisch gewählt: Titel stimmt eindeutig überein.",
    )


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
        label="pick",
    )
