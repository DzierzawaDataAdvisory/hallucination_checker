"""LangGraph nodes: parsing, extraction, routing, classification, aggregation."""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Optional

from langgraph.types import Send
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

import config
from graph.llm import LLMJSONError, llm_json_call
from graph.state import (
    GraphState,
    Pending,
    Reference,
    RefType,
    VerificationResult,
    coerce_ref_type,
)
from graph.workflows import doi_workflow, title_search_workflow, url_workflow
from services.candidate_match import verify_identified_match, verify_match
from services.document_intake import DocumentReadError, read_document
from services.document_parser import extract_bibliography
from services.entry_parser import ParsedEntry, normalize_bibliography, parse_bibliography
from services.ref_splitter import MIN_ENTRIES, chunk_entries, split_entries
from services.timing import count as count_event, snapshot as timing_snapshot
from services.toc_locator import TocLookupError, extract_bibliography_markdown


log = logging.getLogger("referenzpruefer.nodes")


# ---------------------------------------------------------------------------
# parse_docx
# ---------------------------------------------------------------------------

def _bibliography_text(path: str) -> str:
    """Den Literaturverzeichnis-Text holen — bevorzugt über das
    Inhaltsverzeichnis.

    Der Weg über das Inhaltsverzeichnis (Eintrag finden → Seitenbereich →
    nur diese Seiten rendern) schneidet das Verzeichnis exakt zu und glättet
    es anschliessend zu einem Eintrag pro Zeile. Der alte Weg sucht die
    Überschrift im Fliesstext und liest bis zum Dokumentende; er bleibt als
    Rückfallebene, denn nicht jede Arbeit hat ein auswertbares
    Inhaltsverzeichnis (und eine .docx trägt ihre Seitenzahlen gar nicht im
    Text).
    """
    if config.BIBLIOGRAPHY_VIA_TOC and path.lower().endswith(".pdf"):
        try:
            document = read_document(path)
            extract = extract_bibliography_markdown(path, document)
            text = normalize_bibliography(extract.markdown)
            log.info(
                "parse_docx: bibliography via TOC — %r, pages %s–%s (PDF %d–%d)",
                extract.page_range.entry.title,
                extract.page_range.start_label,
                extract.page_range.end_label or "Ende",
                extract.pdf_start + 1, extract.pdf_end + 1,
            )
            return text
        except (DocumentReadError, TocLookupError) as e:
            log.info("parse_docx: TOC route unusable (%s) — falling back", e)
    return extract_bibliography(path)


async def parse_docx(state: GraphState) -> dict:
    # docx/pdf parsing is synchronous I/O; offload so it doesn't block the
    # event loop on large theses. `docx_path` may point at a .docx or .pdf;
    # the dispatcher picks the parser by extension (name kept for historical
    # reasons / state-schema stability).
    text = await asyncio.to_thread(_bibliography_text, state["docx_path"])
    log.info(
        "parse_docx: %d chars extracted from %s",
        len(text), state["docx_path"],
    )
    return {"literature_text": text}


# ---------------------------------------------------------------------------
# extract_references
# ---------------------------------------------------------------------------

EXTRACT_SYSTEM_PROMPT = (
    "Du bist ein präziser Bibliografie-Parser.\n"
    "Antworte AUSSCHLIESSLICH mit einem JSON-Array.\n"
    "Kein erklärender Text, keine Markdown-Blöcke, keine Code-Fences.\n"
    "Erfinde keine Werte: wenn ein Feld nicht klar im Text steht, setze es auf null."
)

EXTRACT_USER_TEMPLATE = """Extrahiere alle Literaturangaben aus folgendem Text.
Für jede Angabe erzeuge ein JSON-Objekt mit den Feldern:
  raw_text, authors (Liste von Strings), title, year (int), doi, url,
  journal, volume, pages, publisher, isbn, ref_type.

ref_type ist genau einer dieser Werte: "article", "book", "website", "conference", "unknown".

Setze unbekannte Felder auf null. Gib das Ergebnis als JSON-Array zurück.

TEXT:
{literature_text}"""


_REFERENCES_ADAPTER = TypeAdapter(list[Reference])


# Chunked extraction: entries are pre-split deterministically (ref_splitter),
# so the LLM no longer echoes raw_text — that echo was ~half the output tokens
# of the old whole-bibliography call. Instead each object names its source
# entry by number and raw_text is attached from the input afterwards.
EXTRACT_CHUNK_USER_TEMPLATE = """Unten stehen nummerierte Literatureinträge ([N] = Eintragsnummer).
Extrahiere aus JEDEM Eintrag die Literaturangabe als JSON-Objekt mit den Feldern:
  entry (int — die Eintragsnummer), authors (Liste von Strings), title, year (int),
  doi, url, journal, volume, pages, publisher, isbn, ref_type.

ref_type ist genau einer dieser Werte: "article", "book", "website", "conference", "unknown".
Setze unbekannte Felder auf null. Erfinde keine Werte.
Enthält ein Eintrag ausnahmsweise mehrere Literaturangaben, erzeuge mehrere Objekte
mit derselben entry-Nummer. Gib das Ergebnis als JSON-Array zurück.

EINTRÄGE:
{entries_block}"""


class _ChunkRef(BaseModel):
    """One extracted reference in the chunked format: `Reference` minus
    raw_text (reattached from the source entry) plus the entry number."""

    model_config = ConfigDict(coerce_numbers_to_str=True)

    _coerce_ref_type = field_validator("ref_type", mode="before")(coerce_ref_type)

    entry: int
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


_CHUNK_REFS_ADAPTER = TypeAdapter(list[_ChunkRef])


async def _extract_chunk(
    chunk: list[tuple[int, str]], sem: asyncio.Semaphore
) -> tuple[list[Reference], str | None]:
    """Extract one chunk of numbered entries. Returns (refs, error) — a failed
    chunk reports an error string instead of aborting the whole extraction."""
    entry_texts = dict(chunk)
    block = "\n".join(f"[{i}] {text}" for i, text in chunk)
    async with sem:
        try:
            parsed = await llm_json_call(
                EXTRACT_SYSTEM_PROMPT,
                EXTRACT_CHUNK_USER_TEMPLATE.format(entries_block=block),
                _CHUNK_REFS_ADAPTER,
                label="extract",
            )
        except LLMJSONError as e:
            first, last = chunk[0][0], chunk[-1][0]
            log.warning("extract chunk [%d..%d] failed: %s", first, last, e)
            return [], f"Extraktion der Einträge {first + 1}–{last + 1} fehlgeschlagen: {e}"
    refs: list[Reference] = []
    for item in sorted(parsed, key=lambda p: p.entry):
        raw = entry_texts.get(item.entry)
        if raw is None:
            log.warning(
                "extract chunk: LLM referenced unknown entry %d — using title as raw_text",
                item.entry,
            )
            raw = item.title or "—"
        refs.append(
            Reference(raw_text=raw, **item.model_dump(exclude={"entry"}))
        )
    return refs, None


def reference_from_parsed(entry: ParsedEntry | dict) -> Reference:
    """Einen deterministisch geparsten Eintrag in das Graph-Modell überführen.

    Öffentlich, weil auch scripts/run_pipeline.py denselben Übergang braucht —
    zwei Kopien dieser Feldzuordnung würden beim ersten Feldwechsel auseinander
    laufen.
    """
    data = entry if isinstance(entry, dict) else entry.to_dict()
    return Reference(
        raw_text=data["raw_text"],
        authors=data.get("authors") or [],
        title=data.get("title"),
        year=data.get("year"),
        doi=data.get("doi"),
        url=data.get("url"),
        journal=data.get("journal"),
        volume=data.get("volume"),
        pages=data.get("pages"),
        publisher=data.get("publisher"),
        ref_type=data.get("ref_type") or "unknown",
    )


async def _extract_deterministic(text: str) -> Optional[tuple[list[Reference], list[str]]]:
    """Das Verzeichnis mit Mustern zerlegen; None, wenn das nicht trägt.

    Was die Muster sicher zerlegen, kostet kein Modell. Für die Einträge mit
    `needs_llm` (typischerweise Sammelwerksbeiträge und unvollständige
    Angaben) läuft die bisherige Chunk-Extraktion weiter — aber nur für sie,
    und sie landen wieder an ihrer ursprünglichen Stelle, damit die Reihenfolge
    im Bericht die des Dokuments bleibt.
    """
    parsed = parse_bibliography(text)
    if len(parsed) < MIN_ENTRIES:
        log.info(
            "extract_references: deterministic parse yielded %d entries — too "
            "few, using the LLM extractor for everything", len(parsed),
        )
        return None

    by_index: dict[int, list[Reference]] = {}
    open_entries: list[tuple[int, str]] = []
    for i, entry in enumerate(parsed):
        if entry.needs_llm:
            open_entries.append((i, entry.raw_text))
        else:
            by_index[i] = [reference_from_parsed(entry)]
            count_event("gate:extract")

    errors: list[str] = []
    orphans: list[Reference] = []
    if open_entries:
        chunks = chunk_entries(
            [text for _, text in open_entries], config.EXTRACT_CHUNK_CHARS
        )
        sem = asyncio.Semaphore(config.VERIFY_CONCURRENCY)
        outcomes = await asyncio.gather(*(_extract_chunk(c, sem) for c in chunks))
        errors = [err for _, err in outcomes if err]
        # Zurückgeordnet wird über den Rohtext, nicht über die Position:
        # `chunk_entries` nummeriert die *offenen* Einträge neu, und ein
        # geklebter Eintrag kann zwei Referenzen ergeben.
        global_of = {text: index for index, text in open_entries}
        for chunk_refs, _ in outcomes:
            for ref in chunk_refs:
                index = global_of.get(ref.raw_text)
                if index is None:
                    orphans.append(ref)
                else:
                    by_index.setdefault(index, []).append(ref)

    # Ein Eintrag, den auch das Modell nicht zerlegen konnte, geht nicht
    # verloren: er wandert als Rohtext weiter und wird später als
    # 'übersprungen' berichtet.
    resolved: list[Reference] = []
    for i, entry in enumerate(parsed):
        resolved.extend(by_index.get(i) or [Reference(raw_text=entry.raw_text)])
    resolved.extend(orphans)
    log.info(
        "extract_references: %d Einträge deterministisch, %d über das LLM "
        "(Stil: %s)",
        len(parsed) - len(open_entries), len(open_entries),
        parsed[0].style if parsed else "-",
    )
    return resolved, errors


async def extract_references(state: GraphState) -> dict:
    if config.DETERMINISTIC_EXTRACT:
        outcome = await _extract_deterministic(state["literature_text"])
        if outcome is not None:
            refs, errors = outcome
            return _extraction_result(refs, errors)

    entries = split_entries(state["literature_text"])
    errors: list[str] = []
    if entries:
        chunks = chunk_entries(entries, config.EXTRACT_CHUNK_CHARS)
        log.info(
            "extract_references: %d entries → %d chunks (≤%d chars), concurrency=%d",
            len(entries), len(chunks), config.EXTRACT_CHUNK_CHARS,
            config.VERIFY_CONCURRENCY,
        )
        sem = asyncio.Semaphore(config.VERIFY_CONCURRENCY)
        outcomes = await asyncio.gather(*(_extract_chunk(c, sem) for c in chunks))
        refs = [r for chunk_refs, _ in outcomes for r in chunk_refs]
        errors = [err for _, err in outcomes if err]
    else:
        # Text didn't segment (exotic citation style) — old whole-text call.
        log.info("extract_references: text did not segment — single-call fallback")
        user = EXTRACT_USER_TEMPLATE.format(literature_text=state["literature_text"])
        refs = await llm_json_call(
            EXTRACT_SYSTEM_PROMPT, user, _REFERENCES_ADAPTER, label="extract"
        )
    return _extraction_result(refs, errors)


def _extraction_result(refs: list[Reference], errors: list[str]) -> dict:
    by_route = {"doi": 0, "url": 0, "title": 0, "other": 0}
    for r in refs:
        if r.doi:
            by_route["doi"] += 1
        elif r.url:
            by_route["url"] += 1
        elif r.title:
            by_route["title"] += 1
        else:
            by_route["other"] += 1
    log.info(
        "extract_references: %d refs → DOI=%d URL=%d Titel=%d übrig=%d",
        len(refs), by_route["doi"], by_route["url"],
        by_route["title"], by_route["other"],
    )
    out: dict = {"raw_references": refs, "current_index": 0}
    if errors:
        out["errors"] = errors
    return out


# ---------------------------------------------------------------------------
# fan-out: one Send per reference → verify_one (map step of the map-reduce)
# ---------------------------------------------------------------------------

def route_decision(state: GraphState) -> str:
    if state["current_index"] >= len(state["raw_references"]):
        return "done"
    ref = state["raw_references"][state["current_index"]]
    if ref.doi:
        return "doi"
    if ref.url:
        return "url"
    if ref.title:
        return "title"
    return "skip"


def fan_out_references(state: GraphState):
    """Conditional edge after extract_references: emit one `Send('verify_one')`
    per reference so they are verified concurrently (bounded by the run's
    `max_concurrency`). Each Send carries ONLY what the worker needs — the
    reference and its document index — since a Send payload becomes that node's
    complete input (it is not merged with global state). Zero references routes
    straight to aggregate_results so the run still terminates cleanly."""
    refs = state.get("raw_references") or []
    if not refs:
        return ["aggregate_results"]
    return [Send("verify_one", {"ref": ref, "index": i}) for i, ref in enumerate(refs)]


# Route decision → the workflow coroutine that produces `pending`.
_ROUTE_WORKFLOWS = {
    "doi": doi_workflow,
    "url": url_workflow,
    "title": title_search_workflow,
}


async def verify_one(state: dict) -> dict:
    """Verify a single reference end-to-end (route → workflow → classify).

    Invoked once per reference via the Send fan-out, so N of these run
    concurrently. It reuses the existing per-reference functions unchanged by
    handing them a single-reference mini-state (`current_index=0`); the workflow
    output (`pending`) is threaded as a LOCAL value into `classify_result`
    rather than through a shared graph channel, which would race under
    concurrency. Only the reducer-backed channels (`results`, `errors`) are
    returned, so parallel workers never collide on single-value state.
    """
    ref: Reference = state["ref"]
    idx: int = state["index"]
    mini: dict = {"raw_references": [ref], "current_index": 0}

    route = route_decision(mini)  # never "done": mini holds exactly one ref
    errors: list[str] = []
    if route == "skip":
        out = skip_node(mini)
    else:
        wf_out = await _ROUTE_WORKFLOWS[route](mini)
        errors = list(wf_out.get("errors") or [])
        mini["pending"] = wf_out.get("pending")
        out = await classify_result(mini)

    # classify_result / skip_node return a one-element results list plus the
    # now-irrelevant current_index/pending advance — take only the result.
    result = out["results"][0].model_copy(update={"source_index": idx})
    payload: dict = {"results": [result]}
    if errors:
        payload["errors"] = errors
    return payload


# ---------------------------------------------------------------------------
# skip_node — MVP placeholder for refs that would need URL or title workflow
# ---------------------------------------------------------------------------

def skip_node(state: GraphState) -> dict:
    """Used for refs the LLM extracted but that lack DOI, URL, *and* title —
    nothing the metadata APIs can search for."""
    idx = state["current_index"]
    ref = state["raw_references"][idx]
    log.info("ref %d: skip — no searchable fields", idx)
    result = VerificationResult(
        reference=ref,
        status="skipped",
        confidence=0.0,
        workflow_used="none",
        found_metadata=None,
        discrepancies=[],
        reasoning="Keine durchsuchbaren Felder (DOI, URL, Titel) — Quelle übersprungen.",
        trace=[
            "Routing: keine durchsuchbaren Felder (DOI, URL, Titel)",
            "Skip-Node aktiv — keine API-Anfrage, keine LLM-Klassifikation.",
        ],
    )
    return {
        "results": [result],
        "current_index": idx + 1,
        "pending": None,
    }


# ---------------------------------------------------------------------------
# classify_result
# ---------------------------------------------------------------------------

class _Classification(BaseModel):
    status: str
    final_confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str


CLASSIFY_SYSTEM_PROMPT = (
    "Du bist ein akademischer Qualitätsprüfer.\n"
    "Antworte AUSSCHLIESSLICH mit JSON. Kein Markdown, keine Erklärung außerhalb des JSON."
)

CLASSIFY_USER_TEMPLATE = """Vergleiche die im Dokument angegebene Referenz mit den Metadaten der API.

Referenz laut Dokument (JSON):
{reference_json}

Gefundene Metadaten (JSON):
{found_metadata_json}

Vorab-erkannte Abweichungen:
{discrepancies_list}

Konfidenz der Suche: {confidence}

Regeln für den Autoren-Vergleich (das Dokument folgt APA7):
- Autoren gelten als übereinstimmend, wenn Nachname und erster Initial passen.
  Ein abgekürzter Vorname ("Müller, A.") und der ausgeschriebene ("Müller, Anna")
  sind DIESELBE Person — das ist KEINE Abweichung.
- Ebenfalls KEINE Abweichung: mit "et al." oder auf wenige Namen gekürzte
  Autorenlisten (APA7-Konvention), abweichende Reihenfolge, fehlende/zusätzliche
  diakritische Zeichen (é/e, ü/ue), "Nachname, Vorname" vs. "Vorname Nachname".
- Eine ECHTE Autoren-Abweichung liegt nur vor bei einem anderen Nachnamen oder
  einem klar falschen Initial.
Wende dieselbe Toleranz sinngemäß auf Titel (semantisch, nicht zeichengenau) und
Zeitschriftennamen (abgekürzt vs. ausgeschrieben) an.

Klassifiziere das Ergebnis:
- status: "verified" wenn alle wesentlichen Felder (Autoren, Titel, Jahr, ggf. Zeitschrift) übereinstimmen;
          "mismatch" wenn Felder klar abweichen;
          "not_found" wenn die Metadaten keinen sinnvollen Vergleich zulassen.
- final_confidence: float zwischen 0.0 und 1.0
- reasoning: ein kurzer Satz auf Deutsch.

Antworte als JSON-Objekt:
{{ "status": "...", "final_confidence": 0.0, "reasoning": "..." }}"""


_VALID_STATUSES = {"verified", "mismatch", "not_found"}


# --- deterministic pre-classification -------------------------------------
# A clean hit doesn't need an LLM to call it verified: `verify_match`
# (services/candidate_match.py) requires title similarity, an identical year
# and every cited author present in the record, and returns None on anything
# less. The asymmetry is the point — a false "verified" costs the reviewer's
# trust, a false fall-through costs one LLM call.


def _count_signal_fields(meta: Optional[dict]) -> int:
    """Count comparable signals in the found metadata. Title alone is too
    thin to call something verified — we want at least two of the four
    independent fields below."""
    if not meta:
        return 0
    count = 0
    if meta.get("title"):
        count += 1
    if meta.get("year"):
        count += 1
    authors = meta.get("authors")
    if authors and isinstance(authors, list) and any(a for a in authors):
        count += 1
    if meta.get("doi"):
        count += 1
    return count


async def classify_result(state: GraphState) -> dict:
    idx = state["current_index"]
    ref = state["raw_references"][idx]
    pending: Pending | None = state.get("pending")

    if pending is None:
        # Defensive: no workflow ran. Treat as skipped rather than crashing.
        log.warning("ref %d: classify reached without pending — treating as skipped", idx)
        result = VerificationResult(
            reference=ref,
            status="skipped",
            confidence=0.0,
            workflow_used="none",
            found_metadata=None,
            discrepancies=[],
            reasoning="Kein Workflow-Ergebnis vorhanden.",
            trace=["Klassifikator ohne Workflow-Ergebnis aufgerufen — übersprungen."],
        )
        return _advance_with(state, result)

    trace = list(pending.trace)

    if pending.found_metadata is None:
        reasoning = pending.discrepancies[0] if pending.discrepancies else "Keine passenden Metadaten gefunden."
        trace.append(
            "Klassifikator: keine Metadaten → Status not_found, kein LLM-Call."
        )
        log.info("ref %d: classify → not_found (no metadata)", idx)
        result = VerificationResult(
            reference=ref,
            status="not_found",
            confidence=0.0,
            workflow_used=pending.workflow,
            found_metadata=None,
            discrepancies=pending.discrepancies,
            reasoning=reasoning,
            trace=trace,
        )
        return _advance_with(state, result)

    # Zwei Stärken desselben Gates, je nachdem wie der Nachweis gefunden wurde.
    # DOI und zitierte Adresse benennen die Quelle selbst — dort ist die
    # Identität geklärt, bevor verglichen wird, und dünne Metadaten (CrossRef
    # führt bei Konferenzbeiträgen oft nur den Erstautor) sind ein Hinweis,
    # kein Ablehnungsgrund. Ein Suchtreffer aus der Titelsuche muss dagegen
    # erst beweisen, dass er überhaupt die zitierte Quelle ist.
    # Die Lockerung gilt nur, solange überhaupt etwas zu vergleichen da ist:
    # bei einem einzigen Signalfeld (nackte og:title-Seite) bleibt es beim
    # LLM und der nachgelagerten Dünn-Metadaten-Sicherung weiter unten.
    identified = (
        pending.workflow in ("doi", "url")
        and _count_signal_fields(pending.found_metadata) >= 2
    )
    if config.DETERMINISTIC_VERIFY and (identified or not pending.discrepancies):
        if identified:
            verdict = verify_identified_match(
                ref.model_dump(),
                pending.found_metadata,
                threshold=config.VERIFY_MATCH_RATIO,
                source="den DOI" if pending.workflow == "doi" else "die zitierte Adresse",
            )
        else:
            verdict = verify_match(
                ref.model_dump(),
                pending.found_metadata,
                threshold=config.VERIFY_MATCH_RATIO,
            )
        if verdict is not None:
            count_event("gate:classify")
            trace.append(
                "Klassifikator: deterministische Übereinstimmung "
                + ("(Titel, Quelle über Identifier belegt)" if identified
                   else "(Titel + Jahr + alle Autoren)")
                + " — LLM-Vergleich übersprungen."
            )
            # Detail-field differences (volume, pages) never overturn the
            # verdict: the source demonstrably exists, which is the question
            # this application answers. They are surfaced as notes so the
            # reviewer sees a citation error without it being filed next to a
            # fabricated source. See the spec section "Volume-/Seiten-Policy".
            if verdict.notes:
                trace.append(
                    "Abweichende Detailfelder vermerkt (Status bleibt verified): "
                    + "; ".join(verdict.notes)
                )
            log.info(
                "ref %d: classify → verified (deterministic, no LLM, %d Hinweise)",
                idx, len(verdict.notes),
            )
            result = VerificationResult(
                reference=ref,
                status="verified",
                confidence=max(pending.confidence, 0.95),
                workflow_used=pending.workflow,
                found_metadata=pending.found_metadata,
                discrepancies=list(verdict.notes),
                reasoning=verdict.reasoning,
                trace=trace,
            )
            return _advance_with(state, result)

    trace.append("Klassifikator: LLM-Vergleich Referenz ↔ Metadaten gestartet.")
    try:
        classification = await llm_json_call(
            CLASSIFY_SYSTEM_PROMPT,
            CLASSIFY_USER_TEMPLATE.format(
                reference_json=ref.model_dump_json(),
                found_metadata_json=json.dumps(pending.found_metadata, ensure_ascii=False),
                discrepancies_list=json.dumps(pending.discrepancies, ensure_ascii=False),
                confidence=pending.confidence,
            ),
            _Classification,
            label="classify",
        )
    except LLMJSONError as e:
        trace.append(f"LLM-Klassifikation fehlgeschlagen: {e}")
        log.warning("ref %d: classify LLM failed — %s", idx, e)
        result = VerificationResult(
            reference=ref,
            status="skipped",
            confidence=0.0,
            workflow_used=pending.workflow,
            found_metadata=pending.found_metadata,
            discrepancies=pending.discrepancies,
            reasoning=f"LLM-Klassifikation fehlgeschlagen: {e}",
            trace=trace,
        )
        return _advance_with(state, result)

    raw_status = classification.status
    status = raw_status if raw_status in _VALID_STATUSES else "mismatch"
    confidence = max(0.0, min(1.0, classification.final_confidence))
    reasoning = classification.reasoning.strip() or "Klassifikation ohne Begründung."

    if raw_status != status:
        trace.append(
            f"LLM lieferte ungültigen Status {raw_status!r} — auf 'mismatch' gecappt."
        )

    trace.append(
        f"LLM-Verdikt: status={raw_status}, Konfidenz={confidence:.2f}."
    )

    # For fuzzy workflows, downgrade low-confidence "verified" to not_found.
    if pending.workflow == "title_search" and confidence < config.FUZZY_MATCH_THRESHOLD:
        if status != "not_found":
            trace.append(
                f"Konfidenz < Schwellenwert ({config.FUZZY_MATCH_THRESHOLD:.2f}) "
                f"bei Titelsuche → Status auf 'not_found' herabgestuft."
            )
        status = "not_found"

    discrepancies = list(pending.discrepancies)
    # Deterministic guard against the LLM saying "verified" on metadata too
    # thin to actually verify (e.g., only title from a bare og:title page).
    if status == "verified":
        signals = _count_signal_fields(pending.found_metadata)
        if signals < 2:
            extra = (
                f"Metadaten zu dünn für Verifikation "
                f"({signals} von 4 Vergleichsfeldern vorhanden)."
            )
            discrepancies.append(extra)
            trace.append(
                "Deterministische Sicherung: "
                f"nur {signals} Vergleichsfeld(er) vorhanden → "
                "Status auf 'mismatch' gecappt."
            )
            status = "mismatch"

    log.info(
        "ref %d: classify → %s (conf=%.2f, workflow=%s)",
        idx, status, confidence, pending.workflow,
    )

    result = VerificationResult(
        reference=ref,
        status=status,  # type: ignore[arg-type]
        confidence=confidence,
        workflow_used=pending.workflow,
        found_metadata=pending.found_metadata,
        discrepancies=discrepancies,
        reasoning=reasoning,
        trace=trace,
    )
    return _advance_with(state, result)


def _advance_with(state: GraphState, result: VerificationResult) -> dict:
    return {
        "results": [result],
        "current_index": state["current_index"] + 1,
        "pending": None,
    }


# ---------------------------------------------------------------------------
# aggregate_results
# ---------------------------------------------------------------------------

def aggregate_results(state: GraphState) -> dict:
    results = state.get("results") or []
    summary = {
        "total": len(results),
        "verified": sum(1 for r in results if r.status == "verified"),
        "mismatch": sum(1 for r in results if r.status == "mismatch"),
        "not_found": sum(1 for r in results if r.status == "not_found"),
        "skipped": sum(1 for r in results if r.status == "skipped"),
    }
    log.info("aggregate: %s", summary)
    out = {
        "summary": summary,
        # Capture the config used for this run so the report stays reproducible
        # even if env vars change after the fact.
        "run_config": config.run_config_snapshot(),
    }
    # Where the run actually went. Absent when nobody installed a collector
    # (unit tests, scripts) — the key is then simply omitted rather than null,
    # so a consumer can tell "not measured" from "measured as zero".
    timings = timing_snapshot()
    if timings is not None:
        out["timings"] = timings
        log.info(
            "aggregate: wall=%.1fs kumuliert=%.1fs %s",
            timings["wall_seconds"], timings["cumulative_seconds"],
            {k: v["count"] for k, v in timings["phases"].items()},
        )
    return out
