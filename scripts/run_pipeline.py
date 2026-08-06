"""Den kompletten Einlese- und Prüflauf auf einer Arbeit ausführen.

Fünf Stufen, LLM erst ganz am Ende und nur für den Rest:

    1. Dokument einlesen        (.pdf -> Markdown, .docx -> Text)
    2. Literaturverzeichnis     (Inhaltsverzeichnis -> Seitenbereich -> litref.md)
    3. Einträge zerlegen        (deterministisch, APA und dt. "in:"-Stil)
    4. Nachweise holen          (DOI -> CrossRef, Link -> Seite; ohne LLM)
    5. Rest verifizieren        (Titelsuche + Abgleich; LLM nur bei Bedarf)

Stufe 5 ruft `graph.nodes.verify_one` auf — dieselbe Funktion, die auch die
Web-App benutzt. Der Unterschied ist, womit sie gefüttert wird: nicht mit
LLM-extrahierten Referenzen, sondern mit den deterministisch geparsten. Was
Stufe 4 schon belegt hat, wird gar nicht erst geschickt.

Ausgabe: die Zwischenstände als Dateien (litref.md, litref.json,
litref.lookups.json) und der Bericht als bericht.md.

Aufruf:
    venv\\Scripts\\python.exe scripts\\run_pipeline.py arbeit.pdf --out data\\lauf
    LLM_MODEL=gemma4:e4b-it-qat venv\\Scripts\\python.exe scripts\\run_pipeline.py arbeit.pdf
    venv\\Scripts\\python.exe scripts\\run_pipeline.py arbeit.pdf --ohne-llm
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    # write_through: bei Umleitung in eine Datei sonst gepuffert — ein langer
    # Lauf zeigt dann bis zum Ende gar nichts an.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", write_through=True)
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import config
from graph.nodes import reference_from_parsed as _reference, verify_one
from graph.state import VerificationResult
from services.document_intake import DocumentReadError, read_document
from services.entry_parser import normalize_bibliography, parse_bibliography
from services.lookup import (
    ROUTE_DOI,
    Lookup,
    apply_repairs,
    resolve_entries,
    split_by_route,
    summarize,
)
from services.report_markdown import render_markdown_report
from services.timing import RunTimings, set_timings, snapshot as timing_snapshot
from services.toc_locator import TocLookupError, extract_bibliography_markdown


def _settled_result(index: int, entry: dict, lookup: Lookup) -> VerificationResult:
    """Ergebnis für einen Eintrag, den Stufe 4 ohne LLM erledigt hat."""
    trace = [
        f"Nachweisweg: {lookup.route}",
        f"Angefragt: {lookup.request_url}",
    ]
    if lookup.repaired_from:
        trace.append(
            f"Adresse repariert: {lookup.repaired_from} -> {lookup.query}"
        )
    trace.append("Deterministischer Abgleich: verifiziert, kein LLM-Aufruf")
    return VerificationResult(
        reference=_reference(entry),
        status="verified",
        confidence=1.0,
        workflow_used="doi" if lookup.route == ROUTE_DOI else "url",
        found_metadata=lookup.response,
        discrepancies=list(lookup.notes),
        reasoning=lookup.reasoning or "Deterministisch verifiziert.",
        trace=trace,
        source_index=index,
    )


async def _verify_open(
    open_items: list[tuple[int, dict]], concurrency: int
) -> tuple[list[VerificationResult], list[str]]:
    """Die offenen Einträge über den bestehenden Graph-Pfad prüfen."""
    semaphore = asyncio.Semaphore(concurrency)

    async def one(index: int, entry: dict) -> dict:
        async with semaphore:
            return await verify_one({"ref": _reference(entry), "index": index})

    payloads = await asyncio.gather(
        *(one(i, e) for i, e in open_items), return_exceptions=True
    )
    results: list[VerificationResult] = []
    errors: list[str] = []
    for (index, entry), payload in zip(open_items, payloads):
        if isinstance(payload, Exception):
            errors.append(f"Referenz {index + 1}: {type(payload).__name__}: {payload}")
            continue
        results.extend(payload.get("results") or [])
        errors.extend(payload.get("errors") or [])
    return results, errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Kompletter Prüflauf auf einer Arbeit")
    ap.add_argument("datei", help="Pfad zur .pdf- oder .docx-Datei")
    ap.add_argument("--out", default=None, help="Ausgabeverzeichnis (Standard: neben der Datei)")
    ap.add_argument(
        "--ohne-llm",
        action="store_true",
        help="nach Stufe 4 anhalten — der Rest bleibt ungeprüft (kein Modell nötig)",
    )
    ap.add_argument(
        "--ohne-netz",
        action="store_true",
        help="nur Stufe 1-3 (keine Nachweise, kein Modell)",
    )
    args = ap.parse_args()

    src = Path(args.datei)
    if not src.is_file():
        print(f"FEHLER: Datei nicht gefunden: {src}")
        return 1
    out_dir = Path(args.out) if args.out else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    collector = RunTimings()
    set_timings(collector)
    started = time.monotonic()

    # --- Stufe 1 + 2 ---------------------------------------------------------
    print(f"Arbeit:      {src.name}")
    try:
        step = time.monotonic()
        document = read_document(str(src))
        extract = extract_bibliography_markdown(str(src), document)
    except (DocumentReadError, TocLookupError) as e:
        print(f"FEHLER: {e}")
        return 1
    litref = normalize_bibliography(extract.markdown)
    (out_dir / "litref.md").write_text(litref, encoding="utf-8")
    pr = extract.page_range
    print(f"1+2 Verzeichnis: {pr.entry.title!r}, Seiten {pr.start_label}–"
          f"{pr.end_label or 'Ende'} (PDF {extract.pdf_start + 1}–{extract.pdf_end + 1}) "
          f"[{time.monotonic() - step:.0f}s]")

    # --- Stufe 3 -------------------------------------------------------------
    step = time.monotonic()
    parsed = parse_bibliography(litref)
    entries = [p.to_dict() for p in parsed]
    (out_dir / "litref.json").write_text(
        json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    style = parsed[0].style if parsed else "-"
    routes = split_by_route(entries)
    print(f"3   Einträge:    {len(entries)} ({style}) — DOI {len(routes['doi'])}, "
          f"URL {len(routes['url'])}, Titelsuche {len(routes['title'])} "
          f"[{time.monotonic() - step:.0f}s]")
    if args.ohne_netz:
        print("Abbruch nach Stufe 3 (--ohne-netz).")
        return 0

    # --- Stufe 4 -------------------------------------------------------------
    step = time.monotonic()
    lookups = asyncio.run(resolve_entries(entries, routes=routes))
    # Reparierte Adressen zurückschreiben, bevor irgendetwas sie weiterbenutzt:
    # Stufe 5 würde sonst wieder die kaputte Adresse aus dem PDF abrufen.
    repaired = apply_repairs(entries, lookups)
    if repaired:
        (out_dir / "litref.json").write_text(
            json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    (out_dir / "litref.lookups.json").write_text(
        json.dumps([l.to_dict() for l in lookups], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    stats = summarize(entries, lookups)
    settled = {l.index: l for l in lookups if l.verdict == "verified"}
    print(f"4   Nachweise:   {stats['found']} gefunden, "
          f"{stats['verified_without_llm']} deterministisch verifiziert"
          + (f", {repaired} Adresse(n) repariert" if repaired else "")
          + f" [{time.monotonic() - step:.0f}s]")

    results = [_settled_result(i, entries[i], lookup) for i, lookup in settled.items()]
    open_items = [(i, e) for i, e in enumerate(entries) if i not in settled]
    errors: list[str] = []

    # --- Stufe 5 -------------------------------------------------------------
    if args.ohne_llm:
        print(f"5   übersprungen (--ohne-llm): {len(open_items)} Einträge bleiben ungeprüft")
    elif open_items:
        step = time.monotonic()
        print(f"5   Rest prüfen: {len(open_items)} Einträge über Titelsuche/Abgleich "
              f"(Modell {config.LLM_MODEL}) …")
        rest, rest_errors = asyncio.run(
            _verify_open(open_items, config.VERIFY_CONCURRENCY)
        )
        results.extend(rest)
        errors.extend(rest_errors)
        print(f"    fertig [{time.monotonic() - step:.0f}s]")

    # --- Bericht -------------------------------------------------------------
    results.sort(key=lambda r: r.source_index if r.source_index is not None else 0)
    summary = {
        "total": len(results),
        "verified": sum(1 for r in results if r.status == "verified"),
        "mismatch": sum(1 for r in results if r.status == "mismatch"),
        "not_found": sum(1 for r in results if r.status == "not_found"),
        "skipped": sum(1 for r in results if r.status == "skipped"),
    }
    report = render_markdown_report(
        summary=summary,
        results=results,
        errors=errors,
        run_config=config.run_config_snapshot(),
        timings=timing_snapshot(),
    )
    (out_dir / "bericht.md").write_text(report, encoding="utf-8")

    print(f"\nErgebnis:    {summary['verified']} verifiziert, "
          f"{summary['mismatch']} abweichend, {summary['not_found']} nicht gefunden, "
          f"{summary['skipped']} übersprungen (von {summary['total']})")
    print(f"Gesamtzeit:  {time.monotonic() - started:.0f}s")
    print(f"Geschrieben: {out_dir / 'bericht.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
