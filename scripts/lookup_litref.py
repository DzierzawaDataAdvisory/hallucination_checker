"""Stufe 4 auf einer litref.json ausführen: Nachweise holen, ohne LLM.

Teilt die Einträge nach Nachweisweg auf, holt für DOI- und URL-Einträge die
Metadaten und schreibt Anfrage/Antwort-Paare nach litref.lookups.json. Auf
jedes Paar wird der deterministische Abgleich angewandt, sodass am Ende
feststeht, wie viele Einträge ohne Modell erledigt sind.

Braucht Netz. Für echte Läufe CONTACT_MAILTO setzen (höflicher CrossRef-Pool).

Aufruf:
    venv\\Scripts\\python.exe scripts\\lookup_litref.py data\\borst\\litref.json
    venv\\Scripts\\python.exe scripts\\lookup_litref.py data\\litref.json --nur-doi
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import config
from services.lookup import ROUTE_TITLE, resolve_entries, split_by_route, summarize


def main() -> int:
    ap = argparse.ArgumentParser(description="litref.json -> litref.lookups.json")
    ap.add_argument("datei", help="Pfad zur litref.json")
    ap.add_argument("--out", default=None, help="Zieldatei (Standard: litref.lookups.json)")
    ap.add_argument("--nur-doi", action="store_true", help="URL-Einträge auslassen")
    ap.add_argument(
        "--ohne-reparatur",
        action="store_true",
        help="keine Bindestrich-Varianten für 404-DOIs probieren",
    )
    ap.add_argument("--offen", action="store_true", help="offene Einträge auflisten")
    args = ap.parse_args()

    src = Path(args.datei)
    if not src.is_file():
        print(f"FEHLER: Datei nicht gefunden: {src}")
        return 1
    entries = json.loads(src.read_text(encoding="utf-8"))

    routes = split_by_route(entries)
    print(f"Quelle:      {src}")
    print(f"Einträge:    {len(entries)}")
    print(f"  DOI            {len(routes['doi'])}")
    print(f"  URL ohne DOI   {len(routes['url'])}")
    print(f"  nur Titelsuche {len(routes[ROUTE_TITLE])}")
    if not config.CONTACT_MAILTO:
        print("  (Hinweis: CONTACT_MAILTO ist nicht gesetzt — CrossRef antwortet "
              "aus dem langsameren anonymen Pool.)")

    lookups = asyncio.run(
        resolve_entries(
            entries,
            routes=routes,
            include_urls=not args.nur_doi,
            repair=not args.ohne_reparatur,
        )
    )

    target = Path(args.out) if args.out else src.with_name("litref.lookups.json")
    target.write_text(
        json.dumps([l.to_dict() for l in lookups], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    stats = summarize(entries, lookups)
    print(f"\nNachweise:   {stats['looked_up']} abgefragt")
    print(f"  gefunden       {stats['found']}")
    print(f"  nicht gefunden {stats['not_found']}")
    print(f"  Fehler         {stats['errors']}")
    if stats["repaired_doi"]:
        print(f"  DOI repariert  {stats['repaired_doi']}")
    if stats["repaired_url"]:
        print(f"  Host repariert {stats['repaired_url']}")
    print(f"\nDeterministisch verifiziert: {stats['verified_without_llm']} "
          f"von {stats['entries']} Einträgen "
          f"({stats['verified_without_llm'] / max(1, stats['entries']) * 100:.0f} %)")
    print(f"Bleibt für Titelsuche/LLM:   {stats['open_for_llm']}")
    print(f"Geschrieben: {target}")

    if args.offen:
        settled = {l.index for l in lookups if l.verdict == "verified"}
        print("\nOffene Einträge:")
        by_index = {l.index: l for l in lookups}
        for i, entry in enumerate(entries):
            if i in settled:
                continue
            lookup = by_index.get(i)
            reason = (
                f"{lookup.route}/{lookup.status}" if lookup else "Titelsuche nötig"
            )
            print(f"  [{reason}] {entry['raw_text'][:95]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
