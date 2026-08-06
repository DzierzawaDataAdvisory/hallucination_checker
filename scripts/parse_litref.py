"""Das bereinigte Literaturverzeichnis deterministisch in JSON zerlegen.

Liest eine litref.md (Stufe 2, scripts/intake_document.py) und schreibt
litref.json: ein Objekt je Eintrag mit Typ, Feldern und der Angabe, ob die
Muster gereicht haben (`needs_llm` / `missing`). Kein LLM, kein Netz.

Aufruf:
    venv\\Scripts\\python.exe scripts\\parse_litref.py data\\litref.md
    venv\\Scripts\\python.exe scripts\\parse_litref.py data\\litref.md --offen
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from services.entry_parser import parse_bibliography

_LABELS = {
    "article": "Journal",
    "conference": "Konferenz",
    "book": "Buch",
    "website": "Online",
    "unknown": "unklar",
}


def main() -> int:
    ap = argparse.ArgumentParser(description="litref.md -> litref.json")
    ap.add_argument("datei", help="Pfad zur litref.md")
    ap.add_argument("--out", default=None, help="Zieldatei (Standard: litref.json daneben)")
    ap.add_argument(
        "--offen",
        action="store_true",
        help="die Einträge auflisten, die noch ein LLM brauchen",
    )
    args = ap.parse_args()

    src = Path(args.datei)
    if not src.is_file():
        print(f"FEHLER: Datei nicht gefunden: {src}")
        return 1
    if src.suffix.lower() == ".json":
        # Sonst wird die eigene Ausgabe als Verzeichnis gelesen und überschrieben.
        print(f"FEHLER: {src.name} ist bereits das Ergebnis. Erwartet wird die "
              "geglättete litref.md.")
        return 1

    entries = parse_bibliography(src.read_text(encoding="utf-8"))
    target = Path(args.out) if args.out else src.with_name("litref.json")
    target.write_text(
        json.dumps([e.to_dict() for e in entries], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    types = Counter(e.ref_type for e in entries)
    open_entries = [e for e in entries if e.needs_llm]
    print(f"Quelle:      {src}")
    print(f"Geschrieben: {target}")
    print(f"Einträge:    {len(entries)}")
    for key, label in _LABELS.items():
        print(f"  {label:<10} {types.get(key, 0)}")
    share = len(open_entries) / len(entries) * 100 if entries else 0.0
    print(f"Ohne LLM abschliessend: {len(entries) - len(open_entries)} "
          f"({100 - share:.0f} %)")
    print(f"Für das LLM übrig:      {len(open_entries)} ({share:.0f} %)")

    if args.offen:
        print("\nOffene Einträge:")
        for e in open_entries:
            gap = ", ".join(e.missing) if e.missing else e.type_reason
            print(f"  [{_LABELS[e.ref_type]}] {gap}\n      {e.raw_text[:100]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
