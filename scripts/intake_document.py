"""Den Einlese-Workflow auf einer echten Datei ausführen.

Stufe 1: .docx -> Text, .pdf -> Markdown; das Ergebnis landet als .md neben
der Eingabedatei (oder in --out).
Stufe 2 (nur PDF): im Markdown das Inhaltsverzeichnis lesen, darin den
Literaturverzeichnis-Eintrag finden, dessen Seitenbereich bestimmen und diese
Seiten als zweite Datei litref.md schreiben. Mit --no-litref abschaltbar.

Danach passiert nichts weiter — das ist der Zwischenstand zum Anschauen.

Aufruf:
    venv\\Scripts\\python.exe scripts\\intake_document.py data\\arbeit.pdf
    venv\\Scripts\\python.exe scripts\\intake_document.py arbeit.docx --out out_dir
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Von überall aufrufbar — Repo-Wurzel importierbar machen.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Windows-PowerShell nutzt cp1252; UTF-8 erzwingen, damit Umlaute durchkommen.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from services.document_intake import DocumentReadError, read_document
from services.entry_parser import normalize_bibliography, split_entries
from services.toc_locator import TocLookupError, extract_bibliography_markdown


def main() -> int:
    ap = argparse.ArgumentParser(description="Arbeit einlesen (.docx/.pdf -> .md)")
    ap.add_argument("datei", help="Pfad zur .docx- oder .pdf-Datei")
    ap.add_argument(
        "--out",
        default=None,
        help="Ausgabeverzeichnis (Standard: neben der Eingabedatei)",
    )
    ap.add_argument(
        "--no-litref",
        action="store_true",
        help="Stufe 2 überspringen (kein litref.md)",
    )
    args = ap.parse_args()

    src = Path(args.datei)
    if not src.is_file():
        print(f"FEHLER: Datei nicht gefunden: {src}")
        return 1

    try:
        text = read_document(str(src))
    except DocumentReadError as e:
        print(f"FEHLER: {e}")
        return 1

    out_dir = Path(args.out) if args.out else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{src.stem}.md"
    target.write_text(text, encoding="utf-8")

    lines = [ln for ln in text.splitlines() if ln.strip()]
    print(f"Quelle:      {src}  ({src.suffix.lower()})")
    print(f"Geschrieben: {target}")
    print(f"Umfang:      {len(text)} Zeichen, {len(lines)} nichtleere Zeilen")

    if args.no_litref:
        return 0
    if src.suffix.lower() != ".pdf":
        print(
            "\nStufe 2 übersprungen: Seitenzahlen des Inhaltsverzeichnisses "
            "stehen nur im PDF zur Verfügung."
        )
        return 0

    print("\n--- Stufe 2: Literaturverzeichnis über das Inhaltsverzeichnis ---")
    try:
        extract = extract_bibliography_markdown(str(src), text)
    except TocLookupError as e:
        print(f"FEHLER: {e}")
        return 1

    pr = extract.page_range
    # Rohfassung bleibt daneben liegen: sie zeigt, was die Seiten hergaben,
    # und ist die Vergleichsbasis, wenn die Glättung etwas falsch macht.
    raw = out_dir / "litref.raw.md"
    raw.write_text(extract.markdown, encoding="utf-8")
    litref = out_dir / "litref.md"
    smoothed = normalize_bibliography(extract.markdown)
    litref.write_text(smoothed, encoding="utf-8")
    print(f"Eintrag:     {pr.entry.title!r}")
    if pr.next_entry is not None:
        print(f"Folgepunkt:  {pr.next_entry.title!r} (Seite {pr.next_entry.page_label})")
    else:
        print("Folgepunkt:  keiner — Bereich läuft bis Dokumentende")
    print(
        f"Seiten:      {pr.start_label} bis {pr.end_label or 'Dokumentende'} "
        f"({pr.entry.style})"
    )
    print(
        f"PDF-Seiten:  {extract.pdf_start + 1} bis {extract.pdf_end + 1} "
        f"({extract.page_count} Seiten)"
    )
    raw_lines = len([ln for ln in extract.markdown.splitlines() if ln.strip()])
    entries = len(split_entries(smoothed))
    print(f"Geglättet:   {raw_lines} Absätze -> {entries} Einträge")
    print(f"Geschrieben: {litref}  ({len(smoothed)} Zeichen, ein Eintrag pro Zeile)")
    print(f"             {raw} (Rohfassung der Seiten)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
