"""A/B compare the two PDF bibliography extractors on a real file.

Runs both engines against the same .pdf and reports, side by side, what each
extracted as the bibliography section:

  - text : services.pdf_parser        (PyMuPDF plain reading-order text layer)
  - md   : services.pdf_parser_md      (PyMuPDF4LLM structured Markdown)

Prints a stats summary (chars / lines / whether the section was found) and
writes the full extracted text of each engine next to the input so you can
diff them. Also dumps the raw, unflattened Markdown the md-engine produced,
which is the most direct way to see what structure it recovered.

Usage:
    .venv\\Scripts\\python.exe scripts\\compare_pdf_parsers.py path\\to\\thesis.pdf
    .venv\\Scripts\\python.exe scripts\\compare_pdf_parsers.py thesis.pdf --out out_dir
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from anywhere — make repo root importable.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Windows PowerShell defaults to cp1252; force UTF-8 so German + symbols print.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from services.literature_section import LiteratureSectionNotFound


def _run(label: str, fn, path: str) -> tuple[str | None, str]:
    """Call an extractor; return (text_or_None, status_note)."""
    try:
        text = fn(path)
        return text, "ok"
    except LiteratureSectionNotFound as e:
        return None, f"nicht gefunden: {e}"
    except Exception as e:  # noqa: BLE001 - surface any engine crash, don't abort
        return None, f"FEHLER {type(e).__name__}: {e}"


def _stats(text: str | None) -> str:
    if text is None:
        return "—"
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return f"{len(text)} Zeichen, {len(lines)} nichtleere Zeilen"


def main() -> int:
    ap = argparse.ArgumentParser(description="A/B compare the PDF extractors.")
    ap.add_argument("pdf", help="Pfad zur .pdf-Datei")
    ap.add_argument(
        "--out",
        default=None,
        help="Ausgabeverzeichnis (Standard: neben der Eingabedatei)",
    )
    args = ap.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.is_file():
        print(f"FEHLER: Datei nicht gefunden: {pdf_path}")
        return 1
    out_dir = Path(args.out) if args.out else pdf_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = pdf_path.stem

    from services.pdf_parser import extract_literature_section as text_extract
    from services.pdf_parser_md import (
        extract_literature_section as md_extract,
        extract_markdown,
    )

    text_out, text_note = _run("text", text_extract, str(pdf_path))
    md_out, md_note = _run("md", md_extract, str(pdf_path))

    print("=" * 78)
    print(f"A/B-Vergleich PDF-Extraktion: {pdf_path.name}")
    print("=" * 78)
    print(f"  text (PyMuPDF):      {text_note:<40} {_stats(text_out)}")
    print(f"  md   (PyMuPDF4LLM):  {md_note:<40} {_stats(md_out)}")
    print("=" * 78)

    written: list[Path] = []
    if text_out is not None:
        p = out_dir / f"{stem}.bib_text.txt"
        p.write_text(text_out, encoding="utf-8")
        written.append(p)
    if md_out is not None:
        p = out_dir / f"{stem}.bib_md.txt"
        p.write_text(md_out, encoding="utf-8")
        written.append(p)

    # Raw markdown is the clearest window into what the md-engine recovered.
    try:
        raw_md = extract_markdown(str(pdf_path))
        p = out_dir / f"{stem}.full.md"
        p.write_text(raw_md, encoding="utf-8")
        written.append(p)
    except Exception as e:  # noqa: BLE001
        print(f"  (roher Markdown-Dump übersprungen: {type(e).__name__}: {e})")

    if written:
        print("\nGeschrieben:")
        for p in written:
            print(f"  {p}")
        print(
            "\nZum Vergleich z. B.:\n"
            f"  code --diff \"{out_dir / (stem + '.bib_text.txt')}\" "
            f"\"{out_dir / (stem + '.bib_md.txt')}\""
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
