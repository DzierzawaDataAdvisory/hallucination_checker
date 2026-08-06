"""Stufe 1 des Einlese-Workflows: die ganze Arbeit als Text/Markdown lesen.

Bewusst getrennt von services.document_parser: der dortige Dispatcher liefert
NUR den Literaturverzeichnis-Abschnitt. Hier geht es um das vollständige
Dokument, als gemeinsame Vorstufe für alles, was danach kommt (Abschnitts-
suche, Extraktion, Gutachten). Der Workflow ist:

    1.  .pdf oder .docx?
    2a. .docx -> Text direkt aus python-docx (Absätze + Tabellen)
    2b. .pdf  -> pymupdf4llm rendert strukturiertes Markdown

Danach passiert (noch) nichts — read_document gibt den Text zurück, mehr nicht.

Ausserhalb des Scopes, wie im restlichen PDF-Pfad: gescannte / reine
Bild-PDFs ohne Textlayer laufen in einen klaren Fehler statt in Müll; OCR
wird nicht unterstützt.
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("referenzpruefer.intake")

SUPPORTED_EXTENSIONS = (".docx", ".pdf")


class DocumentReadError(Exception):
    """Dokument konnte nicht eingelesen werden (Format, Passwort, kein Text)."""


def read_document(path: str) -> str:
    """Den gesamten Text der Arbeit zurückgeben — .docx als Klartext,
    .pdf als Markdown. Wirft DocumentReadError bei allem anderen."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".docx":
        return read_docx_text(path)
    if ext == ".pdf":
        return read_pdf_markdown(path)
    raise DocumentReadError(
        f"Nicht unterstütztes Dateiformat: {ext or '(keine Endung)'}. "
        "Erlaubt sind .docx und .pdf."
    )


def read_docx_text(path: str) -> str:
    """Alle Absätze und Tabellenzellen einer .docx in Dokumentreihenfolge.

    Tabellen werden als pipe-getrennte Zeilen ausgegeben, damit eine im
    Fliesstext liegende Tabelle nicht zu einer Wortwurst verklebt.
    """
    from docx import Document  # lazy: nur laden, wenn .docx wirklich kommt
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(path)
    lines: list[str] = []
    # body.iter_inner_content() hält Absätze und Tabellen in der Reihenfolge,
    # in der sie im Dokument stehen — doc.paragraphs allein überspringt alles,
    # was in Tabellen steht.
    for block in doc.iter_inner_content():
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if text:
                lines.append(text)
        elif isinstance(block, Table):
            for row in block.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    lines.append(" | ".join(cells))
    if not lines:
        raise DocumentReadError("Die .docx-Datei enthält keinen lesbaren Text.")
    log.info("docx eingelesen: %s (%d Zeilen)", path, len(lines))
    return "\n".join(lines)


def read_pdf_markdown(path: str) -> str:
    """Die .pdf als strukturiertes Markdown (Überschriften, Listen, Tabellen).

    Nutzt dieselbe Engine wie services.pdf_parser_md, aber ohne das
    Zurück-Flatten auf Klartext — hier ist das Markdown das Ergebnis.
    """
    try:
        import pymupdf4llm
        import fitz  # PyMuPDF — Passwort / Textlayer prüfen vor dem Rendern
    except ImportError as e:  # pragma: no cover - Import-Guard
        raise DocumentReadError(
            "PDF-Markdown-Unterstützung fehlt: pymupdf4llm/PyMuPDF ist nicht "
            "installiert (pip install -r requirements.txt)."
        ) from e

    doc = fitz.open(path)
    try:
        if doc.needs_pass:
            raise DocumentReadError(
                "PDF ist passwortgeschützt und kann nicht gelesen werden."
            )
        if sum(len(page.get_text("text").strip()) for page in doc) == 0:
            raise DocumentReadError(
                "PDF enthält keinen durchsuchbaren Text (evtl. eingescannt). "
                "OCR wird nicht unterstützt."
            )
        markdown = pymupdf4llm.to_markdown(doc, show_progress=False)
        pages = doc.page_count
    finally:
        doc.close()

    # pymupdf4llm streut Inline-HTML ein, wo Markdown nicht ausreicht
    # (<u>, <mark>, <sup>, <br>). Für die Weiterverarbeitung ist das Rauschen —
    # es landet sonst mitten in Titeln und Zeitschriftennamen.
    from services.pdf_parser_md import strip_inline_html
    markdown = strip_inline_html(markdown)

    log.info("pdf eingelesen: %s (%d Seiten, %d Zeichen)", path, pages, len(markdown))
    return markdown
