"""Find and extract the bibliography section from a .pdf file.

PDFs carry no logical paragraph structure, so we pull the text layer with
PyMuPDF (fitz), normalise it into lines, strip page-number / running-header
noise, then hand the lines to the same section-finder the .docx parser uses.

Out of scope: scanned / image-only PDFs (no text layer) — we detect that and
raise a clear error rather than returning garbage. OCR is not supported.
"""
from __future__ import annotations

import logging
import math
import re

try:  # Optional dependency: keep import-safe so the suite collects without it.
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover - exercised only on machines lacking it
    fitz = None

from services.literature_section import (
    LiteratureSectionNotFound,
    find_literature_section,
)


log = logging.getLogger("referenzpruefer.pdf")


# A line that is nothing but a page number, optionally wrapped in dashes:
# "12", "- 12 -", "– 12 –".
_PAGE_NUMBER = re.compile(r"^[\-‒-―\s]*\d{1,4}[\-‒-―\s]*$")


def extract_literature_section(path: str) -> str:
    """Return the bibliography text from a .pdf, or raise
    LiteratureSectionNotFound if no usable text / section is present."""
    lines = _extract_lines(path)
    return find_literature_section(lines, source=f"pdf {path}")


def _extract_lines(path: str) -> list[str]:
    if fitz is None:  # pragma: no cover - import guard
        raise LiteratureSectionNotFound(
            "PDF-Unterstützung fehlt: PyMuPDF ist nicht installiert."
        )

    doc = fitz.open(path)
    try:
        if doc.needs_pass:
            raise LiteratureSectionNotFound(
                "PDF ist passwortgeschützt und kann nicht gelesen werden."
            )
        pages: list[list[str]] = []
        text_chars = 0
        for page in doc:
            # "text" gives reading-order text with PyMuPDF's de-columnisation.
            raw = page.get_text("text")
            text_chars += len(raw.strip())
            pages.append([line.strip() for line in raw.splitlines()])
        page_count = len(pages)
    finally:
        doc.close()

    if text_chars == 0:
        raise LiteratureSectionNotFound(
            "PDF enthält keinen durchsuchbaren Text (evtl. eingescannt). "
            "OCR wird nicht unterstützt."
        )

    return _clean_lines(pages, page_count)


def _clean_lines(pages: list[list[str]], page_count: int) -> list[str]:
    """Flatten pages into lines, dropping page numbers and running
    headers/footers (short lines that recur across most pages)."""
    repeated = _repeated_boilerplate(pages, page_count)
    cleaned: list[str] = []
    for page in pages:
        for line in page:
            if not line:
                continue
            if _PAGE_NUMBER.match(line):
                continue
            if line in repeated:
                continue
            cleaned.append(line)
    return cleaned


def _repeated_boilerplate(pages: list[list[str]], page_count: int) -> set[str]:
    """Short lines appearing on most pages are running headers/footers, not
    references. A genuine citation line is too long and too unique to recur."""
    if page_count < 3:
        return set()
    # Appears on at least half the pages (rounded up), min 3.
    threshold = max(3, math.ceil(page_count * 0.5))
    seen_on_pages: dict[str, int] = {}
    for page in pages:
        for line in set(page):  # count each line once per page
            if line and len(line) < 80:
                seen_on_pages[line] = seen_on_pages.get(line, 0) + 1
    return {line for line, n in seen_on_pages.items() if n >= threshold}
