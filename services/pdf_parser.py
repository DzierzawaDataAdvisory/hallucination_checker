"""Find and extract the bibliography section from a .pdf file.

PDFs carry no logical paragraph structure, so we pull the text layer with
PyMuPDF (fitz), NFKC-normalise it, locate the bibliography section with the
same finder the .docx parser uses, then strip running-header / page-number
noise from the extracted section.

Cleaning is deliberately *adjacency-based*, not "delete every number":
a lone number line is only treated as a page number when it sits next to a
running header (the top-of-page header/number block). A number in the reading
flow — e.g. the "444" of a wrapped page range "S.436-444" — is real content
and must survive. See services/literature_section.py for the section finder.

Out of scope: scanned / image-only PDFs (no text layer) — we detect that and
raise a clear error rather than returning garbage. OCR is not supported.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter

try:  # Optional dependency: keep import-safe so the suite collects without it.
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover - exercised only on machines lacking it
    fitz = None

from services.literature_section import (
    _HEADING_PATTERN,
    LiteratureSectionNotFound,
    find_literature_section,
)


log = logging.getLogger("referenzpruefer.pdf")


# A line that is nothing but a page number, optionally wrapped in dashes:
# "12", "- 12 -", "– 12 –". Roman covers front/back-matter pages ("cix").
_DASHES = r"\-‐-―"
_ARABIC_PAGE = re.compile(rf"^[{_DASHES}\s]*\d{{1,4}}[{_DASHES}\s]*$")
_ROMAN_PAGE = re.compile(rf"^[{_DASHES}\s]*[ivxlcdm]{{1,7}}[{_DASHES}\s]*$", re.IGNORECASE)

# A short line that recurs this often within the bibliography is a running
# header (repeats once per page), not a reference.
_RUNNING_HEADER_MIN_REPEATS = 3
_RUNNING_HEADER_MAX_LEN = 80


def extract_literature_section(path: str) -> str:
    """Return the bibliography text from a .pdf, or raise
    LiteratureSectionNotFound if no usable text / section is present."""
    lines = _extract_lines(path)
    body = find_literature_section(lines, source=f"pdf {path}")
    return _clean_bibliography_body(body)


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
        lines: list[str] = []
        text_chars = 0
        for page in doc:
            # "text" gives reading-order text with PyMuPDF's de-columnisation.
            raw = page.get_text("text")
            text_chars += len(raw.strip())
            # NFKC folds ligatures (ﬁ→fi, ﬃ→ffi) and other compatibility glyphs
            # to plain ASCII; German umlauts and ß are left untouched.
            raw = unicodedata.normalize("NFKC", raw)
            lines.extend(line.strip() for line in raw.splitlines())
    finally:
        doc.close()

    if text_chars == 0:
        raise LiteratureSectionNotFound(
            "PDF enthält keinen durchsuchbaren Text (evtl. eingescannt). "
            "OCR wird nicht unterstützt."
        )

    return [line for line in lines if line]


def _is_running_header(line: str, counts: Counter[str]) -> bool:
    """A chapter running header repeats on every page of the section, or looks
    exactly like the bibliography heading itself (e.g. '10. Literaturverzeichnis')."""
    if _HEADING_PATTERN.match(line):
        return True
    return (
        len(line) <= _RUNNING_HEADER_MAX_LEN
        and counts[line] >= _RUNNING_HEADER_MIN_REPEATS
    )


def _clean_bibliography_body(body: str) -> str:
    """Strip running headers and their page numbers from the extracted section.

    A page number is removed only when it is adjacent to a running header (the
    top-of-page header/number block) or at the very start of the section, so a
    wrapped page-range number in the reading flow is preserved.
    """
    lines = [ln.strip() for ln in body.splitlines()]
    non_empty = [ln for ln in lines if ln]
    counts = Counter(non_empty)
    header_at = [bool(ln) and _is_running_header(ln, counts) for ln in lines]

    out: list[str] = []
    # The section heading was just consumed by the finder, so the section opens
    # in a "boilerplate" context — a leading page number here is a footer/header.
    prev_boiler = True
    for i, ln in enumerate(lines):
        if not ln:
            continue
        if header_at[i]:
            prev_boiler = True
            continue
        if _ARABIC_PAGE.match(ln) or _ROMAN_PAGE.match(ln):
            next_is_header = i + 1 < len(lines) and header_at[i + 1]
            if prev_boiler or next_is_header:
                prev_boiler = True
                continue
        out.append(ln)
        prev_boiler = False
    return "\n".join(out)
