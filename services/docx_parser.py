"""Find and extract the bibliography section from a .docx file."""
from __future__ import annotations

import logging
import re

from docx import Document


log = logging.getLogger("referenzpruefer.docx")


# Anchors the keyword as the heading itself: optional numeric/letter prefix,
# the keyword, optional trailing colon. Avoids false positives like
# "Diskussion der Literatur".
_HEADING_PATTERN = re.compile(
    r"^\s*(?:\d+\.?\s+|[A-Z]\.\s+|Anhang\s+\w+\s*:?\s+)?"
    r"(?:literaturverzeichnis|quellenverzeichnis|references?|bibliography|literatur|quellen)"
    r"\s*:?\s*$",
    re.IGNORECASE,
)

# Heuristic: lines that look like the start of a citation. Catches numbered
# styles ([1], 1.) and APA-ish "Surname, F.".
_CITATION_START = re.compile(
    r"^(\[?\d+\]?\.?\s+[A-ZÄÖÜ]|[A-ZÄÖÜ][a-zäöüß]+,\s+[A-ZÄÖÜ]\.)"
)


class LiteratureSectionNotFound(ValueError):
    """Raised when no bibliography section can be located."""


def extract_literature_section(path: str) -> str:
    """Return the bibliography text. Tries heading match first, then a
    fallback that scans for citation-shaped paragraphs."""
    doc = Document(path)
    paragraphs = [p.text.strip() for p in doc.paragraphs]

    matched_by = "heading"
    start_idx = _find_by_heading(paragraphs)
    if start_idx is None:
        matched_by = "citation-pattern fallback"
        start_idx = _find_by_citation_pattern(paragraphs)
    if start_idx is None:
        log.warning("docx %s: no bibliography section detected", path)
        raise LiteratureSectionNotFound(
            "Kein Literaturverzeichnis im Dokument gefunden."
        )

    body = "\n".join(p for p in paragraphs[start_idx:] if p)
    if not body.strip():
        log.warning("docx %s: heading matched but body empty", path)
        raise LiteratureSectionNotFound(
            "Literaturverzeichnis-Überschrift gefunden, aber kein Inhalt."
        )
    log.info(
        "docx %s: bibliography found via %s at paragraph %d (%d chars)",
        path, matched_by, start_idx, len(body),
    )
    return body


def _find_by_heading(paragraphs: list[str]) -> int | None:
    for i, text in enumerate(paragraphs):
        if text and _HEADING_PATTERN.match(text):
            return i + 1
    return None


def _find_by_citation_pattern(paragraphs: list[str]) -> int | None:
    # Need at least 5 consecutive citation-shaped paragraphs to avoid
    # latching onto a single inline citation example.
    run_start = None
    run_len = 0
    for i, text in enumerate(paragraphs):
        if _CITATION_START.match(text):
            if run_start is None:
                run_start = i
            run_len += 1
            if run_len >= 5:
                return run_start
        else:
            run_start = None
            run_len = 0
    return None
