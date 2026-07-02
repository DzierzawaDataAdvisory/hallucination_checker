"""Shared bibliography-section finder. Format-agnostic: callers pass an
already-split list of stripped lines/paragraphs; this module owns the
heading and citation-shape heuristics."""
from __future__ import annotations

import logging
import re


log = logging.getLogger("referenzpruefer.finder")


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


def find_bibliography_section(
    lines: list[str], *, source_label: str = "document"
) -> str:
    """Return the bibliography body text from a list of already-stripped lines.

    Tries heading match first, then a fallback that scans for citation-shaped
    paragraphs. `source_label` is only used for log attribution.
    """
    matched_by = "heading"
    start_idx = _find_by_heading(lines)
    if start_idx is None:
        matched_by = "citation-pattern fallback"
        start_idx = _find_by_citation_pattern(lines)
    if start_idx is None:
        log.warning("%s: no bibliography section detected", source_label)
        raise LiteratureSectionNotFound(
            "Kein Literaturverzeichnis im Dokument gefunden."
        )

    body = "\n".join(p for p in lines[start_idx:] if p)
    if not body.strip():
        log.warning("%s: heading matched but body empty", source_label)
        raise LiteratureSectionNotFound(
            "Literaturverzeichnis-Überschrift gefunden, aber kein Inhalt."
        )
    log.info(
        "%s: bibliography found via %s at line %d (%d chars)",
        source_label, matched_by, start_idx, len(body),
    )
    return body


def _find_by_heading(lines: list[str]) -> int | None:
    for i, text in enumerate(lines):
        if text and _HEADING_PATTERN.match(text):
            return i + 1
    return None


def _find_by_citation_pattern(lines: list[str]) -> int | None:
    # Need at least 5 consecutive citation-shaped paragraphs to avoid
    # latching onto a single inline citation example.
    run_start = None
    run_len = 0
    for i, text in enumerate(lines):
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
