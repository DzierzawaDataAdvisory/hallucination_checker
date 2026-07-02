"""Docling-based bibliography extractor.

Alternative to services.docx_parser / services.pdf_parser. Where the legacy
parsers extract a flat list of lines and rely on bibliography_finder's
heading/citation-pattern heuristic, this backend uses Docling's native
section structure: it walks the document tree, locates the bibliography
section by matching its SECTION_HEADER text, and collects everything until
the next heading at the same or higher level.

Activated by PARSER_BACKEND=docling. Lazy-imports docling so the legacy
path doesn't pay the import cost.
"""
from __future__ import annotations

import logging

from services.bibliography_finder import (
    LiteratureSectionNotFound,
    _HEADING_PATTERN,
)


log = logging.getLogger("referenzpruefer.docling")

__all__ = ["LiteratureSectionNotFound", "extract_literature_section_with_docling"]


_HEADING_LABEL_NAMES = {"section_header", "title"}


def _is_heading(label) -> bool:
    """Defensive label check that survives DocItemLabel API changes
    across docling versions (enum vs string vs different module path)."""
    if label is None:
        return False
    name = getattr(label, "name", None) or getattr(label, "value", None) or str(label)
    return str(name).lower() in _HEADING_LABEL_NAMES


def extract_literature_section_with_docling(path: str) -> str:
    """Return the bibliography text from a DOCX or PDF file using Docling.

    Unified entry point — DocumentConverter handles both formats. Raises
    LiteratureSectionNotFound (with German messages, consistent with the
    legacy parsers) on conversion failures or when no bibliography section
    is found.
    """
    try:
        from docling.document_converter import DocumentConverter
    except ImportError as e:
        raise RuntimeError(
            "PARSER_BACKEND=docling, aber docling ist nicht installiert. "
            "pip install docling"
        ) from e

    try:
        converter = DocumentConverter()
        result = converter.convert(path)
    except Exception as e:
        # Docling raises various exceptions for encrypted/corrupt/scanned
        # PDFs and unsupported formats. Collapse to a single user-facing
        # error so the route layer can render it.
        log.warning("docling: convert(%s) failed: %s", path, e)
        raise LiteratureSectionNotFound(
            f"Dokument konnte mit Docling nicht gelesen werden: {e}"
        ) from e

    doc = getattr(result, "document", None)
    if doc is None:
        log.warning("docling: convert(%s) returned no document", path)
        raise LiteratureSectionNotFound(
            "Dokument konnte mit Docling nicht gelesen werden."
        )

    in_section = False
    section_level: int | None = None
    collected: list[str] = []

    for item, level in doc.iterate_items():
        text = (getattr(item, "text", "") or "").strip()
        label = getattr(item, "label", None)
        heading = _is_heading(label)

        if not in_section:
            if heading and text and _HEADING_PATTERN.match(text):
                in_section = True
                section_level = level
                log.info(
                    "docling %s: bibliography section '%s' found at level %d",
                    path, text, level,
                )
            continue

        # We're inside the bibliography section. Stop at the next heading
        # that is at the same level or higher (i.e. <= section_level).
        if heading and section_level is not None and level <= section_level:
            break
        if text:
            collected.append(text)

    if not in_section:
        log.warning("docling %s: no bibliography section detected", path)
        raise LiteratureSectionNotFound(
            "Kein Literaturverzeichnis im Dokument gefunden."
        )

    body = "\n".join(collected)
    if not body.strip():
        log.warning(
            "docling %s: bibliography heading matched but body empty", path
        )
        raise LiteratureSectionNotFound(
            "Literaturverzeichnis-Überschrift gefunden, aber kein Inhalt."
        )

    log.info("docling %s: %d chars extracted", path, len(body))
    return body
