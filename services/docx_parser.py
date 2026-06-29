"""Find and extract the bibliography section from a .docx file."""
from __future__ import annotations

import logging

from docx import Document

# Re-exported so existing importers (main.py, tests) keep working unchanged.
from services.literature_section import (  # noqa: F401
    LiteratureSectionNotFound,
    find_literature_section,
)


log = logging.getLogger("referenzpruefer.docx")


def extract_literature_section(path: str) -> str:
    """Return the bibliography text. Tries heading match first, then a
    fallback that scans for citation-shaped paragraphs."""
    doc = Document(path)
    paragraphs = [p.text.strip() for p in doc.paragraphs]
    return find_literature_section(paragraphs, source=f"docx {path}")
