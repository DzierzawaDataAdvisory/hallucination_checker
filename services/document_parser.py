"""Dispatch bibliography extraction to the right parser by file extension.

Both parsers return the same thing — the bibliography section as a single
string — so the graph's extraction node stays format-agnostic.
"""
from __future__ import annotations

import os

from services.literature_section import LiteratureSectionNotFound

SUPPORTED_EXTENSIONS = (".docx", ".pdf")


def extract_bibliography(path: str) -> str:
    """Extract the bibliography text from a .docx or .pdf file.

    Parsers are imported lazily so a missing optional dependency (e.g.
    PyMuPDF for PDFs) only surfaces when that format is actually used.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".docx":
        from services.docx_parser import extract_literature_section
        return extract_literature_section(path)
    if ext == ".pdf":
        from services.pdf_parser import extract_literature_section
        return extract_literature_section(path)
    raise LiteratureSectionNotFound(
        f"Nicht unterstütztes Dateiformat: {ext or '(keine Endung)'}. "
        "Erlaubt sind .docx und .pdf."
    )
