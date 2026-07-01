"""Tests for the PyMuPDF4LLM (Markdown) .pdf extractor variant.

Skipped entirely if pymupdf4llm / PyMuPDF aren't installed. Integration tests
use make_structured_pdf (real font hierarchy) because the md engine detects
headings by font size — the flat make_pdf fixture would merge everything into
one paragraph and defeat heading detection. The Markdown-flattening heuristics
are unit-tested directly against _flatten_md_line, which needs no PDF.
"""
from __future__ import annotations

import pytest

pytest.importorskip("fitz")
pytest.importorskip("pymupdf4llm")

from services.literature_section import LiteratureSectionNotFound  # noqa: E402
from services.pdf_parser_md import (  # noqa: E402
    _flatten_md_line,
    extract_literature_section,
)


# --- integration: through the real md engine --------------------------------

def test_german_heading_match(make_structured_pdf):
    path = make_structured_pdf([
        ("heading", "Einleitung"),
        ("body", "Hier ist der Fliesstext der Arbeit."),
        ("heading", "Literaturverzeichnis"),
        ("body", "Mueller, A. (2019). Beispieltitel. Springer."),
        ("body", "Schmidt, B. (2021). Anderer Titel. Beck."),
    ])
    out = extract_literature_section(path)
    assert "Mueller" in out
    assert "Schmidt" in out
    assert "Einleitung" not in out


def test_english_heading_match(make_structured_pdf):
    path = make_structured_pdf([
        ("heading", "Introduction"),
        ("body", "Body text."),
        ("heading", "References"),
        ("body", "Smith, J. (2020). Paper title. Journal X, 1(2), 3-4."),
    ])
    out = extract_literature_section(path)
    assert "Smith" in out


def test_markdown_markers_do_not_leak(make_structured_pdf):
    """The heading rendered as `# References` must be flattened — no stray
    Markdown markers survive into the returned bibliography text."""
    path = make_structured_pdf([
        ("heading", "Introduction"),
        ("body", "Body text."),
        ("heading", "Literaturverzeichnis"),
        ("body", "Mueller, A. (2019). Beispieltitel. Springer."),
        ("body", "Schmidt, B. (2021). Anderer Titel. Beck."),
    ])
    out = extract_literature_section(path)
    for marker in ("#", "**", "|--"):
        assert marker not in out


def test_scanned_pdf_without_text_layer_raises(make_pdf):
    path = make_pdf([[]])  # one empty page → no text layer
    with pytest.raises(LiteratureSectionNotFound) as exc:
        extract_literature_section(path)
    assert "durchsuchbaren Text" in str(exc.value)


def test_no_heading_no_pattern_raises(make_structured_pdf):
    path = make_structured_pdf([
        ("body", "Just some body text."),
        ("body", "More body text without any bibliography."),
    ])
    with pytest.raises(LiteratureSectionNotFound):
        extract_literature_section(path)


# --- unit: Markdown-line flattening -----------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("# Literaturverzeichnis", "Literaturverzeichnis"),
    ("### References", "References"),
    ("> a blockquote line", "a blockquote line"),
    ("- bullet item", "bullet item"),
    ("* bullet item", "bullet item"),
    ("**Mueller, A.** (2019). Titel.", "Mueller, A. (2019). Titel."),
    ("*Journal of Testing*, 12(3).", "Journal of Testing, 12(3)."),
    ("_Journal of Testing_, 12(3).", "Journal of Testing, 12(3)."),
    ("Mueller \\(2019\\). Titel.", "Mueller (2019). Titel."),
    ("| Autor | Jahr |", "Autor Jahr"),
    # pymupdf4llm emits HTML for underline/highlight it can't express in md.
    ("<u>http://ex.org/p_1</u>, Zugriff", "http://ex.org/p_1, Zugriff"),
    ("in: <mark>Proceedings X,</mark> 2008", "in: Proceedings X, 2008"),
    ("H<sub>2</sub>O und E=mc<sup>2</sup>", "H2O und E=mc2"),
    # A literal angle bracket in a title is NOT an HTML tag — leave it alone.
    ("On the case a < b in sorting", "On the case a < b in sorting"),
    ("plain reference line", "plain reference line"),
])
def test_flatten_unwraps_markdown(raw, expected):
    assert _flatten_md_line(raw) == expected


def test_flatten_drops_table_separator_rows():
    assert _flatten_md_line("|---|---|") is None
    assert _flatten_md_line("| :-- | --: |") is None
    assert _flatten_md_line("---") is None


def test_flatten_preserves_underscores_inside_words():
    """A URL / identifier with underscores must survive — only emphasis
    underscores (word-boundary wrapped) get unwrapped."""
    raw = "https://example.org/paper_id_2019 abgerufen."
    assert _flatten_md_line(raw) == "https://example.org/paper_id_2019 abgerufen."


def test_flatten_preserves_ordered_list_numbers():
    """Ordered-list "1." starts are kept — the citation-pattern fallback
    keys on numbered citation starts."""
    assert _flatten_md_line("1. Author A. Title one.") == "1. Author A. Title one."
