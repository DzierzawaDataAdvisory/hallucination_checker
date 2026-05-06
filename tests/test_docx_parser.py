"""Tests for the bibliography section extractor."""
from __future__ import annotations

import pytest

from services.docx_parser import (
    LiteratureSectionNotFound,
    extract_literature_section,
)


def test_german_heading_match(make_docx):
    path = make_docx([
        "Einleitung",
        "Hier ist der Fließtext der Arbeit.",
        "Literaturverzeichnis",
        "Müller, A. (2019). Beispieltitel. Springer.",
        "Schmidt, B. (2021). Anderer Titel. Beck.",
    ])
    out = extract_literature_section(path)
    assert "Müller" in out
    assert "Schmidt" in out
    assert "Einleitung" not in out
    assert "Fließtext" not in out


def test_english_heading_match(make_docx):
    path = make_docx([
        "Introduction",
        "Body text.",
        "References",
        "Smith, J. (2020). Paper title. Journal X, 1(2), 3–4.",
    ])
    out = extract_literature_section(path)
    assert "Smith" in out


def test_numbered_heading_match(make_docx):
    """A heading like '9. Literaturverzeichnis' must still be detected."""
    path = make_docx([
        "1. Einleitung",
        "Text.",
        "9. Literaturverzeichnis",
        "Author, X. (2022). Some work.",
    ])
    out = extract_literature_section(path)
    assert "Author" in out


def test_heading_with_trailing_colon(make_docx):
    path = make_docx([
        "Body.",
        "References:",
        "Author, X. (2022). Some work.",
    ])
    out = extract_literature_section(path)
    assert "Author" in out


def test_keyword_inside_body_text_does_not_match(make_docx):
    """The word 'Literatur' appearing inside body prose must not trigger."""
    path = make_docx([
        "Diskussion der Literatur dieser Disziplin im Vergleich zu früheren Arbeiten.",
        "Weiterer Fließtext ohne Literaturverzeichnis-Heading.",
    ])
    with pytest.raises(LiteratureSectionNotFound):
        extract_literature_section(path)


def test_pattern_fallback_matches_numbered_citations(make_docx):
    """No heading, but enough citation-shaped paragraphs in a row."""
    path = make_docx([
        "Body text.",
        "[1] Author A. Title one.",
        "[2] Author B. Title two.",
        "[3] Author C. Title three.",
        "[4] Author D. Title four.",
        "[5] Author E. Title five.",
    ])
    out = extract_literature_section(path)
    assert "Title one" in out
    assert "Body text" not in out


def test_pattern_fallback_requires_run_of_at_least_five(make_docx):
    """A handful of citation-shaped lines isn't enough — could be examples."""
    path = make_docx([
        "Body.",
        "[1] A. Foo.",
        "[2] B. Bar.",
        "[3] C. Baz.",
    ])
    with pytest.raises(LiteratureSectionNotFound):
        extract_literature_section(path)


def test_no_heading_no_pattern_raises(make_docx):
    path = make_docx([
        "Just some body text.",
        "More body text.",
    ])
    with pytest.raises(LiteratureSectionNotFound):
        extract_literature_section(path)


def test_heading_with_empty_body_raises(make_docx):
    path = make_docx([
        "Body.",
        "Literaturverzeichnis",
        "",
        "",
    ])
    with pytest.raises(LiteratureSectionNotFound):
        extract_literature_section(path)
