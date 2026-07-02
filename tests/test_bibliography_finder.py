"""Tests for the format-agnostic bibliography-section finder."""
from __future__ import annotations

import pytest

from services.bibliography_finder import (
    LiteratureSectionNotFound,
    find_bibliography_section,
)


def test_german_heading_match_on_lines():
    out = find_bibliography_section([
        "Einleitung",
        "Hier ist der Fließtext der Arbeit.",
        "Literaturverzeichnis",
        "Müller, A. (2019). Beispieltitel. Springer.",
        "Schmidt, B. (2021). Anderer Titel. Beck.",
    ])
    assert "Müller" in out
    assert "Schmidt" in out
    assert "Einleitung" not in out
    assert "Fließtext" not in out


def test_english_heading_match_on_lines():
    out = find_bibliography_section([
        "Introduction",
        "Body text.",
        "References",
        "Smith, J. (2020). Paper title. Journal X, 1(2), 3–4.",
    ])
    assert "Smith" in out


def test_numbered_heading_match_on_lines():
    out = find_bibliography_section([
        "1. Einleitung",
        "Text.",
        "9. Literaturverzeichnis",
        "Author, X. (2022). Some work.",
    ])
    assert "Author" in out


def test_heading_with_trailing_colon_on_lines():
    out = find_bibliography_section([
        "Body.",
        "References:",
        "Author, X. (2022). Some work.",
    ])
    assert "Author" in out


def test_keyword_inside_body_text_does_not_match_on_lines():
    with pytest.raises(LiteratureSectionNotFound):
        find_bibliography_section([
            "Diskussion der Literatur dieser Disziplin im Vergleich zu früheren Arbeiten.",
            "Weiterer Fließtext ohne Literaturverzeichnis-Heading.",
        ])


def test_pattern_fallback_matches_numbered_citations_on_lines():
    out = find_bibliography_section([
        "Body text.",
        "[1] Author A. Title one.",
        "[2] Author B. Title two.",
        "[3] Author C. Title three.",
        "[4] Author D. Title four.",
        "[5] Author E. Title five.",
    ])
    assert "Title one" in out
    assert "Body text" not in out


def test_pattern_fallback_requires_run_of_at_least_five_on_lines():
    with pytest.raises(LiteratureSectionNotFound):
        find_bibliography_section([
            "Body.",
            "[1] A. Foo.",
            "[2] B. Bar.",
            "[3] C. Baz.",
        ])


def test_no_heading_no_pattern_raises_on_lines():
    with pytest.raises(LiteratureSectionNotFound):
        find_bibliography_section([
            "Just some body text.",
            "More body text.",
        ])


def test_heading_with_empty_body_raises_on_lines():
    with pytest.raises(LiteratureSectionNotFound):
        find_bibliography_section([
            "Body.",
            "Literaturverzeichnis",
            "",
            "",
        ])


def test_source_label_appears_in_logs(caplog):
    import logging
    caplog.set_level(logging.INFO, logger="referenzpruefer.finder")
    find_bibliography_section(
        ["Body.", "References", "Smith, J. (2020). Paper."],
        source_label="pdf /tmp/example.pdf",
    )
    assert any("pdf /tmp/example.pdf" in r.message for r in caplog.records)
