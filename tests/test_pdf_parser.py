"""Tests for the .pdf bibliography extractor. Skipped if PyMuPDF is absent."""
from __future__ import annotations

import pytest

pytest.importorskip("fitz")

from services.literature_section import LiteratureSectionNotFound  # noqa: E402
from services.pdf_parser import extract_literature_section  # noqa: E402


def test_german_heading_match(make_pdf):
    path = make_pdf([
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


def test_english_heading_match(make_pdf):
    path = make_pdf([
        "Introduction",
        "Body text.",
        "References",
        "Smith, J. (2020). Paper title. Journal X, 1(2), 3-4.",
    ])
    out = extract_literature_section(path)
    assert "Smith" in out


def test_pattern_fallback_matches_numbered_citations(make_pdf):
    path = make_pdf([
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


def test_page_number_lines_are_dropped(make_pdf):
    path = make_pdf([
        "Literaturverzeichnis",
        "Müller, A. (2019). Beispieltitel. Springer.",
        "42",
        "Schmidt, B. (2021). Anderer Titel. Beck.",
    ])
    out = extract_literature_section(path)
    assert "Müller" in out and "Schmidt" in out
    # The standalone page number must not survive into the reference text.
    assert "\n42\n" not in f"\n{out}\n"


def test_running_header_is_removed(make_pdf):
    header = "Max Mustermann — Masterarbeit 2026"
    path = make_pdf([
        [header, "Literaturverzeichnis", "Müller, A. (2019). Titel eins. Springer."],
        [header, "Schmidt, B. (2021). Titel zwei. Beck."],
        [header, "Weber, C. (2022). Titel drei. Wiley."],
        [header, "Klein, D. (2023). Titel vier. de Gruyter."],
    ])
    out = extract_literature_section(path)
    assert "Müller" in out and "Klein" in out
    assert header not in out


def test_scanned_pdf_without_text_layer_raises(make_pdf):
    path = make_pdf([[]])  # one empty page → no text layer
    with pytest.raises(LiteratureSectionNotFound) as exc:
        extract_literature_section(path)
    assert "durchsuchbaren Text" in str(exc.value)


def test_no_heading_no_pattern_raises(make_pdf):
    path = make_pdf([
        "Just some body text.",
        "More body text without any bibliography.",
    ])
    with pytest.raises(LiteratureSectionNotFound):
        extract_literature_section(path)
