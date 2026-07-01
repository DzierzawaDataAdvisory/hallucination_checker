"""Tests for the .pdf bibliography extractor. Skipped if PyMuPDF is absent."""
from __future__ import annotations

import pytest

pytest.importorskip("fitz")

from services.literature_section import LiteratureSectionNotFound  # noqa: E402
from services.pdf_parser import (  # noqa: E402
    _clean_bibliography_body,
    extract_literature_section,
)


# ---------------------------------------------------------------------------
# Section detection (PDF integration)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Running-header / page-number cleaning (PDF integration)
# ---------------------------------------------------------------------------

def test_running_header_and_page_number_block_removed(make_pdf):
    """The top-of-page 'heading + page number' block that PDFs inject at every
    page break must be stripped, references preserved."""
    path = make_pdf([
        ["10. Literaturverzeichnis", "Abedjan, Z. (2016), Profiling data, in: VLDB."],
        ["10. Literaturverzeichnis", "cx", "Baars, H. (2016), Predictive Analytics, Berlin."],
        ["10. Literaturverzeichnis", "cxi", "Weber, C. (2022), Titel drei, Wiley."],
    ])
    out = extract_literature_section(path)
    lines = out.splitlines()
    assert "Abedjan" in out and "Baars" in out and "Weber" in out
    assert "10. Literaturverzeichnis" not in lines
    assert "cx" not in lines and "cxi" not in lines


def test_title_running_header_removed_by_frequency(make_pdf):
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


def test_wrapped_page_range_number_is_preserved(make_pdf):
    """Regression: a wrapped page-range continuation ('444' of 'S.436-444') is
    content in the reading flow, not a page number — it must survive."""
    path = make_pdf([
        "Literaturverzeichnis",
        "LeCun, Y. (2015), Deep learning, in: Nature, 521, 2015, S.436-",
        "444",
        "Müller, A. (2019), Titel. Springer.",
    ])
    out = extract_literature_section(path)
    assert "444" in out
    assert "S.436-" in out


# ---------------------------------------------------------------------------
# _clean_bibliography_body — the cleaning logic, tested directly
# ---------------------------------------------------------------------------

def test_clean_strips_leading_page_number_and_running_header():
    body = "cix\n10. Literaturverzeichnis\nAbedjan, Z. (2016), Profiling data."
    out = _clean_bibliography_body(body)
    assert out == "Abedjan, Z. (2016), Profiling data."


def test_clean_strips_header_number_block_between_references():
    body = (
        "Azerual, O. (2022), Data Lake, in: Procedia, S.3-16\n"
        "10. Literaturverzeichnis\n"
        "cx\n"
        "Baars, H. (2016), Predictive Analytics, Berlin."
    )
    out = _clean_bibliography_body(body).splitlines()
    assert out == [
        "Azerual, O. (2022), Data Lake, in: Procedia, S.3-16",
        "Baars, H. (2016), Predictive Analytics, Berlin.",
    ]


def test_clean_preserves_wrapped_page_range_number():
    body = "LeCun, Y. (2015), Deep learning, in: Nature, 521, 2015, S.436-\n444\nMüller, A. (2019), Titel."
    out = _clean_bibliography_body(body).splitlines()
    assert "444" in out


def test_clean_preserves_standalone_number_in_flow():
    """A lone number not adjacent to a running header stays (could be a wrapped
    volume/page fragment)."""
    body = "Reference one, in: Journal, 2020\n42\nReference two, in: Journal, 2021"
    out = _clean_bibliography_body(body).splitlines()
    assert "42" in out


def test_clean_removes_repeated_title_header():
    header = "Max Mustermann Masterarbeit"
    body = "\n".join([
        "Ref A, 2020", header, "Ref B, 2021", header, "Ref C, 2022", header, "Ref D, 2023",
    ])
    out = _clean_bibliography_body(body)
    assert header not in out
    assert "Ref A" in out and "Ref D" in out
