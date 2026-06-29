"""Tests for the Gutachten template filler.

Most assertions read back from the produced .docx via python-docx — i.e.
the assertions exercise the same code path Word will use to render the
file. The visual-inspection artifact written to outputs/ is *not* what's
asserted on; the round-trip read is.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from docx import Document

from graph.gutachten_state import GutachtenField
from services.gutachten_filler import (
    CELL_MAP,
    DEFAULT_TEMPLATE_PATH,
    REVIEW_EMPTY,
    REVIEW_MARKER,
    UnknownFieldError,
    fill_gutachten,
)


@pytest.fixture
def dummy_fields() -> dict[str, GutachtenField]:
    return {
        "titel_de": GutachtenField(
            field_id="titel_de",
            value="Automatisierte Verifikation von Quellenangaben in Abschlussarbeiten",
            confidence=0.95,
            extraction_method="deckblatt_regex",
        ),
        "titel_en": GutachtenField(
            field_id="titel_en",
            value="Automated verification of bibliographic references in theses",
            confidence=0.90,
            extraction_method="deckblatt_regex",
        ),
        "verfasser": GutachtenField(
            field_id="verfasser",
            value="Max Mustermann",
            confidence=0.99,
            extraction_method="deckblatt_regex",
        ),
        "matrikelnummer": GutachtenField(
            field_id="matrikelnummer",
            value="3456789",
            confidence=0.99,
            extraction_method="deckblatt_regex",
        ),
        "betreuer": GutachtenField(
            field_id="betreuer",
            value="Prof. Dr. Georg Herzwurm",
            confidence=1.0,
            extraction_method="config",
        ),
        "problemstellung": GutachtenField(
            field_id="problemstellung",
            value=(
                "Studierende geben in Abschlussarbeiten Quellen an, deren Existenz "
                "und Inhalt nicht systematisch geprüft werden. Manuelle Prüfung skaliert "
                "nicht; LLM-generierte Texte enthalten zunehmend fabrizierte Referenzen."
            ),
            confidence=0.80,
            source_span="Kap. 1.1, Abs. 2",
            extraction_method="llm_kap1",
        ),
        "ziel": GutachtenField(
            field_id="ziel",
            value=(
                "Entwicklung eines lokal betriebenen Werkzeugs, das die Quellenangaben "
                "einer Abschlussarbeit gegen öffentliche Metadaten-APIs (CrossRef, "
                "Semantic Scholar, OpenAlex, arXiv) verifiziert."
            ),
            confidence=0.82,
            source_span="Kap. 1.2, Abs. 1",
            extraction_method="llm_kap1",
        ),
        "forschungsfragen": GutachtenField(
            field_id="forschungsfragen",
            value=(
                "1. Wie lässt sich die Existenz einer Quelle deterministisch verifizieren?\n"
                "2. Welche öffentlichen APIs liefern verlässliche Metadaten?\n"
                "3. Wie wird die Genauigkeit der Klassifikation gemessen?"
            ),
            confidence=0.78,
            source_span="Kap. 1.3",
            extraction_method="llm_kap1",
        ),
        "abgabedatum": GutachtenField(
            field_id="abgabedatum",
            value="14.04.2026",
            confidence=0.92,
            extraction_method="deckblatt_regex",
        ),
        "orthographie_kommentar": GutachtenField(
            field_id="orthographie_kommentar",
            value="LanguageTool: 12 Treffer (3 × Tippfehler, 9 × Stil).",
            confidence=0.85,
            extraction_method="formal_check",
        ),
        "zitierrichtlinien_kommentar": GutachtenField(
            field_id="zitierrichtlinien_kommentar",
            value=(
                "Referenz-Workflow: 27 von 31 Quellen verifiziert, 2 mismatch, "
                "2 not_found. Details siehe beiliegender Bericht."
            ),
            confidence=0.95,
            extraction_method="ref_workflow",
        ),
        "umfang_kommentar": GutachtenField(
            field_id="umfang_kommentar",
            value=(
                "62 Seiten, alle Pflichtverzeichnisse vorhanden "
                "(Inhalts-, Abbildungs-, Tabellen-, Abkürzungs-, Literaturverzeichnis)."
            ),
            confidence=0.95,
            extraction_method="formal_check",
        ),
    }


def test_cell_map_covers_only_stufe1_fields() -> None:
    assert set(CELL_MAP) == {
        "titel_de", "titel_en", "verfasser", "matrikelnummer", "betreuer",
        "problemstellung", "ziel", "forschungsfragen", "abgabedatum",
        "orthographie_kommentar", "zitierrichtlinien_kommentar", "umfang_kommentar",
    }


def test_template_exists_and_opens() -> None:
    assert DEFAULT_TEMPLATE_PATH.exists(), (
        "Run `python -m tools.dotx_to_docx data/<src>.dotx templates/gutachten_vorlage.docx` "
        "to (re)generate the template."
    )
    doc = Document(str(DEFAULT_TEMPLATE_PATH))
    # Shape guard: filler indexes are bound to these dimensions.
    shapes = [(len(t.rows), len(t.columns)) for t in doc.tables]
    assert shapes == [(9, 2), (2, 1), (9, 4), (4, 4), (3, 4)], shapes


def test_fill_writes_each_field_to_its_cell(
    tmp_path: Path, dummy_fields: dict[str, GutachtenField]
) -> None:
    out = tmp_path / "filled.docx"
    fill_gutachten(dummy_fields, out)

    doc = Document(str(out))
    for field_id, field in dummy_fields.items():
        ti, ri, ci = CELL_MAP[field_id]
        cell = doc.tables[ti].rows[ri].cells[ci]
        # The first line of multi-line fields lives in the first paragraph;
        # joining all paragraphs with \n round-trips the original text.
        rendered = "\n".join(p.text for p in cell.paragraphs)
        assert field.value is not None
        # Whole value preserved (filler doesn't truncate or reformat)
        assert field.value in rendered, (
            f"{field_id} value missing — got {rendered!r}"
        )
        # No review marker on confident fields
        assert REVIEW_MARKER not in rendered
        assert REVIEW_EMPTY not in rendered


def test_fill_marks_needs_review_field(tmp_path: Path) -> None:
    fields = {
        "verfasser": GutachtenField(
            field_id="verfasser",
            value="Unsicher Erkannt",
            confidence=0.30,
            needs_review=True,
            extraction_method="deckblatt_regex",
        ),
    }
    out = tmp_path / "review.docx"
    fill_gutachten(fields, out)

    doc = Document(str(out))
    ti, ri, ci = CELL_MAP["verfasser"]
    cell_text = doc.tables[ti].rows[ri].cells[ci].text
    assert cell_text.startswith(REVIEW_MARKER)
    assert "Unsicher Erkannt" in cell_text


def test_fill_marks_needs_review_empty_value(tmp_path: Path) -> None:
    fields = {
        "matrikelnummer": GutachtenField(
            field_id="matrikelnummer",
            value=None,
            confidence=0.0,
            needs_review=True,
            extraction_method="deckblatt_regex",
        ),
    }
    out = tmp_path / "empty_review.docx"
    fill_gutachten(fields, out)

    doc = Document(str(out))
    ti, ri, ci = CELL_MAP["matrikelnummer"]
    assert doc.tables[ti].rows[ri].cells[ci].text == REVIEW_EMPTY


def test_unknown_field_raises(tmp_path: Path) -> None:
    fields = {
        "vortrag_kommentar": GutachtenField(  # not in CELL_MAP for Stufe 1
            field_id="vortrag_kommentar",
            value="x",
        ),
    }
    with pytest.raises(UnknownFieldError):
        fill_gutachten(fields, tmp_path / "nope.docx")


def test_partial_fill_leaves_other_cells_empty(tmp_path: Path) -> None:
    fields = {
        "titel_de": GutachtenField(field_id="titel_de", value="Nur ein Titel"),
    }
    out = tmp_path / "partial.docx"
    fill_gutachten(fields, out)

    doc = Document(str(out))
    # Filled cell present
    assert doc.tables[0].rows[0].cells[1].text == "Nur ein Titel"
    # Other Stammdaten cells remain empty (untouched template content)
    for ri in (1, 2, 3, 4, 5, 6, 7, 8):
        assert doc.tables[0].rows[ri].cells[1].text == ""


def test_multiline_value_round_trips(tmp_path: Path) -> None:
    fields = {
        "forschungsfragen": GutachtenField(
            field_id="forschungsfragen",
            value="1. Erste Frage?\n2. Zweite Frage?\n3. Dritte Frage?",
        ),
    }
    out = tmp_path / "multiline.docx"
    fill_gutachten(fields, out)

    doc = Document(str(out))
    ti, ri, ci = CELL_MAP["forschungsfragen"]
    cell = doc.tables[ti].rows[ri].cells[ci]
    # python-docx surfaces each line as its own paragraph.
    paras = [p.text for p in cell.paragraphs]
    assert paras == ["1. Erste Frage?", "2. Zweite Frage?", "3. Dritte Frage?"]
