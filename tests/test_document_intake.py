"""Tests für Stufe 1 des Einlese-Workflows (ganzes Dokument -> Text/Markdown)."""
from __future__ import annotations

import pytest
from docx import Document

from services.document_intake import DocumentReadError, read_document


def test_docx_returns_paragraphs_in_order(make_docx):
    path = make_docx(["Einleitung", "", "Erster Absatz.", "Zweiter Absatz."])
    out = read_document(path)
    assert out.splitlines() == ["Einleitung", "Erster Absatz.", "Zweiter Absatz."]


def test_docx_includes_table_cells(tmp_path):
    doc = Document()
    doc.add_paragraph("Vor der Tabelle")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Kennzahl"
    table.cell(0, 1).text = "Wert"
    doc.add_paragraph("Nach der Tabelle")
    path = tmp_path / "mit_tabelle.docx"
    doc.save(str(path))

    out = read_document(str(path))
    # Reihenfolge bleibt Dokumentreihenfolge, Tabellenzeile als Pipe-Zeile.
    assert out.splitlines() == [
        "Vor der Tabelle",
        "Kennzahl | Wert",
        "Nach der Tabelle",
    ]


def test_empty_docx_raises(make_docx):
    path = make_docx(["", "   "])
    with pytest.raises(DocumentReadError):
        read_document(path)


def test_unsupported_extension_raises(tmp_path):
    path = tmp_path / "arbeit.txt"
    path.write_text("egal", encoding="utf-8")
    with pytest.raises(DocumentReadError, match="Nicht unterstütztes Dateiformat"):
        read_document(str(path))


def test_pdf_returns_markdown(make_pdf):
    pytest.importorskip("pymupdf4llm")
    path = make_pdf([
        ["Kapitel 1", "Erste Seite der Arbeit."],
        ["Kapitel 2", "Zweite Seite der Arbeit."],
    ])
    out = read_document(path)
    assert "Erste Seite der Arbeit." in out
    assert "Zweite Seite der Arbeit." in out
