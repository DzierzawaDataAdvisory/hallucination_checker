"""Tests for the format dispatcher that routes .docx/.pdf to the right parser."""
from __future__ import annotations

import pytest

from services.document_parser import extract_bibliography
from services.literature_section import LiteratureSectionNotFound


def test_dispatches_docx(make_docx):
    path = make_docx([
        "Literaturverzeichnis",
        "Müller, A. (2019). Beispieltitel. Springer.",
    ])
    out = extract_bibliography(path)
    assert "Müller" in out


def test_dispatches_pdf(make_pdf):
    path = make_pdf([
        "Literaturverzeichnis",
        "Müller, A. (2019). Beispieltitel. Springer.",
    ])
    out = extract_bibliography(path)
    assert "Müller" in out


def test_unsupported_extension_raises(tmp_path):
    p = tmp_path / "thesis.txt"
    p.write_text("irrelevant", encoding="utf-8")
    with pytest.raises(LiteratureSectionNotFound) as exc:
        extract_bibliography(str(p))
    assert ".docx" in str(exc.value) and ".pdf" in str(exc.value)


def test_missing_extension_raises(tmp_path):
    p = tmp_path / "thesis"
    p.write_text("irrelevant", encoding="utf-8")
    with pytest.raises(LiteratureSectionNotFound):
        extract_bibliography(str(p))


def test_extension_match_is_case_insensitive(make_docx, tmp_path):
    src = make_docx([
        "Literaturverzeichnis",
        "Müller, A. (2019). Beispieltitel. Springer.",
    ])
    upper = tmp_path / "THESIS.DOCX"
    upper.write_bytes(open(src, "rb").read())
    out = extract_bibliography(str(upper))
    assert "Müller" in out
