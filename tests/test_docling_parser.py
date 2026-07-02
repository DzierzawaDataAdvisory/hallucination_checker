"""Tests for the Docling-based bibliography extractor.

DocumentConverter is patched in via sys.modules so docling itself does not
need to be installed in the test environment. Each test injects a fake
DocumentConverter whose .convert() returns a stub document with a
predetermined iterate_items() sequence.
"""
from __future__ import annotations

import sys
import types
from contextlib import contextmanager

import pytest

from services.docling_parser import (
    LiteratureSectionNotFound,
    extract_literature_section_with_docling,
)


# --- Stub model ------------------------------------------------------------

class _FakeLabel:
    """Mimics docling's DocItemLabel enum: has .name compared to the
    docling_parser._HEADING_LABEL_NAMES set."""

    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return f"FakeLabel({self.name!r})"


class _FakeItem:
    def __init__(self, label_name: str, text: str):
        self.label = _FakeLabel(label_name)
        self.text = text


class _FakeDocument:
    def __init__(self, items_with_levels):
        # items_with_levels: list of (FakeItem, level)
        self._items = list(items_with_levels)

    def iterate_items(self):
        return iter(self._items)


class _FakeResult:
    def __init__(self, doc):
        self.document = doc


@contextmanager
def _patched_docling(items_with_levels=None, *, convert_raises=None, no_document=False):
    """Install a fake `docling.document_converter` module that yields a
    stub document. Removes it on exit."""

    fake_mod = types.ModuleType("docling.document_converter")

    class FakeConverter:
        def __init__(self):
            pass

        def convert(self, path):
            if convert_raises is not None:
                raise convert_raises
            if no_document:
                return types.SimpleNamespace(document=None)
            return _FakeResult(_FakeDocument(items_with_levels or []))

    fake_mod.DocumentConverter = FakeConverter

    parent = types.ModuleType("docling")
    parent.document_converter = fake_mod

    saved = {
        "docling": sys.modules.get("docling"),
        "docling.document_converter": sys.modules.get("docling.document_converter"),
    }
    sys.modules["docling"] = parent
    sys.modules["docling.document_converter"] = fake_mod
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


# --- Tests -----------------------------------------------------------------

def test_extracts_section_between_two_headings():
    items = [
        (_FakeItem("section_header", "Einleitung"), 1),
        (_FakeItem("text", "Hier ist der Fließtext der Arbeit."), 2),
        (_FakeItem("section_header", "Literaturverzeichnis"), 1),
        (_FakeItem("text", "Müller, A. (2019). Beispieltitel. Springer."), 2),
        (_FakeItem("text", "Schmidt, B. (2021). Anderer Titel. Beck."), 2),
        (_FakeItem("section_header", "Anhang A"), 1),
        (_FakeItem("text", "Zusatzinformationen, nicht Teil der Quellen."), 2),
    ]
    with _patched_docling(items):
        out = extract_literature_section_with_docling("/fake.docx")
    assert "Müller" in out
    assert "Schmidt" in out
    assert "Fließtext" not in out
    assert "Zusatzinformationen" not in out


def test_extracts_section_at_end_of_document():
    items = [
        (_FakeItem("title", "Meine Arbeit"), 0),
        (_FakeItem("text", "Body"), 1),
        (_FakeItem("section_header", "References"), 1),
        (_FakeItem("text", "Mueller, A. (2019). Title. Springer."), 2),
        (_FakeItem("text", "Weber, C. (2022). Other. Verlag."), 2),
    ]
    with _patched_docling(items):
        out = extract_literature_section_with_docling("/fake.pdf")
    assert "Mueller" in out
    assert "Weber" in out


def test_stops_at_same_level_heading_but_not_subheadings():
    items = [
        (_FakeItem("section_header", "Literaturverzeichnis"), 1),
        (_FakeItem("section_header", "Primärquellen"), 2),
        (_FakeItem("text", "Müller, A. (2019). Quelle. Springer."), 3),
        (_FakeItem("section_header", "Sekundärquellen"), 2),
        (_FakeItem("text", "Schmidt, B. (2021). Andere. Beck."), 3),
        (_FakeItem("section_header", "Anhang"), 1),
        (_FakeItem("text", "Sollte nicht enthalten sein."), 2),
    ]
    with _patched_docling(items):
        out = extract_literature_section_with_docling("/fake.docx")
    assert "Primärquellen" in out
    assert "Sekundärquellen" in out
    assert "Müller" in out
    assert "Schmidt" in out
    assert "Sollte nicht enthalten sein" not in out


def test_no_bibliography_section_raises_german():
    items = [
        (_FakeItem("section_header", "Einleitung"), 1),
        (_FakeItem("text", "Fließtext."), 2),
        (_FakeItem("section_header", "Diskussion"), 1),
        (_FakeItem("text", "Mehr Text."), 2),
    ]
    with _patched_docling(items):
        with pytest.raises(LiteratureSectionNotFound) as exc:
            extract_literature_section_with_docling("/fake.docx")
    assert "Kein Literaturverzeichnis" in str(exc.value)


def test_bibliography_heading_with_empty_body_raises_german():
    items = [
        (_FakeItem("section_header", "Literaturverzeichnis"), 1),
        (_FakeItem("section_header", "Anhang"), 1),
    ]
    with _patched_docling(items):
        with pytest.raises(LiteratureSectionNotFound) as exc:
            extract_literature_section_with_docling("/fake.docx")
    assert "kein Inhalt" in str(exc.value)


def test_convert_exception_is_wrapped_with_german_message():
    with _patched_docling(convert_raises=RuntimeError("PDF is encrypted")):
        with pytest.raises(LiteratureSectionNotFound) as exc:
            extract_literature_section_with_docling("/fake.pdf")
    assert "Docling" in str(exc.value)
    assert "PDF is encrypted" in str(exc.value)


def test_missing_document_attribute_raises_german():
    with _patched_docling(no_document=True):
        with pytest.raises(LiteratureSectionNotFound) as exc:
            extract_literature_section_with_docling("/fake.pdf")
    assert "Docling" in str(exc.value)


def test_heading_with_numeric_prefix_is_recognised():
    items = [
        (_FakeItem("section_header", "6. Literaturverzeichnis"), 1),
        (_FakeItem("text", "Müller, A. (2019). Beispieltitel. Springer."), 2),
    ]
    with _patched_docling(items):
        out = extract_literature_section_with_docling("/fake.docx")
    assert "Müller" in out


def test_quellen_heading_variant_recognised():
    items = [
        (_FakeItem("section_header", "Quellen"), 1),
        (_FakeItem("list_item", "Müller, A. (2019). Beispieltitel. Springer."), 2),
        (_FakeItem("list_item", "Schmidt, B. (2021). Anderer Titel. Beck."), 2),
    ]
    with _patched_docling(items):
        out = extract_literature_section_with_docling("/fake.docx")
    assert "Müller" in out
    assert "Schmidt" in out


def test_missing_docling_install_raises_runtimeerror(monkeypatch):
    # Simulate docling not being importable. We *remove* it from sys.modules
    # and block the import by raising on the parent package lookup.
    monkeypatch.setitem(sys.modules, "docling", None)
    monkeypatch.setitem(sys.modules, "docling.document_converter", None)
    with pytest.raises(RuntimeError) as exc:
        extract_literature_section_with_docling("/fake.docx")
    assert "docling ist nicht installiert" in str(exc.value)
