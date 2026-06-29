"""Shared test fixtures."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pytest
from docx import Document


# --- DOCX helpers -----------------------------------------------------------

def _write_docx(path: Path, paragraphs: Iterable[str]) -> Path:
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    doc.save(str(path))
    return path


@pytest.fixture
def make_docx(tmp_path):
    """Returns a function that writes a one-off .docx with the given paragraph
    texts and returns its absolute path."""
    counter = {"n": 0}

    def _factory(paragraphs: Iterable[str]) -> str:
        counter["n"] += 1
        path = tmp_path / f"doc_{counter['n']}.docx"
        _write_docx(path, paragraphs)
        return str(path)

    return _factory


# --- PDF helpers ------------------------------------------------------------

@pytest.fixture
def make_pdf(tmp_path):
    """Returns a function that writes a one-off .pdf. Pass a flat list of lines
    for a single page, or a list-of-lists for multiple pages. Each line is
    placed on its own row so the text layer extracts in reading order. Skips
    the test if PyMuPDF isn't installed."""
    fitz = pytest.importorskip("fitz")
    counter = {"n": 0}

    def _factory(pages) -> str:
        if pages and all(isinstance(p, str) for p in pages):
            pages = [pages]  # flat list of lines → single page
        counter["n"] += 1
        path = tmp_path / f"doc_{counter['n']}.pdf"
        doc = fitz.open()
        for page_lines in pages:
            page = doc.new_page()
            y = 72
            for line in page_lines:
                if line:
                    page.insert_text((72, y), line, fontsize=11)
                y += 16
            if not page_lines:
                # an empty page contributes no text layer (scanned-like)
                pass
        doc.save(str(path))
        doc.close()
        return str(path)

    return _factory


# --- Fake LLM ---------------------------------------------------------------

class _FakeMessage:
    def __init__(self, content: str):
        self.content = content


class FakeLLM:
    """Stand-in for ChatOpenAI.ainvoke that returns a queued sequence of
    string responses. Records every call's message contents."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.calls: list[list[str]] = []

    async def ainvoke(self, messages):
        self.calls.append([m.content for m in messages])
        if not self._responses:
            raise AssertionError("FakeLLM exhausted: no more queued responses")
        return _FakeMessage(self._responses.pop(0))


@pytest.fixture
def fake_llm(monkeypatch):
    """Returns a function `install(*responses) -> FakeLLM` that patches
    graph.llm.get_llm to return a FakeLLM with the queued responses."""
    import graph.llm as llm_module

    def _install(*responses: str) -> FakeLLM:
        fake = FakeLLM(list(responses))
        monkeypatch.setattr(llm_module, "get_llm", lambda: fake)
        return fake

    return _install
