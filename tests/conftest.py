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


@pytest.fixture
def make_structured_pdf(tmp_path):
    """Writes a one-off .pdf with real font hierarchy so PyMuPDF4LLM's
    heading detection fires (a large-font line becomes `# heading`). Pass a
    list of (kind, text) pairs where kind is 'heading' or 'body'. Skips the
    test if PyMuPDF or pymupdf4llm is missing."""
    fitz = pytest.importorskip("fitz")
    pytest.importorskip("pymupdf4llm")
    counter = {"n": 0}

    def _factory(blocks) -> str:
        counter["n"] += 1
        path = tmp_path / f"structured_{counter['n']}.pdf"
        doc = fitz.open()
        page = doc.new_page()
        y = 72
        for kind, text in blocks:
            if kind == "heading":
                y += 24  # extra gap above headings so they read as a block
                page.insert_text((72, y), text, fontsize=20)
                y += 32
            else:
                page.insert_text((72, y), text, fontsize=11)
                y += 20
        doc.save(str(path))
        doc.close()
        return str(path)

    return _factory


# --- Fake LLM ---------------------------------------------------------------

class _FakeMessage:
    def __init__(self, content: str):
        self.content = content


class _FakeChunk:
    """One astream delta: `content` text plus optional `reasoning_content`
    (surfaced via additional_kwargs, mirroring langchain-openai)."""

    def __init__(self, content: str = "", reasoning: str | None = None):
        self.content = content
        self.additional_kwargs = {"reasoning_content": reasoning} if reasoning else {}


class FakeLLM:
    """Stand-in for ChatOpenAI that returns a queued sequence of string
    responses. Records every call's message contents. Supports both the
    one-shot `ainvoke` path and the streaming `astream` path — the latter
    chunks the queued response into single characters so tests can observe
    incremental deltas reaching a sink."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.calls: list[list[str]] = []

    def _next(self, messages) -> str:
        self.calls.append([m.content for m in messages])
        if not self._responses:
            raise AssertionError("FakeLLM exhausted: no more queued responses")
        return self._responses.pop(0)

    async def ainvoke(self, messages):
        return _FakeMessage(self._next(messages))

    async def astream(self, messages):
        text = self._next(messages)
        # If the response carries an inline <think> block, emit its body as a
        # reasoning_content delta (like vLLM) and the remainder as content, so
        # both sink paths are exercised. Otherwise stream content char by char.
        import re as _re
        m = _re.match(r"\s*<think>(.*?)</think>(.*)", text, _re.DOTALL)
        if m:
            yield _FakeChunk(reasoning=m.group(1))
            for ch in m.group(2):
                yield _FakeChunk(content=ch)
        else:
            for ch in text:
                yield _FakeChunk(content=ch)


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
