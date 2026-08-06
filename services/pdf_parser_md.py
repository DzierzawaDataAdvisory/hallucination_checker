"""PyMuPDF4LLM-based variant of the .pdf bibliography extractor.

Parallel implementation to services.pdf_parser, kept side-by-side so the two
can be A/B compared (route here with the PDF_PARSER=md env var, or run
scripts/compare_pdf_parsers.py). The only variable under test is the
extraction engine — the section finder and the post-section running-header /
page-number cleaning (_clean_bibliography_body) are shared with the plain-text
path, so any quality difference is attributable to the engine alone.

Difference in engine: instead of PyMuPDF's plain reading-order text layer,
this renders the PDF to structured Markdown via pymupdf4llm. That markdown
detects headings by font hierarchy (a real "Literaturverzeichnis" heading
becomes `# Literaturverzeichnis`) and reflows wrapped lines into paragraphs.
Both cut both ways: headings become unambiguous, but adjacent references with
tight spacing can be merged onto one line. We flatten the markdown markers
(#, **, _, table pipes) back to plain lines before handing them to the shared
find_literature_section, so heading/citation heuristics stay identical.

Out of scope, same as the plain-text path: scanned / image-only PDFs (no text
layer) raise a clear error rather than returning garbage; OCR is not supported.
"""
from __future__ import annotations

import logging
import re
import unicodedata

try:  # Optional deps: keep import-safe so the suite collects without them.
    import pymupdf4llm
except ImportError:  # pragma: no cover - exercised only on machines lacking it
    pymupdf4llm = None

try:
    import fitz  # PyMuPDF — used to probe password / text-layer before rendering
except ImportError:  # pragma: no cover - import guard
    fitz = None

from services.literature_section import (
    LiteratureSectionNotFound,
    find_literature_section,
)
# Reuse the plain-text path's post-section cleaning so the two variants differ
# ONLY in the extraction engine, not the running-header / page-number handling.
from services.pdf_parser import _clean_bibliography_body


log = logging.getLogger("referenzpruefer.pdf.md")


# --- Markdown -> plain-text flattening --------------------------------------
# A separator/rule row made only of pipes, colons, dashes and spaces
# (Markdown table underline "|---|:--:|" or a thematic break "---"). Dropped.
_MD_TABLE_SEP = re.compile(r"^[\s|:\-]*-[\s|:\-]*$")

# Leading block markers we flatten to plain text: ATX headings (#), blockquotes
# (>), unordered-list bullets (-, *, +). Ordered-list "1." is deliberately left
# intact — the citation-pattern fallback keys on numbered starts ("[1]", "1.").
_MD_BLOCK_PREFIX = re.compile(r"^\s{0,3}(?:#{1,6}\s+|>\s?|[-*+]\s+)")

# Inline HTML pymupdf4llm emits for formatting Markdown can't express:
# underline <u>, highlight <mark>, strikethrough <s>/<del>, sub/superscript,
# line breaks <br>. Whitelisted (not a generic <[^>]+> strip) so a literal
# angle bracket in a title — e.g. "a < b" — is never mistaken for a tag.
_MD_HTML_TAG = re.compile(
    r"</?(?:b|i|u|s|del|ins|mark|sub|sup|br|strong|em|span)\s*/?>",
    re.IGNORECASE,
)

# Inline emphasis spans -> inner text. Bold first, then the two italic forms.
# The underscore form only unwraps when the underscores are NOT inside a word,
# so URLs / identifiers like some_doi_id survive untouched.
_MD_BOLD = re.compile(r"\*\*(.+?)\*\*")
_MD_ITALIC_STAR = re.compile(r"(?<!\*)\*(?!\*)([^*]+?)\*(?!\*)")
_MD_ITALIC_US = re.compile(r"(?<!\w)_(?=\S)(.+?)(?<=\S)_(?!\w)")

# Backslash-escaped punctuation pymupdf4llm emits for literals, e.g. "\(2019\)".
_MD_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+.!\-])")

_WHITESPACE = re.compile(r"\s{2,}")


def extract_literature_section(path: str) -> str:
    """Return the bibliography text from a .pdf via the Markdown engine, or
    raise LiteratureSectionNotFound if no usable text / section is present.
    Same contract as services.pdf_parser.extract_literature_section."""
    lines = _extract_lines(path)
    body = find_literature_section(lines, source=f"pdf-md {path}")
    return _clean_bibliography_body(body)


def extract_markdown(path: str) -> str:
    """Return the full, unflattened Markdown for the whole document. Not used
    by the graph — handy for eyeballing what the engine produced during an
    A/B comparison (scripts/compare_pdf_parsers.py)."""
    if pymupdf4llm is None or fitz is None:  # pragma: no cover - import guard
        raise LiteratureSectionNotFound(
            "PDF-Markdown-Unterstützung fehlt: pymupdf4llm ist nicht installiert."
        )
    doc = fitz.open(path)
    try:
        if doc.needs_pass:
            raise LiteratureSectionNotFound(
                "PDF ist passwortgeschützt und kann nicht gelesen werden."
            )
        return pymupdf4llm.to_markdown(doc, show_progress=False)
    finally:
        doc.close()


def _extract_lines(path: str) -> list[str]:
    if pymupdf4llm is None or fitz is None:  # pragma: no cover - import guard
        raise LiteratureSectionNotFound(
            "PDF-Markdown-Unterstützung fehlt: pymupdf4llm ist nicht installiert."
        )

    doc = fitz.open(path)
    try:
        if doc.needs_pass:
            raise LiteratureSectionNotFound(
                "PDF ist passwortgeschützt und kann nicht gelesen werden."
            )
        # Probe the raw text layer first: pymupdf4llm returns "" for an
        # image-only PDF just like get_text does, but probing keeps the
        # scanned-PDF error identical to the plain-text path.
        text_chars = sum(len(page.get_text("text").strip()) for page in doc)
        if text_chars == 0:
            raise LiteratureSectionNotFound(
                "PDF enthält keinen durchsuchbaren Text (evtl. eingescannt). "
                "OCR wird nicht unterstützt."
            )
        chunks = pymupdf4llm.to_markdown(
            doc, page_chunks=True, show_progress=False
        )
    finally:
        doc.close()

    lines: list[str] = []
    for chunk in chunks:
        # NFKC folds ligatures (ﬁ→fi) and compatibility glyphs to plain ASCII,
        # matching the plain-text path; German umlauts and ß are untouched.
        md = unicodedata.normalize("NFKC", chunk.get("text", ""))
        for raw in md.splitlines():
            flat = _flatten_md_line(raw.strip())
            if flat:  # drops both None (table rules) and "" (blank lines)
                lines.append(flat)
    return lines


def strip_inline_html(text: str) -> str:
    """Die von pymupdf4llm eingestreuten Inline-Tags (<u>, <mark>, <sup>, <br>)
    entfernen und den Text stehen lassen. Öffentlich, weil der Einlese-Pfad
    (services.document_intake) dasselbe Markdown ausgibt und dieselbe
    Whitelist braucht — ein generisches <[^>]+> würde "a < b" zerstören."""
    return _MD_HTML_TAG.sub("", text)


def _flatten_md_line(line: str) -> str | None:
    """Turn one Markdown line into a plain-text line, or None to drop it.

    Strips heading/blockquote/bullet prefixes, unwraps bold/italic spans,
    removes table pipes and backslash escapes, and collapses whitespace, so
    the shared section-finder sees the same shape as the plain-text path."""
    if not line:
        return ""
    if _MD_TABLE_SEP.match(line):
        return None
    line = _MD_BLOCK_PREFIX.sub("", line)
    line = _MD_HTML_TAG.sub("", line)
    if "|" in line:
        line = line.replace("|", " ")
    line = _MD_BOLD.sub(r"\1", line)
    line = _MD_ITALIC_STAR.sub(r"\1", line)
    line = _MD_ITALIC_US.sub(r"\1", line)
    line = _MD_ESCAPE.sub(r"\1", line)
    return _WHITESPACE.sub(" ", line).strip()
