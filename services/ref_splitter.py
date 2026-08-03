"""Deterministic bibliography segmentation for chunked LLM extraction.

Splits the literature-section text into individual entries at lines that look
like an entry start ("Surname, I." — optionally preceded by "[N]") whose
previous line plausibly *ended* an entry (final punctuation, digit, URL slash,
closing bracket/quote). The second condition is what keeps wrapped author
lists intact: a continuation line like "Müller, A., Schmidt, B." follows a
line ending in "," or "&", which never terminates an entry.

The heuristic is deliberately conservative: a MISSED boundary only glues two
citations into one entry (the LLM still parses both, they just share a
raw_text), while a FALSE boundary would cut a citation in half — so boundaries
are only placed where both signals agree. If the text doesn't segment (exotic
citation style, fewer than MIN_ENTRIES hits), `split_entries` returns [] and
the caller falls back to single-call extraction of the whole text.
"""
from __future__ import annotations

import re


# "Surname, I." at line start; tolerates a "[12]"-style numeric label before
# it. The captial after the comma is what distinguishes an author from prose
# like "Systems, whereas ..." — combined with the end-of-previous-line check.
_ENTRY_START = re.compile(r"^\s*(?:\[\d+\]\s*)?[A-ZÄÖÜ][A-Za-zÄÖÜäöüß'\-]+,\s+[A-ZÄÖÜ]")

# Ways a bibliography entry plausibly ends: sentence punctuation, a digit
# (year, page number), a URL path char, or a closing bracket/quote.
_ENTRY_END = re.compile(r"""[.!?\d/)\]»"'‘’“”]\s*$""")

# Below this many detected entries the segmentation is considered failed and
# the caller should treat the text as unsplittable (single-call fallback).
MIN_ENTRIES = 4


def _join_wrapped(lines: list[str]) -> str:
    """Reflow the wrapped lines of one entry to a single display string.
    A trailing hyphen followed by a lowercase start is a soft line-break
    hyphen ("Improv-/ing") and is removed; anything else joins with a space
    so real compound hyphens survive."""
    out = lines[0]
    for nxt in lines[1:]:
        if out.endswith("-") and nxt[:1].islower():
            out = out[:-1] + nxt
        else:
            out = out + " " + nxt
    return out


def split_entries(text: str) -> list[str]:
    """Segment bibliography text into entries; [] when it doesn't segment."""
    entries: list[list[str]] = []
    current: list[str] = []
    prev_line = ""
    for line in text.split("\n"):
        if not line.strip():
            # Blank line: whatever follows may start a new entry regardless
            # of how the previous visible line ended.
            prev_line = ""
            continue
        is_start = bool(_ENTRY_START.match(line)) and (
            not current or not prev_line or bool(_ENTRY_END.search(prev_line))
        )
        if is_start and current:
            entries.append(current)
            current = []
        current.append(line.strip())
        prev_line = line
    if current:
        entries.append(current)
    if len(entries) < MIN_ENTRIES:
        return []
    return [_join_wrapped(e) for e in entries]


def chunk_entries(
    entries: list[str], max_chars: int
) -> list[list[tuple[int, str]]]:
    """Group consecutive (global_index, entry) pairs into chunks of at most
    `max_chars` characters (a single oversized entry still gets its own
    chunk). Indices are global so extraction can map LLM output back to the
    exact source entry regardless of which chunk carried it."""
    chunks: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    size = 0
    for i, entry in enumerate(entries):
        if current and size + len(entry) > max_chars:
            chunks.append(current)
            current, size = [], 0
        current.append((i, entry))
        size += len(entry)
    if current:
        chunks.append(current)
    return chunks
