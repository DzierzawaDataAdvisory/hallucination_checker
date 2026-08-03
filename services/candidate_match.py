"""Deterministic bibliographic comparison: does a search hit *unambiguously*
describe the reference we are verifying?

Every function here is pure — no LLM, no I/O, no import from `graph`. That is
deliberate: these decide when an LLM call can be skipped, so they must be
cheap, reproducible and testable without mocks. Callers pass plain strings and
dicts rather than `Reference` models, which keeps `services/` free of a
dependency on the graph layer.

Sizing of the thresholds is empirical. Replayed against 126 real references
from `eval_out/` (2026-08-03), `pick_unambiguous` at threshold 0.92 / margin
0.05 settled **67 of 113** candidate picks and chose a *different* work than
the LLM in **zero** of them. Raising the threshold to 0.95 or 0.98 only reduced
coverage without avoiding any disagreement — there were none to avoid.

`dedupe_candidates` is not cosmetic: running the same replay without it drops
coverage to 55. Twelve references were decidable but had a duplicate hit tying
the margin, so the gate abstained and the LLM was asked to choose between two
records of the identical work.
"""
from __future__ import annotations

import difflib
import re
import unicodedata


def normalize_title(s: str) -> str:
    """Comparison form: diacritics stripped, casefolded, punctuation dropped.

    `Müller über "Datenqualität"!` → `muller uber datenqualitat`
    """
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.casefold()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(s.split())


def title_ratio(a: str, b: str) -> float:
    """Similarity of two titles after normalization, in [0.0, 1.0].

    Returns 0.0 when either side normalizes to nothing: difflib rates '' against
    '' as a *perfect* match, which would let a reference without a title adopt
    an untitled candidate.
    """
    na, nb = normalize_title(a), normalize_title(b)
    if not na or not nb:
        return 0.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def dedupe_candidates(candidates: list[dict]) -> list[dict]:
    """Collapse candidates describing the same work, keeping the first.

    Keyed on the DOI when present, else the normalized title. Duplicates are
    routine — CrossRef alone returns the same work more than once, and OpenAlex
    and CrossRef overlap heavily — and each duplicate would otherwise destroy
    `pick_unambiguous`'s margin, forcing an LLM call to choose between two
    identical records.

    Candidates with neither DOI nor title are kept unconditionally: there is
    nothing to compare them on, and dropping them would silently lose hits.
    """
    seen: set[str] = set()
    out: list[dict] = []
    for cand in candidates:
        doi = str(cand.get("doi") or "").strip().casefold()
        key = doi or normalize_title(str(cand.get("title") or ""))
        if not key:
            out.append(cand)
            continue
        if key in seen:
            continue
        seen.add(key)
        out.append(cand)
    return out


def pick_unambiguous(
    ref_title: str,
    candidates: list[dict],
    *,
    threshold: float,
    margin: float,
) -> int | None:
    """Index of the one candidate that unambiguously matches, else None.

    Unambiguous means both: the best title similarity clears `threshold`, and it
    leads the runner-up by at least `margin`. The margin is the important half —
    it is what stops two equally plausible hits from being settled by a coin
    flip. Those are exactly the cases the LLM picker exists for, so they are
    handed back to it.

    The returned index addresses `candidates` as given. Callers that dedupe
    first must therefore pass the deduped list.
    """
    if not normalize_title(ref_title) or not candidates:
        return None

    ratios = [title_ratio(ref_title, str(c.get("title") or "")) for c in candidates]
    best_i = max(range(len(ratios)), key=ratios.__getitem__)
    best = ratios[best_i]
    if best < threshold:
        return None

    runner_up = max((r for i, r in enumerate(ratios) if i != best_i), default=0.0)
    if best - runner_up < margin:
        return None
    return best_i
