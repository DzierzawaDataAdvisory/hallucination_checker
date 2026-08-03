"""Tests for the deterministic bibliographic comparison primitives.

These functions decide, without any LLM call, whether a search hit is
unambiguously the reference being verified. Pure functions, no I/O, no graph
dependency — so the tests need no mocks.
"""
from __future__ import annotations

from services.candidate_match import (
    dedupe_candidates,
    normalize_title,
    pick_unambiguous,
    title_ratio,
)


# ---------------------------------------------------------------------------
# normalize_title
# ---------------------------------------------------------------------------

def test_normalize_title_strips_diacritics_and_case():
    assert normalize_title("Müller über Datenqualität") == "muller uber datenqualitat"


def test_normalize_title_collapses_punctuation_and_whitespace():
    assert normalize_title("Profiling relational data:  a survey!") == (
        "profiling relational data a survey"
    )


def test_normalize_title_handles_empty():
    assert normalize_title("") == ""
    assert normalize_title("   ") == ""


# ---------------------------------------------------------------------------
# title_ratio
# ---------------------------------------------------------------------------

def test_title_ratio_identical_is_one():
    assert title_ratio("Outlier Analysis", "Outlier Analysis") == 1.0


def test_title_ratio_ignores_case_diacritics_punctuation():
    assert title_ratio(
        "Science of Business & Information Systems Engineering",
        "science of business  information systems engineering",
    ) == 1.0


def test_title_ratio_unrelated_titles_score_low():
    assert title_ratio("Outlier Analysis", "Deep Residual Learning") < 0.5


def test_title_ratio_empty_never_matches():
    """difflib rates '' against '' as a perfect match — that would let a
    reference without a title pick an untitled candidate."""
    assert title_ratio("", "") == 0.0
    assert title_ratio("Outlier Analysis", "") == 0.0
    assert title_ratio("", "Outlier Analysis") == 0.0


# ---------------------------------------------------------------------------
# dedupe_candidates
# ---------------------------------------------------------------------------

def test_dedupe_collapses_same_doi_regardless_of_case():
    cands = [
        {"title": "A survey", "doi": "10.1007/S00778-015-0389-Y", "_source": "openalex"},
        {"title": "A Survey", "doi": "10.1007/s00778-015-0389-y", "_source": "crossref"},
    ]
    out = dedupe_candidates(cands)
    assert len(out) == 1
    assert out[0]["_source"] == "openalex"  # first occurrence wins


def test_dedupe_collapses_same_title_without_doi():
    cands = [
        {"title": "Profiling relational data: a survey", "_source": "arxiv"},
        {"title": "Profiling Relational Data — A Survey", "_source": "crossref"},
    ]
    assert len(dedupe_candidates(cands)) == 1


def test_dedupe_keeps_distinct_works():
    cands = [
        {"title": "Outlier Analysis", "doi": "10.1/a"},
        {"title": "Profiling relational data", "doi": "10.1/b"},
    ]
    assert len(dedupe_candidates(cands)) == 2


def test_dedupe_keeps_candidates_with_neither_doi_nor_title():
    """Nothing to compare on — dropping them would silently lose hits."""
    cands = [{"_source": "openalex"}, {"_source": "crossref"}]
    assert len(dedupe_candidates(cands)) == 2


def test_dedupe_of_empty_list():
    assert dedupe_candidates([]) == []


# ---------------------------------------------------------------------------
# pick_unambiguous
# ---------------------------------------------------------------------------

# The real candidate list CrossRef returned for this reference in the
# 2026-07-02 eval run. The LLM picked index 0 with confidence 0.95.
PROFILING = [
    {"title": "Profiling relational data: a survey"},
    {"title": "Profiling Non-Relational Data"},
    {"title": "A Survey on Reversible Watermarking Schemes for Relational Data"},
]


def test_pick_unambiguous_returns_the_clear_winner():
    assert pick_unambiguous(
        "Profiling relational data: a survey", PROFILING,
        threshold=0.92, margin=0.05,
    ) == 0


def test_pick_unambiguous_abstains_when_two_candidates_are_close():
    """Two plausible hits are exactly the case the LLM exists for."""
    cands = [
        {"title": "Anomaly detection with convolutional neural networks"},
        {"title": "Anomaly detection with convolutional neural network"},
    ]
    assert pick_unambiguous(
        "Anomaly detection with convolutional neural networks", cands,
        threshold=0.92, margin=0.05,
    ) is None


def test_pick_unambiguous_abstains_when_nothing_reaches_the_threshold():
    assert pick_unambiguous(
        "Outlier Analysis", PROFILING, threshold=0.92, margin=0.05,
    ) is None


def test_pick_unambiguous_accepts_a_lone_candidate_above_threshold():
    assert pick_unambiguous(
        "Outlier Analysis", [{"title": "Outlier Analysis"}],
        threshold=0.92, margin=0.05,
    ) == 0


def test_pick_unambiguous_abstains_on_empty_inputs():
    assert pick_unambiguous("", PROFILING, threshold=0.92, margin=0.05) is None
    assert pick_unambiguous("Some Title", [], threshold=0.92, margin=0.05) is None


def test_pick_unambiguous_index_refers_to_the_given_list():
    """The workflow dedupes before picking; the index must address the list
    that was handed in, not some internal ordering."""
    cands = [{"title": "Unrelated Work"}] + PROFILING
    assert pick_unambiguous(
        "Profiling relational data: a survey", cands,
        threshold=0.92, margin=0.05,
    ) == 1
