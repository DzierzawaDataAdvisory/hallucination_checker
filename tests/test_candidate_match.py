"""Tests for the deterministic bibliographic comparison primitives.

These functions decide, without any LLM call, whether a search hit is
unambiguously the reference being verified. Pure functions, no I/O, no graph
dependency — so the tests need no mocks.
"""
from __future__ import annotations

from services.candidate_match import (
    authors_match,
    dedupe_candidates,
    detail_discrepancies,
    initial,
    normalize_title,
    pick_unambiguous,
    surname,
    title_ratio,
    verify_identified_match,
    verify_match,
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


# ---------------------------------------------------------------------------
# surname / initial
# ---------------------------------------------------------------------------

def test_surname_from_comma_form():
    assert surname("Müller, Anna") == "Müller"


def test_surname_from_given_name_first():
    assert surname("Anna Müller") == "Müller"


def test_surname_keeps_multi_word_names():
    assert surname("vom Brocke, Jan") == "vom Brocke"


def test_surname_when_the_comma_is_missing():
    """The extractor occasionally drops the comma ('Aggarwal A.'). A trailing
    initial means the *first* token is the surname, not the last."""
    assert surname("Aggarwal A.") == "Aggarwal"


def test_surname_of_empty():
    assert surname("") == ""
    assert surname("   ") == ""


def test_initial_from_abbreviated_and_spelled_out_given_name():
    assert initial("Müller, A.") == "a"
    assert initial("Müller, Anna") == "a"
    assert initial("Anna Müller") == "a"
    assert initial("Aggarwal A.") == "a"


def test_initial_absent_when_there_is_no_given_name():
    assert initial("Müller") == ""


# ---------------------------------------------------------------------------
# authors_match
# ---------------------------------------------------------------------------

def test_authors_match_identical():
    ok, notes = authors_match(["Müller, A."], ["Müller, Anna"])
    assert ok and notes == []


def test_authors_match_ignores_order_and_diacritics():
    ok, _ = authors_match(
        ["Lutjen, M.", "Staar, B."],
        ["Staar, Benjamin", "Lütjen, Michael"],
    )
    assert ok


def test_authors_match_accepts_a_shortened_reference_list():
    """APA7 permits citing a subset; the classify prompt says so explicitly, so
    the gate must not treat it as a discrepancy either. (Real case: vom Brocke
    2015 — the document lists 4 of the record's 6 authors.)"""
    ok, notes = authors_match(
        ["Vom Brocke, J.", "Simons, A.", "Niehaves, B.", "Plattfaut, R."],
        ["vom Brocke, Jan", "Simons, Alexander", "Riemer, Kai",
         "Niehaves, Björn", "Plattfaut, Ralf", "Cleven, Anne"],
    )
    assert ok and notes == []


def test_authors_match_rejects_a_wrong_initial():
    """Real case: Singhal 2022 — the document says 'Singhal, W.', the record
    says 'Singhal, Bharat'. Same surname, different person."""
    ok, notes = authors_match(
        ["Singhal, W.", "Aggarwal A."],
        ["Singhal, Bharat", "Aggarwal, Alok"],
    )
    assert not ok
    assert any("Singhal" in n for n in notes)


def test_authors_match_rejects_an_author_absent_from_the_record():
    ok, notes = authors_match(["Müller, A.", "Fremd, X."], ["Müller, Anna"])
    assert not ok
    assert any("Fremd" in n for n in notes)


def test_authors_match_accepts_a_middle_initial():
    """Citing 'Kahn, G.' for a record reading 'Kahn, Michael G' is ordinary
    practice, not a different person — the document took the middle initial.
    (Real case: Homayouni et al., where the strict first-initial rule flagged
    a correct citation.)"""
    ok, _ = authors_match(["Kahn, G."], ["Kahn, Michael G"])
    assert ok


def test_authors_match_still_rejects_an_initial_that_matches_nothing():
    ok, notes = authors_match(["Kahn, X."], ["Kahn, Michael G"])
    assert not ok and any("Kahn" in n for n in notes)


def test_authors_match_without_an_initial_falls_back_to_the_surname():
    ok, _ = authors_match(["Müller"], ["Müller, Anna"])
    assert ok


def test_authors_match_needs_both_sides():
    assert authors_match([], ["Müller, Anna"])[0] is False
    assert authors_match(["Müller, A."], [])[0] is False


# ---------------------------------------------------------------------------
# detail_discrepancies (volume / issue / pages)
# ---------------------------------------------------------------------------

def test_detail_discrepancies_reports_a_differing_volume():
    notes = detail_discrepancies("33", None, {"volume": "35"})
    assert notes == ["Band: Dokument 33, Nachweis 35"]


def test_detail_discrepancies_reports_differing_pages():
    notes = detail_discrepancies(None, "137-145", {"page": "137-144"})
    assert notes == ["Seiten: Dokument 137-145, Nachweis 137-144"]


def test_detail_discrepancies_ignores_page_prefix_and_dash_style():
    """German bibliographies write 'S.557-581'; CrossRef writes '557-581'.
    En-dashes are equally common. Neither is a discrepancy."""
    assert detail_discrepancies(None, "S.557-581", {"page": "557-581"}) == []
    assert detail_discrepancies(None, "557–581", {"page": "557-581"}) == []


def test_detail_discrepancies_ignores_an_issue_number_glued_to_the_pages():
    """The extractor routinely leaves the issue number in the pages field:
    '2, S. 155-172' is issue 2, pages 155-172. Comparing the raw strings
    produced a false note on 8 of 126 references."""
    assert detail_discrepancies(None, "2, S. 155-172", {"page": "155-172"}) == []
    assert detail_discrepancies(None, "2, S.137-144", {"page": "137-144"}) == []


def test_detail_discrepancies_needs_a_range_on_both_sides():
    """A bare number is ambiguous — an issue number the extractor misfiled, or
    a record that only carries the first page. Neither is worth a note."""
    assert detail_discrepancies(None, "2", {"page": "281-303"}) == []
    assert detail_discrepancies(None, "4, S.488-505", {"page": "488"}) == []


def test_detail_discrepancies_silent_when_a_side_is_missing():
    assert detail_discrepancies(None, None, {"volume": "35", "page": "1-2"}) == []
    assert detail_discrepancies("33", "1-2", {}) == []


def test_detail_discrepancies_silent_when_equal():
    assert detail_discrepancies("24", "557-581", {"volume": "24", "page": "557-581"}) == []


# ---------------------------------------------------------------------------
# verify_match — the composed gate, exercised on the real flip cases
# ---------------------------------------------------------------------------

def _ref(**kw) -> dict:
    base = {"title": None, "year": None, "authors": [], "volume": None, "pages": None}
    base.update(kw)
    return base


def test_verify_match_accepts_an_exact_record():
    """Real case: Turken 2023 — gemma4:e2b called this not_found claiming the
    authors differed; they are identical."""
    verdict = verify_match(
        _ref(title="Research and Development of Enterprise Data Warehouse Based on SAP BW Modeling",
             year=2023,
             authors=["Turken, G.", "Naizabayeva, L.", "Satymbekov, M.", "Abdiakhmetova, Z."]),
        {"title": "Research and Development of Enterprise Data Warehouse Based on SAP BW Modeling",
         "year": 2023,
         "authors": ["Turken, Gulzat", "Naizabayeva, Lyazat",
                     "Satymbekov, Maxatbek", "Abdiakhmetova, Zukhra"]},
        threshold=0.92,
    )
    assert verdict is not None
    assert verdict.notes == []


def test_verify_match_keeps_a_volume_difference_as_a_note():
    """Real case: Gandomi/Haider 2015 — everything matches but the volume.
    The source demonstrably exists, so this stays a verified hit with a note
    rather than becoming a mismatch."""
    verdict = verify_match(
        _ref(title="Beyond the hype: Big data concepts, methods, and analytics",
             year=2015, authors=["Gandomi, A.", "Haider, M"], volume="33"),
        {"title": "Beyond the hype: Big data concepts, methods, and analytics",
         "year": 2015, "authors": ["Gandomi, Amir", "Haider, Murtaza"],
         "volume": "35"},
        threshold=0.92,
    )
    assert verdict is not None
    assert verdict.notes == ["Band: Dokument 33, Nachweis 35"]


def test_verify_match_abstains_on_a_wrong_author_initial():
    """Real case: Singhal 2022. The gate must hand this to the LLM instead of
    declaring it verified."""
    verdict = verify_match(
        _ref(title="ETL, ELT and Reverse ETL: A business case Study",
             year=2022, authors=["Singhal, W.", "Aggarwal A."]),
        {"title": "ETL, ELT and Reverse ETL: A business case Study",
         "year": 2022, "authors": ["Singhal, Bharat", "Aggarwal, Alok"]},
        threshold=0.92,
    )
    assert verdict is None


def test_verify_match_abstains_when_the_year_differs():
    verdict = verify_match(
        _ref(title="Profiling relational data: a survey", year=2016,
             authors=["Abedjan, Z."]),
        {"title": "Profiling relational data: a survey", "year": 2015,
         "authors": ["Abedjan, Ziawasch"]},
        threshold=0.92,
    )
    assert verdict is None


def test_verify_match_abstains_when_the_title_differs():
    verdict = verify_match(
        _ref(title="Outlier Analysis", year=2017, authors=["Aggarwal, C."]),
        {"title": "Profiling relational data: a survey", "year": 2017,
         "authors": ["Aggarwal, Charu"]},
        threshold=0.92,
    )
    assert verdict is None


def test_verify_match_abstains_without_comparable_data():
    assert verify_match(_ref(), {}, threshold=0.92) is None
    assert verify_match(
        _ref(title="X", year=2020, authors=["A, B"]), {"title": "X"}, threshold=0.92
    ) is None


def test_verify_match_reasoning_is_german_and_names_the_evidence():
    verdict = verify_match(
        _ref(title="Outlier Analysis", year=2017, authors=["Aggarwal, C."]),
        {"title": "Outlier Analysis", "year": 2017, "authors": ["Aggarwal, Charu"]},
        threshold=0.92,
    )
    assert verdict is not None
    assert "Deterministisch" in verdict.reasoning
    assert "2017" in verdict.reasoning


# ---------------------------------------------------------------------------
# verify_identified_match — der Nachweis kam über den DOI, die Identität steht
# fest; abweichende Nebenangaben sind Hinweise, keine Ablehnungsgründe
# ---------------------------------------------------------------------------

def test_identified_match_accepts_a_record_without_authors():
    """Realfall Bishop 2007: CrossRef führt zu diesem DOI keinen Autor. Über
    den DOI ist die Quelle trotzdem eindeutig belegt."""
    verdict = verify_identified_match(
        _ref(title="Pattern Recognition and Machine Learning", year=2007,
             authors=["Bishop, C. M."]),
        {"title": "Pattern Recognition and Machine Learning", "year": 2007,
         "authors": []},
        threshold=0.92,
    )
    assert verdict is not None
    assert any("Autoren" in note for note in verdict.notes)


def test_identified_match_notes_a_truncated_author_list():
    verdict = verify_identified_match(
        _ref(title="Titel", year=2023, authors=["Alhassan, I.", "Sammon, D."]),
        {"title": "Titel", "year": 2023, "authors": ["Ibrahim Alhassan"]},
        threshold=0.92,
    )
    assert verdict is not None
    assert any("Autoren" in note for note in verdict.notes)


def test_identified_match_notes_a_differing_year():
    verdict = verify_identified_match(
        _ref(title="Real-time linked dataspaces", year=2019, authors=["Curry, E."]),
        {"title": "Real-time Linked Dataspaces", "year": 2020,
         "authors": ["Curry, Edward"]},
        threshold=0.92,
    )
    assert verdict is not None
    assert "Jahr: Dokument 2019, Nachweis 2020" in verdict.notes


def test_identified_match_still_refuses_a_different_title():
    """Weicht der Titel ab, zeigt der DOI auf etwas anderes als das Zitat —
    genau der Fall, den ein Modell ansehen soll."""
    assert verify_identified_match(
        _ref(title="Data Sharing Fundamentals: Characteristics and Definition",
             year=2023, authors=["Jussen, I."]),
        {"title": "Ein völlig anderes Werk", "year": 2023,
         "authors": ["Jussen, Ilka"]},
        threshold=0.92,
    ) is None


def test_identified_match_has_no_notes_when_everything_agrees():
    verdict = verify_identified_match(
        _ref(title="Titel", year=2019, authors=["Abel, A."]),
        {"title": "Titel", "year": 2019, "authors": ["Abel, Anna"]},
        threshold=0.92,
    )
    assert verdict is not None and verdict.notes == []
