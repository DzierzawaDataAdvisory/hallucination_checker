"""Tests for the deterministic bibliography splitter (chunked extraction)."""
from __future__ import annotations

from services.ref_splitter import chunk_entries, split_entries


WRAPPED_BIBLIOGRAPHY = "\n".join([
    "Abedjan, Z., Golab, L., Naumann, F. (2016), Profiling relational data: a survey, in: The",
    "VLDB Journal, 24, 2016, 4, S.557-581",
    "Aggrawal, C.C. (2017), Outlier Analysis, 2, Cham 2017",
    "Ali, T.Z., Abdelaziz, A. M. (2020), A Framework for Improv-",
    "ing Data Quality, in: Proceedings of ACIT, Giza 2020",
    "Anand, N.; Kumar, M. (2013), Modeling and optimization of ETL processes, in:",
    "Proceedings of ICCCNT, Tiruchengode, 2013",
    "Arnott, D. (2008), Success Factors for Data Warehouse Sys-",
    "tems, in: Proceedings of ACIS, 2008",
])


def test_split_detects_entry_starts_across_wrapped_lines():
    entries = split_entries(WRAPPED_BIBLIOGRAPHY)
    assert len(entries) == 5
    assert entries[0].startswith("Abedjan, Z.")
    assert entries[1] == "Aggrawal, C.C. (2017), Outlier Analysis, 2, Cham 2017"
    assert entries[4].startswith("Arnott, D.")


def test_split_reflows_soft_hyphen_but_keeps_wrap_spaces():
    entries = split_entries(WRAPPED_BIBLIOGRAPHY)
    # "Improv-\ning" is a line-break hyphen → merged without hyphen.
    assert "Improving Data Quality" in entries[2]
    # Normal wrap joins with a space.
    assert "in: The VLDB Journal" in entries[0]


def test_split_keeps_wrapped_author_lists_glued():
    """A continuation line starting 'Surname, I.' must NOT open a new entry
    when the previous line ended mid-author-list (',' or '&')."""
    text = "\n".join([
        "Meier, A. (2020), Erste Quelle, Berlin 2020",
        "Tang, T., Wang, X., Hou, Y., Min, Y., Zhang, B., Zhang, J.,",
        "Dong, Z., Du, Y. (2023), A Big Survey, in: arXiv 2023",
        "Zimmer, B. (2021), Dritte Quelle, Hamburg 2021",
        "Vierte, V. (2022), Vierte Quelle, Bremen 2022",
    ])
    entries = split_entries(text)
    assert len(entries) == 4
    assert "Dong, Z." in entries[1]  # glued into the Tang et al. entry


def test_split_returns_empty_for_unsegmentable_text():
    assert split_entries("Just some prose.\nNo citations here at all.") == []
    assert split_entries("") == []


def test_split_treats_blank_lines_as_entry_boundaries():
    names = ["Albers", "Bergmann", "Conrad", "Dietrich", "Ebert"]
    text = "\n\n".join(
        f"{name}, A. ({2000 + i}), Titel {i}, Ort {2000 + i}"
        for i, name in enumerate(names)
    )
    entries = split_entries(text)
    assert len(entries) == 5


def test_chunk_entries_respects_max_chars_and_keeps_global_indices():
    entries = ["a" * 100, "b" * 100, "c" * 100, "d" * 100]
    chunks = chunk_entries(entries, max_chars=250)
    assert [[i for i, _ in c] for c in chunks] == [[0, 1], [2, 3]]
    assert chunks[1][0] == (2, "c" * 100)


def test_chunk_entries_oversized_entry_gets_own_chunk():
    entries = ["short", "x" * 500, "short2"]
    chunks = chunk_entries(entries, max_chars=100)
    assert [[i for i, _ in c] for c in chunks] == [[0], [1], [2]]


def test_coerce_ref_type_maps_synonyms_and_garbage():
    from graph.state import Reference, coerce_ref_type

    assert coerce_ref_type("journal") == "article"
    assert coerce_ref_type("Webpage") == "website"
    assert coerce_ref_type("inproceedings") == "conference"
    assert coerce_ref_type("something-weird") == "unknown"
    assert coerce_ref_type(None) == "unknown"
    # One off-enum value must not fail the whole reference (or batch).
    ref = Reference(raw_text="x", ref_type="journal")
    assert ref.ref_type == "article"
