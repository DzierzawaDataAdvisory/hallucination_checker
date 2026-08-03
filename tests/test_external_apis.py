"""Tests for CrossRef payload normalization (no network)."""
from __future__ import annotations

from services.external_apis import normalize_crossref


def test_full_payload_extracts_canonical_fields():
    message = {
        "DOI": "10.1234/abc",
        "title": ["Eine Studie über Etwas"],
        "container-title": ["Journal of Examples"],
        "author": [
            {"family": "Müller", "given": "Anna"},
            {"family": "Schmidt", "given": "Bernd"},
        ],
        "issued": {"date-parts": [[2021, 5, 12]]},
        "publisher": "Springer",
        "volume": "12",
        "issue": "3",
        "page": "100-110",
        "type": "journal-article",
    }
    out = normalize_crossref(message)
    assert out["doi"] == "10.1234/abc"
    assert out["title"] == "Eine Studie über Etwas"
    assert out["container_title"] == "Journal of Examples"
    assert out["authors"] == ["Müller, Anna", "Schmidt, Bernd"]
    assert out["year"] == 2021
    assert out["publisher"] == "Springer"
    assert out["volume"] == "12"
    assert out["page"] == "100-110"


def test_minimal_payload_returns_none_for_missing_fields():
    out = normalize_crossref({"DOI": "10.1234/x"})
    assert out["doi"] == "10.1234/x"
    assert out["title"] is None
    assert out["year"] is None
    assert out["authors"] == []
    assert out["container_title"] is None


def test_author_with_only_family_name():
    message = {
        "author": [{"family": "Anonymous"}, {"given": "OnlyGiven"}],
    }
    out = normalize_crossref(message)
    # First author: only family → kept. Second: no family → dropped.
    assert out["authors"] == ["Anonymous"]


def test_year_handles_malformed_date_parts():
    message = {"issued": {"date-parts": [["nicht-zahl"]]}}
    out = normalize_crossref(message)
    assert out["year"] is None


def test_title_as_string_not_list():
    """Some CrossRef-adjacent payloads return title as a plain string."""
    message = {"title": "Plain Title"}
    out = normalize_crossref(message)
    assert out["title"] == "Plain Title"


def test_html_entities_are_decoded():
    """CrossRef returns '&amp;' literally. Left encoded it both skews the
    deterministic title comparison and shows up verbatim in the report — the
    real record for 10.1007/s12599-010-0123-7 reads "Business &amp;
    Information Systems Engineering"."""
    out = normalize_crossref({
        "title": ["Science of Business &amp; Information Systems Engineering"],
        "container-title": ["Business &amp; Information Systems Engineering"],
        "publisher": "Springer Science &amp; Business Media",
        "author": [{"family": "Winter", "given": "Robert"}],
    })
    assert out["title"] == "Science of Business & Information Systems Engineering"
    assert out["container_title"] == "Business & Information Systems Engineering"
    assert out["publisher"] == "Springer Science & Business Media"


def test_decoding_leaves_plain_text_untouched():
    out = normalize_crossref({"title": ["Profiling relational data: a survey"]})
    assert out["title"] == "Profiling relational data: a survey"
