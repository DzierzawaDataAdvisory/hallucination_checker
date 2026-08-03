"""Tests for title-search service: per-source normalization + parallel gather."""
from __future__ import annotations

import asyncio

import pytest

import config
import services.title_search as ts


# ---------------------------------------------------------------------------
# Semantic Scholar normalization
# ---------------------------------------------------------------------------

def test_normalize_semantic_scholar_full():
    payload = {
        "data": [
            {
                "paperId": "abc123",
                "title": "Eine Studie",
                "year": 2021,
                "venue": "Journal X",
                "authors": [
                    {"authorId": "1", "name": "Müller, A."},
                    {"authorId": "2", "name": "Schmidt, B."},
                ],
                "externalIds": {"DOI": "10.1/foo", "MAG": "...", "ArXiv": "2104.01"},
            }
        ]
    }
    out = ts._normalize_semantic_scholar(payload)
    assert len(out) == 1
    item = out[0]
    assert item["title"] == "Eine Studie"
    assert item["authors"] == ["Müller, A.", "Schmidt, B."]
    assert item["year"] == 2021
    assert item["doi"] == "10.1/foo"
    assert item["container_title"] == "Journal X"
    assert item["url"] == "https://www.semanticscholar.org/paper/abc123"
    assert item["_source"] == "semantic_scholar"


def test_normalize_semantic_scholar_handles_missing_fields():
    payload = {"data": [{"paperId": "x"}]}
    out = ts._normalize_semantic_scholar(payload)
    assert out[0]["title"] is None
    assert out[0]["authors"] == []
    assert out[0]["year"] is None
    assert out[0]["doi"] is None


def test_normalize_semantic_scholar_empty_payload():
    assert ts._normalize_semantic_scholar({}) == []
    assert ts._normalize_semantic_scholar({"data": []}) == []


# ---------------------------------------------------------------------------
# OpenAlex normalization
# ---------------------------------------------------------------------------

def test_normalize_openalex_full():
    payload = {
        "results": [
            {
                "id": "https://openalex.org/W123",
                "doi": "https://doi.org/10.1/foo",
                "title": "Some Paper",
                "publication_year": 2020,
                "type": "article",
                "authorships": [
                    {"author": {"display_name": "Jane Doe"}},
                    {"author": {"display_name": "John Roe"}},
                ],
                "primary_location": {
                    "source": {
                        "display_name": "Nature",
                        "host_organization_name": "Springer Nature",
                    }
                },
            }
        ]
    }
    out = ts._normalize_openalex(payload)
    assert out[0]["title"] == "Some Paper"
    assert out[0]["authors"] == ["Jane Doe", "John Roe"]
    assert out[0]["year"] == 2020
    assert out[0]["doi"] == "10.1/foo"  # https://doi.org/ prefix stripped
    assert out[0]["container_title"] == "Nature"
    assert out[0]["publisher"] == "Springer Nature"
    assert out[0]["_source"] == "openalex"


def test_normalize_openalex_missing_primary_location():
    payload = {"results": [{"title": "X", "publication_year": 2019}]}
    out = ts._normalize_openalex(payload)
    assert out[0]["container_title"] is None
    assert out[0]["publisher"] is None


def test_normalize_openalex_doi_already_bare():
    """Some OpenAlex responses return the DOI without the URL prefix."""
    payload = {"results": [{"doi": "10.1/bare"}]}
    out = ts._normalize_openalex(payload)
    assert out[0]["doi"] == "10.1/bare"


# ---------------------------------------------------------------------------
# arXiv (Atom XML) normalization
# ---------------------------------------------------------------------------

ARXIV_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
    <entry>
        <id>http://arxiv.org/abs/2104.00001v1</id>
        <published>2021-04-01T00:00:00Z</published>
        <title>
            A Paper About
            Distributed Things
        </title>
        <author><name>Doe, Jane</name></author>
        <author><name>Roe, John</name></author>
    </entry>
    <entry>
        <id>http://arxiv.org/abs/2105.99999v2</id>
        <published>2021-05-15T00:00:00Z</published>
        <title>Other Paper</title>
        <author><name>Smith, Alice</name></author>
    </entry>
</feed>
"""


def test_normalize_arxiv_collapses_whitespace_in_title():
    out = ts._normalize_arxiv(ARXIV_FEED)
    assert len(out) == 2
    assert out[0]["title"] == "A Paper About Distributed Things"
    assert out[0]["authors"] == ["Doe, Jane", "Roe, John"]
    assert out[0]["year"] == 2021
    assert out[0]["url"] == "http://arxiv.org/abs/2104.00001v1"
    assert out[0]["container_title"] == "arXiv"
    assert out[0]["_source"] == "arxiv"


def test_normalize_arxiv_malformed_xml_returns_empty():
    assert ts._normalize_arxiv("not xml at all") == []


def test_normalize_arxiv_empty_feed_returns_empty():
    empty = '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'
    assert ts._normalize_arxiv(empty) == []


# ---------------------------------------------------------------------------
# CrossRef bibliographic search normalization
# ---------------------------------------------------------------------------

def test_normalize_crossref_search_full():
    """Shape mirrors CrossRef's works-search response for the ACM survey that
    the other three backends missed (DOI 10.1145/2907070)."""
    payload = {
        "message": {
            "items": [
                {
                    "DOI": "10.1145/2907070",
                    "title": ["A Survey of Predictive Modeling on Imbalanced Domains"],
                    "container-title": ["ACM Computing Surveys"],
                    "publisher": "Association for Computing Machinery (ACM)",
                    "type": "journal-article",
                    "issued": {"date-parts": [[2016, 8]]},
                    "author": [
                        {"family": "Branco", "given": "Paula"},
                        {"family": "Torgo", "given": "Luís"},
                        {"family": "Ribeiro", "given": "Rita P."},
                    ],
                }
            ]
        }
    }
    out = ts._normalize_crossref_search(payload)
    assert len(out) == 1
    item = out[0]
    assert item["title"] == "A Survey of Predictive Modeling on Imbalanced Domains"
    assert item["doi"] == "10.1145/2907070"
    assert item["year"] == 2016
    assert item["container_title"] == "ACM Computing Surveys"
    assert item["authors"] == ["Branco, Paula", "Torgo, Luís", "Ribeiro, Rita P."]
    assert item["url"] == "https://doi.org/10.1145/2907070"
    assert item["_source"] == "crossref"


def test_normalize_crossref_search_url_none_without_doi():
    payload = {"message": {"items": [{"title": ["No DOI here"]}]}}
    out = ts._normalize_crossref_search(payload)
    assert out[0]["doi"] is None
    assert out[0]["url"] is None
    assert out[0]["_source"] == "crossref"


def test_normalize_crossref_search_empty_and_malformed():
    assert ts._normalize_crossref_search({}) == []
    assert ts._normalize_crossref_search({"message": {}}) == []
    assert ts._normalize_crossref_search({"message": {"items": []}}) == []


# ---------------------------------------------------------------------------
# gather_title_candidates (parallel + per-source error tolerance)
# ---------------------------------------------------------------------------

async def test_gather_combines_results_from_all_sources(monkeypatch):
    # Semantic Scholar is only queried with a key (see _semantic_scholar_enabled);
    # this test is about the fan-in, so enable every source.
    monkeypatch.setattr(config, "S2_API_KEY", "test-key")

    async def fake_s2(title, limit=3):
        return [{"title": "S2 hit", "_source": "semantic_scholar"}]

    async def fake_oa(title, per_page=3):
        return [{"title": "OA hit", "_source": "openalex"}]

    async def fake_ax(title, max_results=3):
        return [{"title": "AX hit", "_source": "arxiv"}]

    async def fake_cr(title, rows=3):
        return [{"title": "CR hit", "_source": "crossref"}]

    monkeypatch.setattr(ts, "fetch_semantic_scholar", fake_s2)
    monkeypatch.setattr(ts, "fetch_openalex", fake_oa)
    monkeypatch.setattr(ts, "fetch_arxiv", fake_ax)
    monkeypatch.setattr(ts, "fetch_crossref_search", fake_cr)

    out = await ts.gather_title_candidates("foo", ref_type="article")
    sources = {c["_source"] for c in out}
    assert sources == {"semantic_scholar", "openalex", "arxiv", "crossref"}


async def test_gather_skips_arxiv_but_keeps_crossref_for_book_refs(monkeypatch):
    arxiv_called = []
    crossref_called = []

    async def fake_s2(title, limit=3):
        return []

    async def fake_oa(title, per_page=3):
        return []

    async def fake_ax(title, max_results=3):
        arxiv_called.append(True)
        return []

    async def fake_cr(title, rows=3):
        crossref_called.append(True)
        return [{"title": "CR book", "_source": "crossref"}]

    monkeypatch.setattr(ts, "fetch_semantic_scholar", fake_s2)
    monkeypatch.setattr(ts, "fetch_openalex", fake_oa)
    monkeypatch.setattr(ts, "fetch_arxiv", fake_ax)
    monkeypatch.setattr(ts, "fetch_crossref_search", fake_cr)

    out = await ts.gather_title_candidates("Some Book Title", ref_type="book")
    assert arxiv_called == []
    assert crossref_called == [True]  # CrossRef is not gated by ref_type
    assert {c["_source"] for c in out} == {"crossref"}


async def test_gather_swallows_per_source_errors(monkeypatch):
    """If one API raises, the others' results are still returned."""

    async def fake_s2(title, limit=3):
        raise RuntimeError("S2 down")

    async def fake_oa(title, per_page=3):
        return [{"title": "OA hit", "_source": "openalex"}]

    async def fake_ax(title, max_results=3):
        return [{"title": "AX hit", "_source": "arxiv"}]

    async def fake_cr(title, rows=3):
        return [{"title": "CR hit", "_source": "crossref"}]

    monkeypatch.setattr(ts, "fetch_semantic_scholar", fake_s2)
    monkeypatch.setattr(ts, "fetch_openalex", fake_oa)
    monkeypatch.setattr(ts, "fetch_arxiv", fake_ax)
    monkeypatch.setattr(ts, "fetch_crossref_search", fake_cr)

    out = await ts.gather_title_candidates("x", ref_type="article")
    assert len(out) == 3
    sources = {c["_source"] for c in out}
    assert sources == {"openalex", "arxiv", "crossref"}


async def test_gather_returns_empty_for_empty_title():
    assert await ts.gather_title_candidates("") == []
    assert await ts.gather_title_candidates("   ") == []
