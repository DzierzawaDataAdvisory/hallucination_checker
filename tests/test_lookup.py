"""Tests für Stufe 4: Nachweise holen und deterministisch abgleichen."""
from __future__ import annotations

import pytest

from services import lookup as lookup_module
from services.lookup import (
    ROUTE_DOI,
    ROUTE_TITLE,
    ROUTE_URL,
    doi_repair_variants,
    host_repair_variants,
    lookup_doi,
    lookup_url,
    resolve_entries,
    split_by_route,
    summarize,
)


def _entry(**kwargs) -> dict:
    base = {
        "raw_text": "Abel, A. (2019). Titel. Journal Of Tests, 9(2), 1–9.",
        "title": "Titel",
        "year": 2019,
        "authors": ["Abel, A."],
        "doi": None,
        "url": None,
        "volume": None,
        "pages": None,
    }
    base.update(kwargs)
    return base


# --- Aufteilen ---------------------------------------------------------------

def test_split_by_route_prefers_doi_over_url():
    entries = [
        _entry(doi="10.1/a", url="https://example.org/a"),
        _entry(url="https://example.org/b"),
        _entry(),
    ]
    routes = split_by_route(entries)
    assert routes[ROUTE_DOI] == [0]
    assert routes[ROUTE_URL] == [1]
    assert routes[ROUTE_TITLE] == [2]


# --- DOI-Reparatur -----------------------------------------------------------

def test_doi_repair_variants_insert_one_hyphen_between_digits():
    variants = doi_repair_variants("10.1007/s12525021-00475-2")
    assert "10.1007/s12525-021-00475-2" in variants
    # Der Präfix bleibt unangetastet.
    assert all(v.startswith("10.1007/") for v in variants)


def test_doi_repair_variants_cover_a_shifted_hyphen():
    assert "10.1007/s12525-024-00724-0" in doi_repair_variants("10.1007/s12525-024-007240")


def test_doi_repair_variants_are_capped():
    assert len(doi_repair_variants("10.1/" + "1" * 50, limit=5)) == 5


def test_doi_repair_variants_without_suffix():
    assert doi_repair_variants("10.1007") == []


# --- Abruf und Abgleich ------------------------------------------------------

async def test_lookup_doi_verifies_a_clean_hit(monkeypatch):
    async def fake_fetch(doi):
        return {
            "title": ["Titel"],
            "author": [{"family": "Abel", "given": "Anna"}],
            "issued": {"date-parts": [[2019]]},
            "DOI": doi,
        }

    monkeypatch.setattr(lookup_module, "fetch_crossref_metadata", fake_fetch)
    entry = _entry(doi="10.1/a")
    result = await lookup_doi(0, entry)
    lookup_module._apply_gate(result, entry)
    assert result.status == "ok"
    assert result.verdict == "verified"
    assert result.repaired_from is None


async def test_lookup_doi_repairs_a_broken_identifier(monkeypatch):
    calls: list[str] = []

    async def fake_fetch(doi):
        calls.append(doi)
        if doi != "10.1007/s12525-021-00475-2":
            return None
        return {"title": ["Titel"], "issued": {"date-parts": [[2019]]}, "DOI": doi}

    monkeypatch.setattr(lookup_module, "fetch_crossref_metadata", fake_fetch)
    result = await lookup_doi(0, _entry(doi="10.1007/s12525021-00475-2"))
    assert result.status == "ok"
    assert result.repaired_from == "10.1007/s12525021-00475-2"
    assert result.query == "10.1007/s12525-021-00475-2"
    assert calls[0] == "10.1007/s12525021-00475-2"  # Original zuerst


async def test_lookup_doi_reports_not_found(monkeypatch):
    async def fake_fetch(doi):
        return None

    monkeypatch.setattr(lookup_module, "fetch_crossref_metadata", fake_fetch)
    result = await lookup_doi(0, _entry(doi="10.1/unbekannt"), repair=False)
    assert result.status == "not_found"
    assert result.verdict == "open"


async def test_lookup_doi_skips_a_non_doi_value(monkeypatch):
    async def fake_fetch(doi):  # pragma: no cover - darf nicht aufgerufen werden
        raise AssertionError("kein Abruf für einen Nicht-DOI")

    monkeypatch.setattr(lookup_module, "fetch_crossref_metadata", fake_fetch)
    result = await lookup_doi(0, _entry(doi="https://dspace.example.org/handle/1"))
    assert result.status == "skipped"


async def test_doi_route_tolerates_an_incomplete_record(monkeypatch):
    # CrossRef führt bei Konferenzbeiträgen oft nur den ersten Autor. Über den
    # DOI steht die Identität schon fest, der fehlende Autor ist ein Hinweis.
    async def fake_fetch(doi):
        return {
            "title": ["Titel"],
            "author": [{"family": "Abel", "given": "Anna"}],
            "issued": {"date-parts": [[2019]]},
            "DOI": doi,
        }

    monkeypatch.setattr(lookup_module, "fetch_crossref_metadata", fake_fetch)
    entry = _entry(doi="10.1/a", authors=["Abel, A.", "Berg, B."])
    result = await lookup_doi(0, entry)
    lookup_module._apply_gate(result, entry)
    assert result.verdict == "verified"
    assert any("Autoren" in note for note in result.notes)


async def test_doi_route_still_stops_at_a_different_title(monkeypatch):
    async def fake_fetch(doi):
        return {"title": ["Ein ganz anderes Werk"], "issued": {"date-parts": [[2019]]}}

    monkeypatch.setattr(lookup_module, "fetch_crossref_metadata", fake_fetch)
    entry = _entry(doi="10.1/a")
    result = await lookup_doi(0, entry)
    lookup_module._apply_gate(result, entry)
    assert result.status == "ok"
    assert result.verdict == "open"


async def test_url_route_keeps_the_strict_gate(monkeypatch):
    # Eine Seite ist kein Identifikator: hier müssen Titel, Jahr und alle
    # Autoren stimmen, sonst bleibt der Eintrag offen.
    async def fake_url(url):
        return {"title": "Titel", "year": 2019, "authors": []}

    monkeypatch.setattr(lookup_module, "fetch_url_metadata", fake_url)
    entries = [_entry(url="https://example.org/a")]
    results = await resolve_entries(entries)
    assert results[0].status == "ok"
    assert results[0].verdict == "open"


async def test_resolve_entries_keeps_document_order(monkeypatch):
    async def fake_fetch(doi):
        return {"title": ["Titel"], "issued": {"date-parts": [[2019]]}, "DOI": doi}

    async def fake_url(url):
        return {"title": "Titel", "year": 2019, "authors": ["Abel, A."]}

    monkeypatch.setattr(lookup_module, "fetch_crossref_metadata", fake_fetch)
    monkeypatch.setattr(lookup_module, "fetch_url_metadata", fake_url)
    entries = [
        _entry(url="https://example.org/a"),
        _entry(doi="10.1/b"),
        _entry(),
        _entry(doi="10.1/d"),
    ]
    results = await resolve_entries(entries)
    assert [r.index for r in results] == [0, 1, 3]  # 2 braucht die Titelsuche


async def test_summarize_counts_what_is_left_for_the_llm(monkeypatch):
    async def fake_fetch(doi):
        return {
            "title": ["Titel"],
            "author": [{"family": "Abel", "given": "Anna"}],
            "issued": {"date-parts": [[2019]]},
            "DOI": doi,
        }

    monkeypatch.setattr(lookup_module, "fetch_crossref_metadata", fake_fetch)
    entries = [_entry(doi="10.1/a"), _entry(), _entry()]
    results = await resolve_entries(entries)
    stats = summarize(entries, results)
    assert stats["entries"] == 3
    assert stats["verified_without_llm"] == 1
    assert stats["open_for_llm"] == 2
    assert stats["route_title"] == 2


async def test_transport_error_does_not_abort_the_run(monkeypatch):
    async def fake_fetch(doi):
        raise lookup_module.ExternalAPIError("CrossRef nicht erreichbar")

    monkeypatch.setattr(lookup_module, "fetch_crossref_metadata", fake_fetch)
    results = await resolve_entries([_entry(doi="10.1/a")])
    assert results[0].status == "error"
    assert "nicht erreichbar" in results[0].error


# --- Host-Reparatur ----------------------------------------------------------

def test_host_repair_variants_restore_a_hyphen_in_the_domain():
    variants = host_repair_variants("http://dbs.unileipzig.de/file/TBDE2000.pdf")
    assert "http://dbs.uni-leipzig.de/file/TBDE2000.pdf" in variants
    # Pfad und Schema bleiben unangetastet.
    assert all(v.endswith("/file/TBDE2000.pdf") for v in variants)


def test_host_repair_variants_leave_the_tld_alone():
    variants = host_repair_variants("https://dblp.unitrier.de/db/x")
    assert "https://dblp.uni-trier.de/db/x" in variants
    assert not any("//dblp.unitrier.d-e" in v for v in variants)


def test_host_repair_variants_skip_an_intact_host():
    # Ein vorhandener Bindestrich heisst: die Adresse hat den Umbruch überlebt.
    assert host_repair_variants("https://www.bosch-software.com/x") == []


def test_host_repair_variants_are_capped():
    assert len(host_repair_variants("https://averyverylonglabelname.de/x", limit=3)) == 3


async def test_lookup_url_repairs_a_broken_host(monkeypatch):
    async def fake_url(url):
        if "uni-leipzig" not in url:
            raise OSError("getaddrinfo failed")
        return {"title": "Titel", "year": 2019, "authors": ["Abel, A."]}

    async def fake_resolves(host):
        return "uni-leipzig" in host

    monkeypatch.setattr(lookup_module, "fetch_url_metadata", fake_url)
    monkeypatch.setattr(lookup_module, "host_resolves", fake_resolves)
    entry = _entry(url="http://dbs.unileipzig.de/file/x.pdf")
    result = await lookup_url(0, entry)
    assert result.status == "ok"
    assert result.repaired_from == "http://dbs.unileipzig.de/file/x.pdf"
    assert "uni-leipzig" in result.query
    assert result.error is None


async def test_lookup_url_does_not_probe_when_the_first_call_works(monkeypatch):
    async def fake_url(url):
        return {"title": "Titel", "year": 2019, "authors": ["Abel, A."]}

    async def fake_resolves(host):  # pragma: no cover - darf nicht laufen
        raise AssertionError("keine Reparatur nötig")

    monkeypatch.setattr(lookup_module, "fetch_url_metadata", fake_url)
    monkeypatch.setattr(lookup_module, "host_resolves", fake_resolves)
    result = await lookup_url(0, _entry(url="https://example.org/a"))
    assert result.status == "ok" and result.repaired_from is None
    assert result.attempts == 1


# --- Reparierte Adressen zurückschreiben -------------------------------------

def test_apply_repairs_writes_the_working_address_back():
    entries = [_entry(url="http://dbs.unileipzig.de/x.pdf")]
    lookups = [
        lookup_module.Lookup(
            index=0, route=ROUTE_URL, query="http://dbs.uni-leipzig.de/x.pdf",
            status="ok", repaired_from="http://dbs.unileipzig.de/x.pdf",
        )
    ]
    assert lookup_module.apply_repairs(entries, lookups) == 1
    assert entries[0]["url"] == "http://dbs.uni-leipzig.de/x.pdf"
    assert entries[0]["details"]["repariert_von"] == "http://dbs.unileipzig.de/x.pdf"


def test_apply_repairs_writes_a_repaired_doi_back():
    entries = [_entry(doi="10.1007/s12525021-00475-2")]
    lookups = [
        lookup_module.Lookup(
            index=0, route=ROUTE_DOI, query="10.1007/s12525-021-00475-2",
            status="ok", repaired_from="10.1007/s12525021-00475-2",
        )
    ]
    assert lookup_module.apply_repairs(entries, lookups) == 1
    assert entries[0]["doi"] == "10.1007/s12525-021-00475-2"


def test_apply_repairs_leaves_untouched_entries_alone():
    entries = [_entry(doi="10.1/a")]
    lookups = [
        lookup_module.Lookup(index=0, route=ROUTE_DOI, query="10.1/a", status="ok")
    ]
    assert lookup_module.apply_repairs(entries, lookups) == 0
    assert "details" not in entries[0]
