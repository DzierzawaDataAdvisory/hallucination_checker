"""HTTP-level tests for the title-search source fixes: OpenAlex polite pool /
503 fast-fail, arXiv redirect following, S2 API key, CrossRef mailto."""
from __future__ import annotations

import httpx
import pytest

import config
import services.external_apis as ea
import services.title_search as ts


ATOM_EMPTY = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'
)


def _install_mock_transport(monkeypatch, module, handler):
    """Inject an httpx.MockTransport into the module's AsyncClient calls."""
    real_async_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(module.httpx, "AsyncClient", factory)


# ---------------------------------------------------------------------------
# OpenAlex
# ---------------------------------------------------------------------------

async def test_openalex_503_anonymous_fails_fast(monkeypatch):
    """Anonymous load-shedding is policy, not a blip — one attempt, no retry."""
    monkeypatch.setattr(config, "CONTACT_MAILTO", "")
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(503, json={"error": "Search temporarily unavailable"})

    _install_mock_transport(monkeypatch, ts, handler)
    assert await ts.fetch_openalex("Some Title") == []
    assert len(calls) == 1


async def test_openalex_503_with_mailto_still_retries(monkeypatch):
    """With a mailto a 503 may be a transient blip — keep the retry loop."""
    monkeypatch.setattr(config, "CONTACT_MAILTO", "test@example.org")
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) < 2:
            return httpx.Response(503)
        return httpx.Response(200, json={"results": []})

    _install_mock_transport(monkeypatch, ts, handler)
    assert await ts.fetch_openalex("Some Title") == []
    assert len(calls) == 2


async def test_openalex_sends_mailto_when_configured(monkeypatch):
    monkeypatch.setattr(config, "CONTACT_MAILTO", "test@example.org")
    seen = {}

    def handler(request):
        seen["mailto"] = request.url.params.get("mailto")
        return httpx.Response(200, json={"results": []})

    _install_mock_transport(monkeypatch, ts, handler)
    await ts.fetch_openalex("Some Title")
    assert seen["mailto"] == "test@example.org"


async def test_openalex_omits_mailto_by_default(monkeypatch):
    monkeypatch.setattr(config, "CONTACT_MAILTO", "")
    seen = {}

    def handler(request):
        seen["mailto"] = request.url.params.get("mailto")
        return httpx.Response(200, json={"results": []})

    _install_mock_transport(monkeypatch, ts, handler)
    await ts.fetch_openalex("Some Title")
    assert seen["mailto"] is None


# ---------------------------------------------------------------------------
# arXiv
# ---------------------------------------------------------------------------

async def test_arxiv_url_is_https():
    """http:// answered 301 for every query and the result was silently empty."""
    assert config.ARXIV_URL.startswith("https://")


async def test_arxiv_quotes_the_title(monkeypatch):
    """Unquoted, arXiv splits a multi-word ti: value into separate tokens and
    answers with unrelated papers for every search (measured 2026-08-03:
    ti:Attention Is All You Need returned "Quit When You Can…" and "GAN
    Vocoder…"). The quoted phrase returns the paper itself at rank 1."""
    seen = {}

    def handler(request):
        seen["q"] = request.url.params.get("search_query")
        return httpx.Response(200, text=ATOM_EMPTY)

    _install_mock_transport(monkeypatch, ts, handler)
    await ts.fetch_arxiv("Attention Is All You Need")
    assert seen["q"] == 'ti:"Attention Is All You Need"'


async def test_arxiv_drops_quotes_inside_the_title(monkeypatch):
    """A double quote in the title would close the phrase early and break the
    query — German bibliography titles carry them regularly."""
    seen = {}

    def handler(request):
        seen["q"] = request.url.params.get("search_query")
        return httpx.Response(200, text=ATOM_EMPTY)

    _install_mock_transport(monkeypatch, ts, handler)
    await ts.fetch_arxiv('Der Begriff "Datenqualitaet" im Kontext')
    assert seen["q"] == 'ti:"Der Begriff Datenqualitaet im Kontext"'


async def test_arxiv_follows_redirects(monkeypatch):
    hops = []

    def handler(request):
        hops.append(str(request.url))
        if len(hops) == 1:
            return httpx.Response(
                301, headers={"location": "https://export.arxiv.org/api/query2"}
            )
        return httpx.Response(200, text=ATOM_EMPTY)

    _install_mock_transport(monkeypatch, ts, handler)
    assert await ts.fetch_arxiv("Some Title") == []
    assert len(hops) == 2  # redirect was followed, not treated as failure


# ---------------------------------------------------------------------------
# Semantic Scholar API key
# ---------------------------------------------------------------------------

async def test_s2_sends_api_key_header_when_configured(monkeypatch):
    monkeypatch.setattr(config, "S2_API_KEY", "sekret")
    monkeypatch.setattr(ts, "_s2_last_call", 0.0)  # skip the throttle sleep
    seen = {}

    def handler(request):
        seen["key"] = request.headers.get("x-api-key")
        return httpx.Response(200, json={"data": []})

    _install_mock_transport(monkeypatch, ts, handler)
    await ts.fetch_semantic_scholar("Some Title")
    assert seen["key"] == "sekret"


async def test_s2_no_api_key_header_by_default(monkeypatch):
    monkeypatch.setattr(config, "S2_API_KEY", "")
    monkeypatch.setattr(ts, "_s2_last_call", 0.0)  # skip the throttle sleep
    seen = {}

    def handler(request):
        seen["key"] = request.headers.get("x-api-key")
        return httpx.Response(200, json={"data": []})

    _install_mock_transport(monkeypatch, ts, handler)
    await ts.fetch_semantic_scholar("Some Title")
    assert seen["key"] is None


# ---------------------------------------------------------------------------
# Semantic Scholar is not queried at all while no API key is configured
# ---------------------------------------------------------------------------

def _record_requests(monkeypatch):
    """Mock transport that records every requested URL and answers empty."""
    seen: list[str] = []

    def handler(request):
        url = str(request.url)
        seen.append(url)
        if "semanticscholar" in url:
            return httpx.Response(200, json={"data": []})
        if "arxiv" in url:
            return httpx.Response(200, text=ATOM_EMPTY)
        if "openalex" in url:
            return httpx.Response(200, json={"results": []})
        return httpx.Response(200, json={"message": {"items": []}})

    _install_mock_transport(monkeypatch, ts, handler)
    return seen


async def test_gather_skips_semantic_scholar_without_api_key(monkeypatch):
    """Anonymous S2 answers 429; the retry path then burns ~10s per reference
    for zero candidates. Don't ask at all until a key is configured."""
    monkeypatch.setattr(config, "S2_API_KEY", "")
    monkeypatch.setattr(ts, "_s2_last_call", 0.0)
    seen = _record_requests(monkeypatch)

    await ts.gather_title_candidates("Some Title", "article")

    assert not any("semanticscholar" in url for url in seen)
    assert any("crossref" in url for url in seen)  # other sources unaffected


async def test_gather_queries_semantic_scholar_with_api_key(monkeypatch):
    monkeypatch.setattr(config, "S2_API_KEY", "sekret")
    monkeypatch.setattr(ts, "_s2_last_call", 0.0)
    seen = _record_requests(monkeypatch)

    await ts.gather_title_candidates("Some Title", "article")

    assert any("semanticscholar" in url for url in seen)


def test_s2_throttle_matches_the_keyed_rate_limit():
    """0.5s (= 2 req/s) was never anyone's budget: anonymous is 100 req/5min
    (1 req/3s), keyed is 1 req/s. Since the source is now only queried with a
    key, 1.0s is the spacing that limit actually allows."""
    assert ts._S2_MIN_INTERVAL >= 1.0


# ---------------------------------------------------------------------------
# CrossRef mailto (polite pool) — search and DOI lookup
# ---------------------------------------------------------------------------

async def test_crossref_search_sends_mailto_when_configured(monkeypatch):
    monkeypatch.setattr(config, "CONTACT_MAILTO", "test@example.org")
    seen = {}

    def handler(request):
        seen["mailto"] = request.url.params.get("mailto")
        return httpx.Response(200, json={"message": {"items": []}})

    _install_mock_transport(monkeypatch, ts, handler)
    await ts.fetch_crossref_search("Some Title")
    assert seen["mailto"] == "test@example.org"


async def test_crossref_doi_lookup_sends_mailto_when_configured(monkeypatch):
    monkeypatch.setattr(config, "CONTACT_MAILTO", "test@example.org")
    seen = {}

    def handler(request):
        seen["mailto"] = request.url.params.get("mailto")
        return httpx.Response(200, json={"message": {"title": ["X"]}})

    _install_mock_transport(monkeypatch, ea, handler)
    await ea.fetch_crossref_metadata("10.1/x")
    assert seen["mailto"] == "test@example.org"


async def test_crossref_doi_lookup_no_mailto_by_default(monkeypatch):
    monkeypatch.setattr(config, "CONTACT_MAILTO", "")
    seen = {}

    def handler(request):
        seen["mailto"] = request.url.params.get("mailto")
        return httpx.Response(200, json={"message": {"title": ["X"]}})

    _install_mock_transport(monkeypatch, ea, handler)
    await ea.fetch_crossref_metadata("10.1/x")
    assert seen["mailto"] is None
