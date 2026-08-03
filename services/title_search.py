"""Title-based candidate search across Semantic Scholar, OpenAlex, and arXiv.

Each backend returns up to 3 candidates normalized to the same flat shape
as `services.external_apis.normalize_crossref` and `services.url_fetcher`,
so downstream code (the LLM picker + classify_result) doesn't need to
care which source produced a hit.
"""
from __future__ import annotations

import asyncio
import logging
import time
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Any, Optional

import httpx

import config
from services.external_apis import normalize_crossref


log = logging.getLogger("referenzpruefer.title_search")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

async def gather_title_candidates(
    title: str,
    ref_type: str = "unknown",
) -> list[dict]:
    """Fetch candidates from S2 + OpenAlex + arXiv in parallel.

    arXiv is queried only when the reference is plausibly scientific
    (article / conference / unknown). Per-source errors are swallowed so
    one outage doesn't drop the entire candidate list.
    """
    title = (title or "").strip()
    if not title:
        return []

    coros = [
        fetch_openalex(title),
        # CrossRef covers all publication types (books included), so — unlike
        # arXiv — it is queried regardless of ref_type.
        fetch_crossref_search(title),
    ]
    if _semantic_scholar_enabled():
        coros.append(fetch_semantic_scholar(title))
    if ref_type in {"article", "conference", "unknown"}:
        coros.append(fetch_arxiv(title))

    results = await asyncio.gather(*coros, return_exceptions=True)
    out: list[dict] = []
    for r in results:
        if isinstance(r, Exception):
            continue
        out.extend(r)
    return out


# ---------------------------------------------------------------------------
# Semantic Scholar (keyed: 1 req/s; anonymous: 100 req / 5 min — see below)
# ---------------------------------------------------------------------------

# Without a key S2 answers HTTP 429 to practically every request (measured
# 2026-08-03 against api.semanticscholar.org). fetch_semantic_scholar then
# spends ~10s per reference on its three attempts plus 1.5s + 3.0s backoff and
# still returns nothing — and since gather_title_candidates awaits all sources
# together, that one dead source dictated the HTTP latency of every reference
# (~10.2s with it, ~1.5s without). So the source is skipped entirely until a
# key is configured; CrossRef, OpenAlex and arXiv cover the ground. The fetch
# function itself stays callable so the keyless path remains testable.
_s2_skip_logged = False


def _semantic_scholar_enabled() -> bool:
    global _s2_skip_logged
    if config.S2_API_KEY:
        return True
    if not _s2_skip_logged:
        _s2_skip_logged = True
        log.info(
            "Semantic Scholar skipped: no S2_API_KEY set (the anonymous pool "
            "answers 429). Candidate sources: CrossRef, OpenAlex, arXiv."
        )
    return False


_s2_last_call: float = 0.0
# 1 req/s — the rate a key actually buys. The former 0.5 (2 req/s) matched
# neither the keyed limit nor the anonymous 100 req / 5 min (1 req / 3s), and
# since the source is now only queried with a key, 1.0 is the correct spacing.
_S2_MIN_INTERVAL = 1.0
# Serializes the throttle gate. Under the Send fan-out several title-search
# workers can call Semantic Scholar concurrently; without the lock they would
# all read the same `_s2_last_call`, sleep the same amount, and fire together —
# defeating the 1–2 req/s limit. Holding the lock across the sleep spaces the
# calls out. Created at import (bound to the running loop on first use); no test
# exercises the live throttle (fetch_semantic_scholar is always mocked).
_s2_lock = asyncio.Lock()


async def _throttle_semantic_scholar() -> None:
    global _s2_last_call
    async with _s2_lock:
        now = time.monotonic()
        wait = _S2_MIN_INTERVAL - (now - _s2_last_call)
        if wait > 0:
            await asyncio.sleep(wait)
        _s2_last_call = time.monotonic()


async def fetch_semantic_scholar(title: str, limit: int = 3) -> list[dict]:
    await _throttle_semantic_scholar()
    headers = {"User-Agent": config.USER_AGENT, "Accept": "application/json"}
    if config.S2_API_KEY:
        # Keyed requests get a dedicated 1 req/s quota instead of the shared
        # anonymous pool (which sheds most requests with 429 under load).
        headers["x-api-key"] = config.S2_API_KEY
    params = {
        "query": title,
        "fields": "title,authors,year,externalIds,venue",
        "limit": str(limit),
    }
    async with httpx.AsyncClient(timeout=config.API_TIMEOUT_SECONDS) as client:
        for attempt in range(config.MAX_API_RETRIES):
            started = time.monotonic()
            try:
                resp = await client.get(
                    config.SEMANTIC_SCHOLAR_URL, params=params, headers=headers
                )
                elapsed = time.monotonic() - started
                log.debug(
                    "S2 GET → %d (%.2fs, attempt %d/%d)",
                    resp.status_code, elapsed, attempt + 1, config.MAX_API_RETRIES,
                )
                if resp.status_code == 200:
                    hits = _normalize_semantic_scholar(resp.json())
                    log.info("S2: %d hits for title=%r", len(hits), title)
                    return hits
                if resp.status_code == 429:
                    log.warning(
                        "S2 rate-limited (attempt %d/%d), backing off",
                        attempt + 1, config.MAX_API_RETRIES,
                    )
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                if 400 <= resp.status_code < 500:
                    log.info("S2 HTTP %d for title=%r — no retry", resp.status_code, title)
                    return []
            except httpx.RequestError as e:
                log.warning(
                    "S2 request error (attempt %d/%d): %s",
                    attempt + 1, config.MAX_API_RETRIES, e,
                )
            if attempt < config.MAX_API_RETRIES - 1:
                await asyncio.sleep(0.5 * (attempt + 1))
    return []


def _normalize_semantic_scholar(payload: dict) -> list[dict]:
    out: list[dict] = []
    for item in payload.get("data", []) or []:
        if not isinstance(item, dict):
            continue
        external = item.get("externalIds") or {}
        authors_raw = item.get("authors") or []
        authors = [a.get("name", "").strip() for a in authors_raw if a.get("name")]
        out.append({
            "title": item.get("title"),
            "authors": authors,
            "year": item.get("year"),
            "doi": external.get("DOI"),
            "container_title": item.get("venue"),
            "publisher": None,
            "url": f"https://www.semanticscholar.org/paper/{item['paperId']}"
                   if item.get("paperId") else None,
            "type": None,
            "_source": "semantic_scholar",
        })
    return out


# ---------------------------------------------------------------------------
# OpenAlex
# ---------------------------------------------------------------------------

async def fetch_openalex(title: str, per_page: int = 3) -> list[dict]:
    headers = {"User-Agent": config.USER_AGENT, "Accept": "application/json"}
    # OpenAlex needs the search value escaped within the filter string
    safe_title = title.replace("|", " ").replace(",", " ")
    params = {
        "filter": f"title.search:{safe_title}",
        "per-page": str(per_page),
    }
    if config.CONTACT_MAILTO:
        # Polite pool. Anonymous search is load-shed with HTTP 503.
        params["mailto"] = config.CONTACT_MAILTO
    async with httpx.AsyncClient(timeout=config.API_TIMEOUT_SECONDS) as client:
        for attempt in range(config.MAX_API_RETRIES):
            started = time.monotonic()
            try:
                resp = await client.get(
                    config.OPENALEX_URL, params=params, headers=headers
                )
                elapsed = time.monotonic() - started
                log.debug(
                    "OpenAlex GET → %d (%.2fs, attempt %d/%d)",
                    resp.status_code, elapsed, attempt + 1, config.MAX_API_RETRIES,
                )
                if resp.status_code == 200:
                    hits = _normalize_openalex(resp.json())
                    log.info("OpenAlex: %d hits for title=%r", len(hits), title)
                    return hits
                if 400 <= resp.status_code < 500 and resp.status_code != 429:
                    log.info("OpenAlex HTTP %d for title=%r — no retry",
                             resp.status_code, title)
                    return []
                if resp.status_code == 503 and not config.CONTACT_MAILTO:
                    # Load shedding of anonymous search — policy, not a blip;
                    # retrying without a mailto cannot succeed within seconds.
                    log.warning(
                        "OpenAlex 503 (anonymous search load-shed) — no retry; "
                        "set CONTACT_MAILTO to join the polite pool"
                    )
                    return []
            except httpx.RequestError as e:
                log.warning(
                    "OpenAlex request error (attempt %d/%d): %s",
                    attempt + 1, config.MAX_API_RETRIES, e,
                )
            if attempt < config.MAX_API_RETRIES - 1:
                await asyncio.sleep(0.5 * (attempt + 1))
    return []


def _normalize_openalex(payload: dict) -> list[dict]:
    out: list[dict] = []
    for work in payload.get("results", []) or []:
        if not isinstance(work, dict):
            continue
        authors = []
        for ship in work.get("authorships", []) or []:
            author = (ship or {}).get("author") or {}
            name = author.get("display_name")
            if name:
                authors.append(name)
        venue = None
        primary = work.get("primary_location") or {}
        source = (primary or {}).get("source") or {}
        venue = source.get("display_name")
        publisher = source.get("host_organization_name")
        doi = work.get("doi")
        if isinstance(doi, str) and doi.startswith("https://doi.org/"):
            doi = doi[len("https://doi.org/"):]
        out.append({
            "title": work.get("title"),
            "authors": authors,
            "year": work.get("publication_year"),
            "doi": doi,
            "container_title": venue,
            "publisher": publisher,
            "url": work.get("id"),
            "type": work.get("type"),
            "_source": "openalex",
        })
    return out


# ---------------------------------------------------------------------------
# arXiv (Atom XML)
# ---------------------------------------------------------------------------

_ATOM_NS = "{http://www.w3.org/2005/Atom}"


async def fetch_arxiv(title: str, max_results: int = 3) -> list[dict]:
    headers = {"User-Agent": config.USER_AGENT}
    # Quote the phrase. arXiv's parser splits an unquoted multi-word ti: value
    # into separate tokens, which made every search return unrelated papers
    # (measured 2026-08-03: `ti:Attention Is All You Need` → "Quit When You
    # Can…", "GAN Vocoder…"; `ti:"Attention Is All You Need"` → the paper
    # itself at rank 1). A double quote inside the title would close the
    # phrase early, so quotes are dropped and whitespace collapsed.
    safe_title = " ".join(title.replace('"', " ").split())
    params = {
        "search_query": f'ti:"{safe_title}"',
        "max_results": str(max_results),
    }
    # follow_redirects: arXiv has answered plain-http requests with 301 for a
    # while; follow defensively so a future endpoint move doesn't silently
    # zero this source again.
    async with httpx.AsyncClient(
        timeout=config.API_TIMEOUT_SECONDS, follow_redirects=True
    ) as client:
        for attempt in range(config.MAX_API_RETRIES):
            started = time.monotonic()
            try:
                resp = await client.get(
                    config.ARXIV_URL, params=params, headers=headers
                )
                elapsed = time.monotonic() - started
                log.debug(
                    "arXiv GET → %d (%.2fs, attempt %d/%d)",
                    resp.status_code, elapsed, attempt + 1, config.MAX_API_RETRIES,
                )
                if resp.status_code == 200:
                    hits = _normalize_arxiv(resp.text)
                    log.info("arXiv: %d hits for title=%r", len(hits), title)
                    return hits
                if 400 <= resp.status_code < 500:
                    log.info("arXiv HTTP %d for title=%r — no retry",
                             resp.status_code, title)
                    return []
            except httpx.RequestError as e:
                log.warning(
                    "arXiv request error (attempt %d/%d): %s",
                    attempt + 1, config.MAX_API_RETRIES, e,
                )
            if attempt < config.MAX_API_RETRIES - 1:
                await asyncio.sleep(0.5 * (attempt + 1))
    return []


def _normalize_arxiv(xml_text: str) -> list[dict]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    out: list[dict] = []
    for entry in root.findall(f"{_ATOM_NS}entry"):
        title_el = entry.find(f"{_ATOM_NS}title")
        title = (title_el.text or "").strip() if title_el is not None else None
        # arXiv wraps long titles with newlines + indentation; collapse them.
        if title:
            title = " ".join(title.split())

        authors = []
        for a in entry.findall(f"{_ATOM_NS}author"):
            name_el = a.find(f"{_ATOM_NS}name")
            if name_el is not None and name_el.text:
                authors.append(name_el.text.strip())

        year: Optional[int] = None
        published = entry.find(f"{_ATOM_NS}published")
        if published is not None and published.text:
            try:
                year = int(published.text[:4])
            except ValueError:
                year = None

        id_el = entry.find(f"{_ATOM_NS}id")
        url = id_el.text.strip() if id_el is not None and id_el.text else None

        out.append({
            "title": title,
            "authors": authors,
            "year": year,
            "doi": None,
            "container_title": "arXiv",
            "publisher": None,
            "url": url,
            "type": "preprint",
            "_source": "arxiv",
        })
    return out


# ---------------------------------------------------------------------------
# CrossRef bibliographic search (query.bibliographic)
# ---------------------------------------------------------------------------

async def fetch_crossref_search(title: str, rows: int = 3) -> list[dict]:
    """Search CrossRef by bibliographic string and return normalized candidates.

    Uses the shared `normalize_crossref` so each hit has the same flat shape as
    the other backends. CrossRef indexes publisher DOIs (ACM, IEEE, Springer,
    Elsevier) that the other three sources frequently miss or rank poorly.
    """
    headers = {"User-Agent": config.USER_AGENT, "Accept": "application/json"}
    params = {
        "query.bibliographic": title,
        "rows": str(rows),
        "select": "DOI,title,author,issued,container-title,publisher,type,volume,issue,page",
    }
    if config.CONTACT_MAILTO:
        params["mailto"] = config.CONTACT_MAILTO  # polite pool: faster, stabler
    async with httpx.AsyncClient(timeout=config.API_TIMEOUT_SECONDS) as client:
        for attempt in range(config.MAX_API_RETRIES):
            started = time.monotonic()
            try:
                resp = await client.get(
                    config.CROSSREF_SEARCH_URL, params=params, headers=headers
                )
                elapsed = time.monotonic() - started
                log.debug(
                    "CrossRef search GET → %d (%.2fs, attempt %d/%d)",
                    resp.status_code, elapsed, attempt + 1, config.MAX_API_RETRIES,
                )
                if resp.status_code == 200:
                    hits = _normalize_crossref_search(resp.json())
                    log.info("CrossRef search: %d hits for title=%r", len(hits), title)
                    return hits
                if 400 <= resp.status_code < 500 and resp.status_code != 429:
                    log.info("CrossRef search HTTP %d for title=%r — no retry",
                             resp.status_code, title)
                    return []
            except httpx.RequestError as e:
                log.warning(
                    "CrossRef search request error (attempt %d/%d): %s",
                    attempt + 1, config.MAX_API_RETRIES, e,
                )
            if attempt < config.MAX_API_RETRIES - 1:
                await asyncio.sleep(0.5 * (attempt + 1))
    return []


def _normalize_crossref_search(payload: dict) -> list[dict]:
    """Flatten CrossRef's `{message: {items: [...]}}` search envelope.

    Each item is a standard CrossRef work record, so `normalize_crossref`
    handles it; we add the `_source` tag and a `url` derived from the DOI
    (the search select doesn't return a landing-page URL) so the candidate
    matches the shape the other backends produce.
    """
    message = payload.get("message") if isinstance(payload, dict) else None
    items = (message or {}).get("items") or []
    out: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        cand = normalize_crossref(item)
        doi = cand.get("doi")
        cand["url"] = f"https://doi.org/{doi}" if doi else None
        cand["_source"] = "crossref"
        out.append(cand)
    return out
