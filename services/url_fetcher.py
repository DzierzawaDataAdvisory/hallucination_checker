"""Fetch a URL and extract publication metadata for reference verification.

Looks at, in order of preference:
  1. Schema.org JSON-LD (Article / ScholarlyArticle / NewsArticle / @graph entries)
  2. Highwire Press meta tags (citation_title, citation_author, citation_doi, …)
  3. Open Graph + article:* meta tags
  4. Dublin Core (dc.*) meta tags
  5. Bare <title>
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any, Optional

import httpx
from bs4 import BeautifulSoup

import config


log = logging.getLogger("referenzpruefer.url")


class URLFetchError(RuntimeError):
    """Raised when a URL repeatedly fails to load (5xx, timeout, network)."""


_ARTICLE_TYPES = {
    "Article",
    "ScholarlyArticle",
    "ResearchArticle",
    "NewsArticle",
    "BlogPosting",
    "WebPage",
    "Report",
    "Book",
    "Chapter",
}

_DOI_PREFIXES = (
    "doi:",
    "https://doi.org/",
    "http://doi.org/",
    "https://dx.doi.org/",
    "http://dx.doi.org/",
)


# ---------------------------------------------------------------------------
# HTTP fetch
# ---------------------------------------------------------------------------

async def fetch_url_metadata(url: str) -> Optional[dict]:
    """GET the URL and return normalized metadata, or None for 4xx.

    Raises URLFetchError on persistent transport failure (5xx, timeout, DNS).
    """
    headers = {
        "User-Agent": config.USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    last_exc: Exception | None = None

    async with httpx.AsyncClient(
        timeout=config.API_TIMEOUT_SECONDS,
        follow_redirects=True,
    ) as client:
        for attempt in range(config.MAX_API_RETRIES):
            started = time.monotonic()
            try:
                # Stream so we can enforce a body-size cap without first
                # loading the whole page into memory.
                async with client.stream("GET", url, headers=headers) as resp:
                    elapsed = time.monotonic() - started
                    log.debug(
                        "GET %s → %d (%.2fs, attempt %d/%d, final_url=%s)",
                        url, resp.status_code, elapsed,
                        attempt + 1, config.MAX_API_RETRIES, resp.url,
                    )
                    if resp.status_code == 200:
                        cl = resp.headers.get("content-length")
                        if cl and cl.isdigit() and int(cl) > config.MAX_URL_RESPONSE_BYTES:
                            raise URLFetchError(
                                f"Antwort zu groß: Content-Length {cl} bytes > "
                                f"{config.MAX_URL_RESPONSE_BYTES}"
                            )
                        body = bytearray()
                        async for chunk in resp.aiter_bytes():
                            body.extend(chunk)
                            if len(body) > config.MAX_URL_RESPONSE_BYTES:
                                raise URLFetchError(
                                    f"Antwort > {config.MAX_URL_RESPONSE_BYTES} bytes — Abbruch"
                                )
                        encoding = resp.encoding or "utf-8"
                        text = body.decode(encoding, errors="replace")
                        return parse_html_metadata(text, str(resp.url))
                    if 400 <= resp.status_code < 500:
                        log.info("URL HTTP %d for %s — no retry", resp.status_code, url)
                        return None
                    if 500 <= resp.status_code < 600:
                        last_exc = URLFetchError(f"HTTP {resp.status_code}")
                        log.warning(
                            "URL HTTP %d for %s (attempt %d/%d)",
                            resp.status_code, url, attempt + 1, config.MAX_API_RETRIES,
                        )
            except httpx.RequestError as e:
                last_exc = e
                log.warning(
                    "URL request error for %s (attempt %d/%d): %s",
                    url, attempt + 1, config.MAX_API_RETRIES, e,
                )
            except URLFetchError as e:
                # Size-cap violation: don't retry — the URL is going to
                # exceed the cap again on the same content.
                last_exc = e
                log.warning("URL size cap exceeded for %s: %s", url, e)
                break
            if attempt < config.MAX_API_RETRIES - 1:
                await asyncio.sleep(0.5 * (attempt + 1))

    raise URLFetchError(f"URL-Abruf fehlgeschlagen: {last_exc}")


# ---------------------------------------------------------------------------
# HTML parsing
# ---------------------------------------------------------------------------

def parse_html_metadata(html: str, final_url: str) -> dict:
    """Extract a normalized metadata dict from an HTML page."""
    soup = BeautifulSoup(html, "html.parser")

    head_title = _head_title(soup)
    meta_single, citation_authors = _collect_meta(soup)
    jsonld_nodes = _collect_jsonld(soup)
    article_node = _pick_article_node(jsonld_nodes)

    return {
        "title": _pick_title(article_node, meta_single, head_title),
        "authors": _pick_authors(article_node, meta_single, citation_authors),
        "year": _pick_year(article_node, meta_single),
        "publisher": _pick_publisher(article_node, meta_single),
        "container_title": _pick_container(article_node, meta_single),
        "doi": _pick_doi(article_node, meta_single),
        "type": _pick_type(article_node),
        "url": meta_single.get("og:url") or final_url,
        "_source": "url_workflow",
    }


# ---------------------------------------------------------------------------
# Soup helpers
# ---------------------------------------------------------------------------

def _head_title(soup: BeautifulSoup) -> Optional[str]:
    tag = soup.find("title")
    if tag is None:
        return None
    text = tag.get_text(strip=True)
    return text or None


_RELEVANT_PREFIXES = ("og:", "article:", "citation_", "dc.", "dcterms.")


def _collect_meta(soup: BeautifulSoup) -> tuple[dict[str, str], list[str]]:
    """Return (single-valued meta tags by lowercased name, citation_authors[])."""
    single: dict[str, str] = {}
    citation_authors: list[str] = []
    for tag in soup.find_all("meta"):
        key = (tag.get("property") or tag.get("name") or "").lower()
        value = tag.get("content")
        if not key or value is None:
            continue
        if not any(key.startswith(p) for p in _RELEVANT_PREFIXES):
            # Also accept bare "doi" meta name on a few sites
            if key != "doi":
                continue
        if key == "citation_author":
            citation_authors.append(value)
        elif key not in single:
            single[key] = value
    return single, citation_authors


def _collect_jsonld(soup: BeautifulSoup) -> list[dict]:
    out: list[dict] = []
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string
        if not raw:
            # Some sites split content across child nodes
            raw = script.get_text() or ""
        raw = raw.strip()
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        out.extend(_flatten_jsonld(data))
    return out


def _flatten_jsonld(data: Any) -> list[dict]:
    if isinstance(data, list):
        flat: list[dict] = []
        for item in data:
            flat.extend(_flatten_jsonld(item))
        return flat
    if isinstance(data, dict):
        if isinstance(data.get("@graph"), list):
            return _flatten_jsonld(data["@graph"])
        return [data]
    return []


def _pick_article_node(jsonld: list[dict]) -> Optional[dict]:
    for node in jsonld:
        t = node.get("@type")
        if isinstance(t, list):
            if any(x in _ARTICLE_TYPES for x in t):
                return node
        elif isinstance(t, str) and t in _ARTICLE_TYPES:
            return node
    # Fall back to anything with a headline/name field.
    for node in jsonld:
        if "headline" in node or "name" in node:
            return node
    return None


# ---------------------------------------------------------------------------
# Field pickers (priority: JSON-LD > citation_* > og:* > dc.* > <title>)
# ---------------------------------------------------------------------------

def _pick_title(
    article: Optional[dict],
    meta: dict[str, str],
    head_title: Optional[str],
) -> Optional[str]:
    if article:
        for key in ("headline", "name"):
            v = article.get(key)
            if isinstance(v, str) and v.strip():
                return v.strip()
    for key in ("citation_title", "og:title", "dc.title", "dcterms.title"):
        v = meta.get(key)
        if v:
            return v.strip()
    return head_title


def _pick_authors(
    article: Optional[dict],
    meta: dict[str, str],
    citation_authors: list[str],
) -> list[str]:
    if article:
        a = article.get("author")
        names = _extract_jsonld_names(a)
        if names:
            return names
    if citation_authors:
        return list(citation_authors)
    for key in ("article:author", "og:author", "dc.creator", "dcterms.creator"):
        v = meta.get(key)
        if v:
            return [v.strip()]
    return []


def _extract_jsonld_names(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, dict):
        name = value.get("name")
        if isinstance(name, str) and name.strip():
            return [name.strip()]
        return []
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            out.extend(_extract_jsonld_names(item))
        return out
    return []


def _pick_year(article: Optional[dict], meta: dict[str, str]) -> Optional[int]:
    candidates: list[str] = []
    if article:
        for key in ("datePublished", "dateCreated", "dateModified"):
            v = article.get(key)
            if isinstance(v, str):
                candidates.append(v)
    for key in (
        "citation_publication_date",
        "citation_date",
        "article:published_time",
        "dc.date",
        "dcterms.issued",
        "dcterms.date",
    ):
        v = meta.get(key)
        if v:
            candidates.append(v)
    for raw in candidates:
        m = re.search(r"\b(1[5-9]\d{2}|20\d{2})\b", raw)
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                continue
    return None


def _pick_publisher(article: Optional[dict], meta: dict[str, str]) -> Optional[str]:
    if article:
        pub = article.get("publisher")
        if isinstance(pub, dict):
            name = pub.get("name")
            if isinstance(name, str) and name.strip():
                return name.strip()
        elif isinstance(pub, str) and pub.strip():
            return pub.strip()
    for key in ("citation_publisher", "dc.publisher"):
        v = meta.get(key)
        if v:
            return v.strip()
    return None


def _pick_container(article: Optional[dict], meta: dict[str, str]) -> Optional[str]:
    if article:
        ip = article.get("isPartOf")
        if isinstance(ip, dict):
            name = ip.get("name")
            if isinstance(name, str) and name.strip():
                return name.strip()
    for key in ("citation_journal_title", "og:site_name", "dc.source"):
        v = meta.get(key)
        if v:
            return v.strip()
    return None


def _pick_doi(article: Optional[dict], meta: dict[str, str]) -> Optional[str]:
    if article:
        for key in ("identifier", "@id"):
            doi = _doi_from_value(article.get(key))
            if doi:
                return doi
    for key in ("citation_doi", "doi"):
        v = meta.get(key)
        if v:
            doi = _doi_from_value(v)
            if doi:
                return doi
    return None


def _doi_from_value(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        return _strip_doi_prefix(value)
    if isinstance(value, dict):
        for key in ("value", "@id", "@value"):
            v = value.get(key)
            if isinstance(v, str):
                doi = _strip_doi_prefix(v)
                if doi:
                    return doi
        return None
    if isinstance(value, list):
        for item in value:
            doi = _doi_from_value(item)
            if doi:
                return doi
    return None


def _strip_doi_prefix(s: str) -> Optional[str]:
    s = s.strip()
    for prefix in _DOI_PREFIXES:
        if s.lower().startswith(prefix):
            s = s[len(prefix):]
            break
    return s if s.startswith("10.") else None


def _pick_type(article: Optional[dict]) -> Optional[str]:
    if not article:
        return None
    t = article.get("@type")
    if isinstance(t, str):
        return t
    if isinstance(t, list) and t:
        return next((x for x in t if isinstance(x, str)), None)
    return None
