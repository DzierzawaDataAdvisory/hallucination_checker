"""HTTP clients for the public metadata APIs. MVP: CrossRef only."""
from __future__ import annotations

import asyncio
import html
import logging
import time
from typing import Optional

import httpx

import config


log = logging.getLogger("referenzpruefer.crossref")


# DOIs in extracted references show up in many shapes — LLMs often keep the
# `doi:` prefix or even the full `https://doi.org/…` URL. CrossRef wants the
# bare identifier (`10.…/…`), otherwise the request 404s with no useful signal.
_DOI_PREFIXES = (
    "doi:",
    "doi.org/",
    "https://doi.org/",
    "http://doi.org/",
    "https://dx.doi.org/",
    "http://dx.doi.org/",
)


def normalize_doi(raw: str) -> str:
    """Strip common DOI prefixes and surrounding whitespace/punctuation.

    Returns the input unchanged if no known prefix applies — callers are
    responsible for verifying the result still starts with '10.'.
    """
    if not raw:
        return ""
    s = raw.strip().strip(".,;)")
    lower = s.lower()
    for prefix in _DOI_PREFIXES:
        if lower.startswith(prefix):
            s = s[len(prefix):]
            break
    return s.strip()


class ExternalAPIError(RuntimeError):
    """Transport-level failure talking to a metadata API after all retries."""


async def fetch_crossref_metadata(doi: str) -> Optional[dict]:
    """Returns CrossRef's `message` payload, or None if the DOI is unknown.
    Raises ExternalAPIError on persistent transport failures.
    """
    headers = {
        "User-Agent": config.USER_AGENT,
        "Accept": "application/json",
    }
    url = config.CROSSREF_API_URL.format(doi=doi.strip())
    params = {"mailto": config.CONTACT_MAILTO} if config.CONTACT_MAILTO else None

    async with httpx.AsyncClient(timeout=config.API_TIMEOUT_SECONDS) as client:
        last_exc: Exception | None = None
        for attempt in range(config.MAX_API_RETRIES):
            started = time.monotonic()
            try:
                resp = await client.get(
                    url, params=params, headers=headers, follow_redirects=True
                )
                elapsed = time.monotonic() - started
                log.debug(
                    "GET %s → %d (%.2fs, attempt %d/%d)",
                    url, resp.status_code, elapsed,
                    attempt + 1, config.MAX_API_RETRIES,
                )
                if resp.status_code == 200:
                    payload = resp.json()
                    return payload.get("message") if isinstance(payload, dict) else None
                if resp.status_code == 404:
                    return None
                if 500 <= resp.status_code < 600:
                    last_exc = ExternalAPIError(f"CrossRef HTTP {resp.status_code}")
                    log.warning(
                        "CrossRef HTTP %d for doi=%s (attempt %d/%d)",
                        resp.status_code, doi, attempt + 1, config.MAX_API_RETRIES,
                    )
                else:
                    # 4xx other than 404: treat as not-found, no retry
                    log.info("CrossRef HTTP %d for doi=%s — no retry", resp.status_code, doi)
                    return None
            except httpx.RequestError as e:
                last_exc = e
                log.warning(
                    "CrossRef request error for doi=%s (attempt %d/%d): %s",
                    doi, attempt + 1, config.MAX_API_RETRIES, e,
                )
            if attempt < config.MAX_API_RETRIES - 1:
                await asyncio.sleep(0.5 * (attempt + 1))
        raise ExternalAPIError(
            f"CrossRef-Abruf fehlgeschlagen nach {config.MAX_API_RETRIES} Versuchen: {last_exc}"
        )


def _decode(value):
    """CrossRef ships HTML entities in text fields — `Business &amp; …`. Left
    encoded they skew the deterministic title comparison and appear verbatim
    in the report."""
    return html.unescape(value) if isinstance(value, str) else value


def normalize_crossref(message: dict) -> dict:
    """Pull the commonly-used fields out of CrossRef's `message` envelope
    into a flat dict that's easier to compare and to feed to the LLM."""
    title = message.get("title")
    if isinstance(title, list) and title:
        title = title[0]
    container = message.get("container-title")
    if isinstance(container, list) and container:
        container = container[0]
    title = _decode(title)
    container = _decode(container)

    authors: list[str] = []
    for a in message.get("author", []) or []:
        family = (a.get("family") or "").strip()
        given = (a.get("given") or "").strip()
        if family and given:
            authors.append(_decode(f"{family}, {given}"))
        elif family:
            authors.append(_decode(family))

    year: Optional[int] = None
    issued = message.get("issued") or {}
    parts = issued.get("date-parts") or []
    if parts and parts[0]:
        try:
            year = int(parts[0][0])
        except (TypeError, ValueError):
            year = None

    return {
        "title": title,
        "container_title": container,
        "authors": authors,
        "year": year,
        "doi": message.get("DOI"),
        "publisher": _decode(message.get("publisher")),
        "volume": message.get("volume"),
        "issue": message.get("issue"),
        "page": message.get("page"),
        "type": message.get("type"),
    }
