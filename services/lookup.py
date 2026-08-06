"""Stufe 4 des Einlese-Workflows: Nachweise holen, ohne LLM.

Die geparsten Einträge (Stufe 3) tragen bereits alles, was für die Wahl des
Nachweiswegs nötig ist. Diese Stufe teilt sie danach auf, holt für die
eindeutig adressierbaren Einträge den Nachweis über HTTP und legt Anfrage und
Antwort als Paar ab:

    doi    — DOI vorhanden -> CrossRef, ein Aufruf, autoritative Antwort
    url    — Link ohne DOI -> Seite abrufen und Metadaten auslesen
    title  — weder noch    -> bleibt für die Titelsuche (Stufe 5)

Auf jedes Paar wird anschliessend derselbe deterministische Abgleich
angewandt, den der Graph benutzt (`candidate_match.verify_match`): stimmen
Titel, Jahr und alle zitierten Autoren, ist der Eintrag ohne Modell erledigt.
Nur der Rest geht später an das LLM.

Warum die Paare gespeichert werden: sie sind ein replaybarer Korpus (wie
`eval_out/`). Schwellwerte, Abgleichregeln und Berichtstexte lassen sich damit
offline gegen eine ganze Arbeit prüfen — ohne Netz, ohne Wartezeit und ohne
die höflichen API-Pools erneut zu belasten.
"""
from __future__ import annotations

import asyncio
import logging
import re
import socket
from dataclasses import asdict, dataclass, field
from typing import Optional
from urllib.parse import urlsplit, urlunsplit

import config
from services.candidate_match import verify_identified_match, verify_match
from services.external_apis import (
    ExternalAPIError,
    fetch_crossref_metadata,
    normalize_crossref,
    normalize_doi,
)
from services.url_fetcher import fetch_url_metadata

log = logging.getLogger("referenzpruefer.lookup")

ROUTE_DOI = "doi"
ROUTE_URL = "url"
ROUTE_TITLE = "title"


# --- 1. Aufteilen ------------------------------------------------------------

def split_by_route(entries: list[dict]) -> dict[str, list[int]]:
    """Indizes der Einträge je Nachweisweg — gleiche Reihenfolge wie im Graphen
    (`graph.nodes.route_decision`): DOI schlägt URL, URL schlägt Titelsuche."""
    routes: dict[str, list[int]] = {ROUTE_DOI: [], ROUTE_URL: [], ROUTE_TITLE: []}
    for i, entry in enumerate(entries):
        if entry.get("doi"):
            routes[ROUTE_DOI].append(i)
        elif entry.get("url"):
            routes[ROUTE_URL].append(i)
        else:
            routes[ROUTE_TITLE].append(i)
    return routes


# --- 2. DOI-Reparatur --------------------------------------------------------

# Wie viele Bindestrich-Varianten eines beschädigten DOI höchstens probiert
# werden. Jede Variante ist ein eigener HTTP-Aufruf, deshalb gedeckelt.
MAX_DOI_REPAIR_VARIANTS = 16

_DIGIT_BOUNDARY = re.compile(r"(?<=\d)(?=\d)")


def doi_repair_variants(doi: str, limit: int = MAX_DOI_REPAIR_VARIANTS) -> list[str]:
    """Kandidaten für einen durch die PDF-Silbentrennung beschädigten DOI.

    Beim Umbruch verschluckt die Textextraktion den Bindestrich im DOI:
    `10.1007/s12525-021-00475-2` kommt als `10.1007/s12525021-00475-2` an, und
    CrossRef antwortet mit 404. Die Reparatur setzt testweise je *einen*
    Bindestrich zwischen zwei Ziffern des Suffixes — das deckt sowohl den
    verlorenen als auch den verschobenen Strich (`…-007240` statt `…-00724-0`)
    ab. Reine Spekulation bleibt es trotzdem: nur was CrossRef bestätigt, wird
    übernommen.

    Der Präfix (`10.1007/`) bleibt unangetastet, er ist die Registrantennummer
    und enthält nie einen Trennstrich.
    """
    if "/" not in doi:
        return []
    prefix, _, suffix = doi.partition("/")
    positions = [m.start() for m in _DIGIT_BOUNDARY.finditer(suffix)]
    variants = [
        f"{prefix}/{suffix[:p]}-{suffix[p:]}" for p in positions
    ]
    return variants[:limit]


# --- 2b. Host-Reparatur ------------------------------------------------------

# Wie viele Hostnamen-Varianten höchstens probiert werden. Jede kostet eine
# DNS-Auflösung; nur die auflösbaren kosten anschliessend einen HTTP-Aufruf.
MAX_HOST_REPAIR_VARIANTS = 16

# Wenigstens zwei Zeichen links und rechts: "u-nileipzig" ist kein Hostname,
# den es zu probieren lohnt, und jede verworfene Variante spart eine Abfrage.
_MIN_LABEL_PART = 2


def host_repair_variants(url: str, limit: int = MAX_HOST_REPAIR_VARIANTS) -> list[str]:
    """Kandidaten für einen durch die PDF-Silbentrennung beschädigten Hostnamen.

    Dieselbe Beschädigung wie beim DOI, nur in der Adresse: aus
    `dbs.uni-leipzig.de` wird beim Umbruch `dbs.unileipzig.de`, aus
    `dblp.uni-trier.de` wird `dblp.unitrier.de`. Probiert wird je *ein*
    Bindestrich innerhalb einer Label-Grenze; die oberste Domain
    (`.de`, `.org`) bleibt unangetastet, dort steht nie ein Trennstrich.

    Enthält der Host bereits einen Bindestrich, wird nichts erzeugt — dann ist
    er sehr wahrscheinlich unversehrt, und wir würden nur raten.
    """
    parts = urlsplit(url)
    host = parts.hostname or ""
    if not host or "-" in host or "." not in host:
        return []
    labels = host.split(".")
    variants: list[str] = []
    for index in range(len(labels) - 1):  # ohne die TLD
        label = labels[index]
        for cut in range(_MIN_LABEL_PART, len(label) - _MIN_LABEL_PART + 1):
            repaired = list(labels)
            repaired[index] = f"{label[:cut]}-{label[cut:]}"
            new_host = ".".join(repaired)
            netloc = parts.netloc.replace(host, new_host, 1)
            variants.append(urlunsplit(parts._replace(netloc=netloc)))
    return variants[:limit]


async def host_resolves(host: str) -> bool:
    """Löst der Hostname auf? Vorfilter, damit nur plausible Varianten einen
    HTTP-Aufruf samt Zeitlimit und Wiederholungen kosten."""
    try:
        await asyncio.get_running_loop().getaddrinfo(host, None)
        return True
    except (socket.gaierror, OSError):
        return False


# --- 3. Nachweise holen ------------------------------------------------------

@dataclass
class Lookup:
    """Anfrage und Antwort als Paar, plus das Ergebnis des Abgleichs."""

    index: int
    route: str
    query: str                      # angefragter DOI bzw. angefragte URL
    status: str                     # ok | not_found | error | skipped
    request_url: str | None = None
    repaired_from: str | None = None
    attempts: int = 1
    response: dict | None = None    # vereinheitlichte Metadaten
    error: str | None = None
    verdict: str = "open"           # verified | open
    reasoning: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _ref_for_match(entry: dict) -> dict:
    """Die Felder, die `verify_match` vergleicht — der Rest interessiert dort
    nicht."""
    return {
        "title": entry.get("title"),
        "year": entry.get("year"),
        "authors": entry.get("authors") or [],
        "volume": entry.get("volume"),
        "pages": entry.get("pages"),
    }


def _apply_gate(lookup: Lookup, entry: dict) -> None:
    """Den deterministischen Abgleich auf ein Paar anwenden.

    Für den DOI-Weg gilt die schwächere Anforderung: die Identität steht durch
    den DOI fest, geprüft wird nur noch, ob die Angaben dazu passen. Für den
    URL-Weg bleibt es beim strengen Abgleich — eine Seite kann alles Mögliche
    sein, erst Titel, Jahr und Autoren machen sie zum Nachweis.
    """
    if lookup.status != "ok" or not lookup.response:
        return
    check = verify_identified_match if lookup.route == ROUTE_DOI else verify_match
    verdict = check(
        _ref_for_match(entry), lookup.response, threshold=config.VERIFY_MATCH_RATIO
    )
    if verdict is None:
        return
    lookup.verdict = "verified"
    lookup.reasoning = verdict.reasoning
    lookup.notes = list(verdict.notes)


async def lookup_doi(index: int, entry: dict, *, repair: bool = True) -> Lookup:
    """Einen DOI-Eintrag über CrossRef nachweisen."""
    doi = normalize_doi(str(entry.get("doi") or ""))
    result = Lookup(
        index=index,
        route=ROUTE_DOI,
        query=doi,
        status="error",
        request_url=config.CROSSREF_API_URL.format(doi=doi),
    )
    if not doi.startswith("10."):
        result.status = "skipped"
        result.error = "Kein DOI in der Form 10.…/…"
        return result

    try:
        message = await fetch_crossref_metadata(doi)
    except ExternalAPIError as e:
        result.error = str(e)
        return result

    if message is None and repair:
        for attempt, variant in enumerate(doi_repair_variants(doi), start=2):
            try:
                message = await fetch_crossref_metadata(variant)
            except ExternalAPIError as e:
                result.error = str(e)
                result.attempts = attempt
                return result
            if message is not None:
                result.repaired_from = doi
                result.query = variant
                result.request_url = config.CROSSREF_API_URL.format(doi=variant)
                result.attempts = attempt
                log.info("DOI repariert: %s -> %s", doi, variant)
                break
            result.attempts = attempt

    if message is None:
        result.status = "not_found"
        return result
    result.status = "ok"
    result.response = normalize_crossref(message)
    return result


async def _try_url(url: str) -> tuple[Optional[dict], Optional[str]]:
    """(Metadaten, Fehlertext) für einen Abruf — wirft nie."""
    try:
        return await fetch_url_metadata(url), None
    except Exception as e:  # noqa: BLE001 - Netzfehler darf den Lauf nicht abbrechen
        return None, f"{type(e).__name__}: {e}"


async def lookup_url(index: int, entry: dict, *, repair: bool = True) -> Lookup:
    """Einen Eintrag mit Link (ohne DOI) über die Seite selbst nachweisen."""
    url = str(entry.get("url") or "")
    result = Lookup(
        index=index, route=ROUTE_URL, query=url, status="error", request_url=url
    )
    metadata, error = await _try_url(url)
    result.error = error

    if metadata is None and repair:
        for variant in host_repair_variants(url):
            host = urlsplit(variant).hostname or ""
            if not await host_resolves(host):
                continue
            result.attempts += 1
            metadata, error = await _try_url(variant)
            if metadata:
                result.repaired_from = url
                result.query = variant
                result.request_url = variant
                result.error = None
                log.info("Host repariert: %s -> %s", url, variant)
                break
            result.error = error

    if metadata is None:
        result.status = "not_found" if result.error is None else "error"
        return result
    result.status = "ok"
    result.response = metadata
    return result


async def resolve_entries(
    entries: list[dict],
    *,
    routes: Optional[dict[str, list[int]]] = None,
    include_urls: bool = True,
    concurrency: Optional[int] = None,
    repair: bool = True,
) -> list[Lookup]:
    """Alle eindeutig adressierbaren Einträge nachweisen, parallel.

    Die Parallelität ist dieselbe wie im Graphen (`VERIFY_CONCURRENCY`) —
    genug, um die Latenz zu verstecken, wenig genug, um die höflichen Pools
    von CrossRef und OpenAlex nicht zu strapazieren.
    """
    routes = routes or split_by_route(entries)
    limit = concurrency or config.VERIFY_CONCURRENCY
    semaphore = asyncio.Semaphore(limit)

    async def guarded(coro_factory):
        async with semaphore:
            return await coro_factory()

    jobs = [
        guarded(lambda i=i: lookup_doi(i, entries[i], repair=repair))
        for i in routes[ROUTE_DOI]
    ]
    if include_urls:
        jobs += [
            guarded(lambda i=i: lookup_url(i, entries[i], repair=repair))
            for i in routes[ROUTE_URL]
        ]

    results: list[Lookup] = list(await asyncio.gather(*jobs))
    for result in results:
        _apply_gate(result, entries[result.index])
    results.sort(key=lambda r: r.index)
    log.info(
        "%d Nachweise geholt, %d davon deterministisch verifiziert",
        len(results), sum(1 for r in results if r.verdict == "verified"),
    )
    return results


def apply_repairs(entries: list[dict], lookups: list[Lookup]) -> int:
    """Reparierte Adressen in die Einträge zurückschreiben; Anzahl der Änderungen.

    Ohne das arbeitet jede spätere Stufe wieder mit der beschädigten Adresse
    aus dem PDF — der Nachweis wurde zwar unter `dbs.uni-leipzig.de` gefunden,
    im Eintrag steht aber weiter `dbs.unileipzig.de`, und der nächste Abruf
    läuft erneut ins Leere. Betrifft auch den Bericht: dort soll die Adresse
    stehen, die tatsächlich funktioniert.
    """
    changed = 0
    for lookup in lookups:
        if not lookup.repaired_from:
            continue
        entry = entries[lookup.index]
        field_name = "doi" if lookup.route == ROUTE_DOI else "url"
        if entry.get(field_name) != lookup.query:
            entry[field_name] = lookup.query
            entry.setdefault("details", {})["repariert_von"] = lookup.repaired_from
            changed += 1
    return changed


def summarize(entries: list[dict], lookups: list[Lookup]) -> dict:
    """Kennzahlen für den Bericht: was ist erledigt, was bleibt offen."""
    routes = split_by_route(entries)
    verified = [l for l in lookups if l.verdict == "verified"]
    return {
        "entries": len(entries),
        "route_doi": len(routes[ROUTE_DOI]),
        "route_url": len(routes[ROUTE_URL]),
        "route_title": len(routes[ROUTE_TITLE]),
        "looked_up": len(lookups),
        "found": sum(1 for l in lookups if l.status == "ok"),
        "not_found": sum(1 for l in lookups if l.status == "not_found"),
        "errors": sum(1 for l in lookups if l.status == "error"),
        "repaired_doi": sum(
            1 for l in lookups if l.repaired_from and l.route == ROUTE_DOI
        ),
        "repaired_url": sum(
            1 for l in lookups if l.repaired_from and l.route == ROUTE_URL
        ),
        "verified_without_llm": len(verified),
        "open_for_llm": len(entries) - len(verified),
    }
