"""Stufe 3 des Einlese-Workflows: Verzeichniseinträge deterministisch zerlegen.

Kein LLM, kein Netz — reine Mustererkennung auf dem bereinigten
Literaturverzeichnis (litref.md aus services.toc_locator):

    1. split_entries   — Text in einzelne Einträge trennen
    2. detect_style    — APA oder deutscher "in:"-Stil?
    3. classify_type   — Journal / Konferenz / Buch / Online / unbekannt
    4. parse_entry     — Felder je Typ und Stil herausziehen

Zweck ist die Vorentlastung des LLM: was die Muster sicher entscheiden, muss
kein Modell mehr entscheiden. Jeder Eintrag trägt deshalb `needs_llm` und
`missing` — die Nachbearbeitung bekommt genau die Einträge, bei denen die
Regeln nicht ausreichen (typischerweise Beiträge in Sammelwerken, deren
Struktur mit der eines Konferenzbands formal identisch ist).

**Zwei Zitierstile, einer davon Standard.** APA ist der Zielstil:

    Autoren (Jahr). Titel. Container, Band(Heft), Seiten. https://doi.org/…

Er ist deterministisch der dankbarere: der DOI belegt Journal- oder
Konferenzbeitrag eindeutig, Band und Heft stehen in fester Form. Daneben
bleibt der in älteren deutschen Arbeiten übliche Stil unterstützt:

    Nachname, I. (Jahr), Titel, in: Container, Band, Jahr, Heft, S.x-y

`detect_style` entscheidet das *pro Verzeichnis* per Mehrheit statt pro
Eintrag — innerhalb einer Arbeit ist der Stil einheitlich, und eine
Einzelfallentscheidung würde bei Mischformen nur unnötig streuen. Sprache
(deutsch/englisch) spielt für die Muster keine Rolle; beide Stile kommen in
beiden Sprachen vor.

`ref_type` benutzt die Werte aus graph.state.RefType (article / book /
website / conference / unknown), damit die Ergebnisse ohne Übersetzung in ein
`Reference` passen. Der Rest der Felder folgt derselben Benennung; alles, was
nur für einen Typ gilt, liegt in `details`.
"""
from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field

log = logging.getLogger("referenzpruefer.entryparser")

STYLE_APA = "apa"
STYLE_GERMAN = "german"


# --- 0. Markdown-Reste entfernen ---------------------------------------------

# APA setzt Zeitschriftennamen und Buchtitel kursiv; pymupdf4llm gibt das als
# _…_ bzw. **…** zurück, und den hängenden Einzug als Listenpunkt. Beides ist
# für die Musterkennung Rauschen.
_MD_BULLET = re.compile(r"(?m)^\s*[-*+]\s+")
_MD_BOLD = re.compile(r"\*\*(.+?)\*\*")
_MD_ITALIC_STAR = re.compile(r"(?<!\*)\*(?!\*)([^*\n]+?)\*(?!\*)")
_MD_ITALIC_US = re.compile(r"(?<!\w)_(?=\S)([^_\n]+?)(?<=\S)_(?!\w)")
# Nach dem Entfernen der Marker bleibt "Endowment , 9" stehen — das Leerzeichen
# gehörte zum Auszeichnungsrand, nicht zum Satz.
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:)])")
# "1– 50" und "24212– - - - 24240" -> "1–50" / "24212–24240": Seitenbereiche
# brechen im PDF-Text hinter dem Gedankenstrich um, und der zweite Teil bringt
# beim Reflow Listenstriche mit.
_SPLIT_RANGE = re.compile(r"(\d)\s*([–—-])(?:\s*[–—-])*\s*(\d)")
# Ein DOI, in dem jeder Bindestrich zu einem Leerzeichen geworden ist:
# "10.1007/s11227 024 06368 3". Repariert wird nur, wenn mindestens zwei
# solcher Stücke folgen — ein einzelnes ("…/3448247 2023") wäre genauso gut
# eine Jahreszahl hinter einem intakten DOI.
_SPACED_DOI = re.compile(
    r"(10\.\d{4,9}/[^\s,]*)((?:\s+[0-9a-z.]*\d[0-9a-z.]*){2,})(?=[\s,.]|$)"
)
# "9 (12)" -> "9(12)": das Leerzeichen stammt vom Rand der Kursivauszeichnung
# um die Bandzahl, nicht aus der Zitierweise.
_VOLUME_SPACE = re.compile(r"(\d)\s+\((\d)")
# Im PDF umbrochene URLs kommen als "…/manager wiki.com/strategiebe wertung/…"
# zurück — der Trennstrich ist beim Reflow zum Leerzeichen geworden.
# Zusammengezogen wird nur ein Folgestück, das klein oder mit Ziffer beginnt
# **und** selbst nach URL aussieht (Punkt, Schrägstrich, Bindestrich …) oder
# höchstens drei Zeichen lang ist. Damit bleibt Fliesstext hinter einer URL
# ("…/x.html Zugriff am 01.01.2024", "… data quality") unangetastet.
_BROKEN_URL = re.compile(
    r"(https?://[^\s,]*[\w/.\-])\s+"
    r"([a-z0-9](?:[\w\-./%?=&#]*[./\-_=%?#][\w\-./%?=&#]*|[\w\-]{0,2}))(?=[\s,]|$)"
)


# "miteinbe- - ziehen": ein am Seitenumbruch getrenntes Wort, dessen zweiter
# Teil beim Reflow einen Listenstrich mitbekommen hat. Ein doppelter Strich
# mit Leerzeichen ist in keiner Schreibweise gültig, also immer Reparatur —
# ausser vor "und"/"oder" (Ergänzungsstrich, siehe _SOFT_HYPHEN_EXCEPTIONS).
_DOUBLE_HYPHEN = re.compile(r"(\w)-\s+-\s+(\w+)")


def _repair_double_hyphen(match: re.Match) -> str:
    if match.group(2).lower() in _SOFT_HYPHEN_EXCEPTIONS:
        return match.group(0)
    return match.group(1) + match.group(2)


def clean_markdown(text: str) -> str:
    """Auszeichnungsreste aus dem Verzeichnis entfernen."""
    text = _DOUBLE_HYPHEN.sub(_repair_double_hyphen, text)
    text = _MD_BULLET.sub("", text)
    text = _MD_BOLD.sub(r"\1", text)
    text = _MD_ITALIC_STAR.sub(r"\1", text)
    text = _MD_ITALIC_US.sub(r"\1", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = _VOLUME_SPACE.sub(r"\1(\2", text)
    text = _SPACED_DOI.sub(lambda m: m.group(1) + re.sub(r"\s+", "-", m.group(2)), text)
    # Wiederholt, weil eine URL an mehreren Stellen gebrochen sein kann.
    while True:
        repaired = _BROKEN_URL.sub(r"\1\2", text)
        if repaired == text:
            break
        text = repaired
    return _SPLIT_RANGE.sub(r"\1\2\3", text)


# --- 1. Einträge trennen -----------------------------------------------------

# Eine Zeile, die mit einer Initiale beginnt, beginnt nie einen Eintrag:
# "P., Stonebraker, M. & Tang, N. (2016)" ist die Fortsetzung einer
# umbrochenen Autorenliste. In APA-Verzeichnissen mit hängendem Einzug ist das
# der Regelfall, sobald die Autorenliste über die Zeile hinausgeht.
_LINE_INITIALS_START = re.compile(r"^\s*[A-ZÄÖÜ]\.")

# "Nachname, I." am Zeilenanfang — das eindeutigste Anfangssignal.
_LINE_AUTHOR_START = re.compile(
    r"^\s*(?:\[\d+\]\s*)?[A-ZÄÖÜ][A-Za-zÄÖÜäöüß'’\-]+,\s+[A-ZÄÖÜ]"
)

# Wie weit am Zeilenanfang nach einer Jahresklammer gesucht wird — sie steht
# hinter der Autorenliste, die lang sein kann, aber nicht beliebig lang.
_YEAR_SCAN_CHARS = 250

# Zweiter Eintrag *innerhalb* einer Zeile: im PDF fehlt gelegentlich der
# Absatzumbruch, dann klebt "…S.137-144. Gansor, T., Totok, A. (2015), …" an
# der Vorgängerangabe. Getrennt wird nur, wenn davor ein plausibles
# Eintragsende steht UND kurz dahinter eine Jahresklammer folgt.
_INLINE_ENTRY_START = re.compile(
    r"(?<=[.\d\)\]])(?<![A-ZÄÖÜ]\.)\s+"
    r"(?=[A-ZÄÖÜ][A-Za-zÄÖÜäöüß'’\-]+,\s+[A-ZÄÖÜ]\.[^()]{0,100}\((?:\d{4}|o\.\s?J\.))"
)
# Die zweite Bedingung schliesst eine Initiale als "Eintragsende" aus: in
# "…, Paris, N. Griffon, N. (2018)" ist "N." der Vorname des vorigen Autors,
# kein Satzende — ohne diesen Ausschluss zerschneidet die Regel Autorenlisten.

# Jahresangabe in Klammern: "(2019)", "(2019a)", "(o.J.)", auch "(2010, Hrsg.)"
# und "(Hrsg. ,1951)" — deshalb wird der Klammerinhalt nach einer Jahreszahl
# durchsucht statt auf ihn allein zu matchen.
_YEAR_IN_PARENS = re.compile(r"\(([^()]*(?:(?:19|20)\d{2}[a-z]?|o\.\s?[JD]\.|n\.\s?d\.)[^()]*)\)")
_YEAR_VALUE = re.compile(r"(?:19|20)\d{2}")


def split_entries(markdown: str) -> list[str]:
    """Das bereinigte Literaturverzeichnis in einzelne Einträge zerlegen.

    Eine Zeile beginnt einen neuen Eintrag, wenn sie mit "Nachname, I."
    anfängt **oder** eine Jahresklammer im Kopf trägt — und in keinem Fall,
    wenn sie mit einer Initiale beginnt. Zwei positive Signale statt eines,
    weil beide für sich Lücken haben: Körperschaften ("DAMA International
    (2017)") haben keinen Nachnamen im Autorenformat, und bei umbrochenen
    APA-Autorenlisten steht die Jahresklammer erst auf der Folgezeile.

    Alles andere gilt als Fortsetzung. Das ist die vorsichtige Richtung: eine
    verpasste Grenze klebt zwei Angaben zusammen und fällt im JSON auf, eine
    falsche erfindet eine Quelle, die es nicht gibt.
    """
    entries: list[str] = []
    for raw in clean_markdown(markdown).splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        starts = not _LINE_INITIALS_START.match(line) and (
            bool(_LINE_AUTHOR_START.match(line))
            or bool(_YEAR_IN_PARENS.search(line[:_YEAR_SCAN_CHARS]))
        )
        if starts or not entries:
            entries.append(line)
        else:
            entries[-1] = _join_wrapped(entries[-1], line)

    out: list[str] = []
    for entry in entries:
        out.extend(part.strip() for part in _INLINE_ENTRY_START.split(entry))
    return [e for e in out if e]


# Trennstrich am Zeilenende: im PDF umbrochene Wörter ("Klassifi-\nkation")
# werden ohne Strich zusammengezogen. Ausgenommen ist der Ergänzungsstrich
# ("Daten- und Informationsqualität"), sonst entstünde "Datenund".
_SOFT_HYPHEN_EXCEPTIONS = ("und", "oder", "bzw", "sowie", "or", "and")


def _join_wrapped(head: str, tail: str) -> str:
    """Eine Fortsetzungszeile an den laufenden Eintrag hängen."""
    if head.endswith("-"):
        first_word = re.split(r"[\s,;.]", tail.lstrip("- "), maxsplit=1)[0].lower()
        if tail[:1].islower() and first_word not in _SOFT_HYPHEN_EXCEPTIONS:
            return head[:-1] + tail.lstrip("- ")
    return f"{head} {tail}"


def normalize_bibliography(markdown: str) -> str:
    """Das Verzeichnis glätten: ein Eintrag pro Zeile, ohne Markdown-Reste.

    Fasst zusammen, was `split_entries` ohnehin tut, macht das Ergebnis aber
    als Datei sichtbar. Die Rohfassung aus dem PDF ist für Menschen wie für
    Muster unangenehm: eine Angabe verteilt sich über mehrere Absätze (der
    DOI steht regelmässig allein), die Kursivierung steht als `_…_` im Text,
    Seitenbereiche brechen am Gedankenstrich um, und umgekehrt hängen mehrere
    Angaben in einer Zeile, wenn im PDF der Absatzumbruch fehlt.

    Idempotent: auf ein bereits geglättetes Verzeichnis angewandt ändert sich
    nichts mehr.
    """
    return "\n".join(split_entries(markdown)) + "\n"


# --- 2. Stil bestimmen -------------------------------------------------------

# APA schliesst die Jahresklammer mit einem Punkt ab, der deutsche Stil mit
# einem Komma: "(2016). Detecting…" gegen "(2016), Profiling…".
_APA_YEAR = re.compile(r"\((?:19|20)\d{2}[a-z]?\)\s*\.")
_GERMAN_YEAR = re.compile(r"\((?:19|20)\d{2}[a-z]?\)\s*,")
# Zweites Merkmal des deutschen Stils: der Container hängt an "in:".
_GERMAN_IN = re.compile(r",\s*in:?\s+[A-ZÄÖÜ]", re.IGNORECASE)


def detect_style(entries: list[str]) -> str:
    """Zitierstil eines Verzeichnisses per Mehrheitsentscheid.

    Ohne klare Mehrheit gilt APA — das ist der Zielstil des Projekts, und ein
    APA-Eintrag, der versehentlich deutsch gelesen wird, verliert mehr Felder
    als umgekehrt.
    """
    apa = sum(1 for e in entries if _APA_YEAR.search(e))
    german = sum(
        1 for e in entries if _GERMAN_YEAR.search(e) or _GERMAN_IN.search(e)
    )
    style = STYLE_GERMAN if german > apa else STYLE_APA
    log.info("Zitierstil erkannt: %s (APA %d, deutsch %d)", style, apa, german)
    return style


# --- 3. Typ bestimmen --------------------------------------------------------

_DOI = re.compile(r"\b10\.\d{4,9}/[^\s,;]+")
_URL = re.compile(r"https?://[^\s,)]+")
_ONLINE_MARK = re.compile(r"zugriff am|auf den seiten|retrieved from|abgerufen", re.IGNORECASE)
_CONFERENCE_MARK = re.compile(
    r"\b(proceedings|conference|konferenz|workshop|symposium|tagungsband|"
    r"congress|kongress|colloquium)\b",
    re.IGNORECASE,
)
# Sammelwerksbeitrag: "in: X (Hrsg.)" bzw. APA "In X (Eds.), Werk" oder
# "In Lecture notes in computer science". Formal wie ein Konferenzband,
# inhaltlich ein Buchkapitel — bleibt bewusst "unknown" und geht ans LLM.
_EDITOR_MARK = re.compile(
    r"\(\s*hrsg\.?|\bhrsg\.?\s*\)|\(\s*eds?\.\s*\)|\beditors?\b", re.IGNORECASE
)
_APA_IN_MARK = re.compile(r"^In\s+[A-ZÄÖÜ]")
# Zeitschriftensignatur APA: "Container, 9(12)" oder "Container, 153,".
_APA_VOLUME = re.compile(r",\s*(\d{1,4})\s*(?:\((?P<issue>[^)]{1,12})\))?(?=[,.]|\s*$)")
# Deutscher Stil: nach "in:" ein Name, dann Band und Jahr als Zahlengruppen.
_JOURNAL_SIGNATURE = re.compile(
    r"\bin:?\s+[^,]+(?:,[^,\d]+)*,\s*\d{1,4},\s*(?:19|20)\d{2}\b", re.IGNORECASE
)
_JOURNAL_WORD = re.compile(
    r"\b(journal|zeitschrift|transactions|review|quarterly|letters|magazine|"
    r"annals|bulletin|neurocomputing|nature|science|informatics|endowment|"
    r"communications|surveys)\b",
    re.IGNORECASE,
)
_IN_MARK = re.compile(r"[,.]?\s*\bin:\s*|,\s+in\s+(?=[A-ZÄÖÜ])", re.IGNORECASE)


def classify_type(entry: str, style: str = STYLE_APA) -> tuple[str, str]:
    """(ref_type, Begründung) für einen Eintrag — Werte wie graph.state.RefType."""
    if style == STYLE_GERMAN:
        return _classify_german(entry)
    return _classify_apa(entry)


def _classify_apa(entry: str) -> tuple[str, str]:
    container = _apa_container(entry)
    has_doi = bool(_DOI.search(entry))
    # Reihenfolge: "In Proceedings of the 56th HICSS" ist ein Konferenzbeitrag,
    # kein unklares Sammelwerk — das Konferenzstichwort schlägt das "In".
    if _CONFERENCE_MARK.search(container):
        return "conference", "Konferenz-/Proceedings-Stichwort"
    if _EDITOR_MARK.search(container) or _APA_IN_MARK.match(container):
        return "unknown", "Beitrag in einem Sammelwerk ('In …' / Hrsg.)"
    if has_doi:
        # Ein DOI belegt eine registrierte Publikation. Ohne Band/Heft ist es
        # meist trotzdem ein Zeitschriftenbeitrag (Artikelnummer statt Seite).
        return "article", "DOI vorhanden"
    if _APA_VOLUME.search(container):
        return "article", "Band/Heft im Container"
    if _JOURNAL_WORD.search(container):
        return "article", "Zeitschriftenname im Container"
    if _URL.search(entry) or _ONLINE_MARK.search(entry):
        return "website", "URL ohne DOI"
    if container:
        return "book", "Container ohne Band, Heft und DOI (Verlag)"
    return "unknown", "kein Container erkennbar"


def _classify_german(entry: str) -> tuple[str, str]:
    if _URL.search(entry) or _ONLINE_MARK.search(entry):
        if not _DOI.search(entry):
            return "website", "URL / Zugriffsdatum / 'Auf den Seiten'"
    tail = _IN_MARK.split(entry, maxsplit=1)
    container = tail[1] if len(tail) > 1 else ""
    if container and _EDITOR_MARK.search(container):
        return "unknown", "Beitrag in einem Sammelwerk (Hrsg.)"
    if _CONFERENCE_MARK.search(container or entry):
        return "conference", "Konferenz-/Proceedings-Stichwort"
    if _JOURNAL_SIGNATURE.search(entry):
        return "article", "Container mit Band und Jahr"
    if container and _JOURNAL_WORD.search(container):
        return "article", "Zeitschriftenname im Container"
    if container:
        return "unknown", "Container ohne erkennbare Signatur"
    return "book", "kein Container ('in:'), Ort und Jahr am Ende"


def _apa_container(entry: str) -> str:
    """Alles hinter Titel und vor DOI/URL — der Container einer APA-Angabe."""
    year = _YEAR_IN_PARENS.search(entry)
    rest = entry[year.end():] if year else entry
    rest = _strip_links(rest)
    parts = _split_apa_segments(rest)
    return " ".join(parts[1:]).strip() if len(parts) > 1 else ""


def _strip_links(text: str) -> str:
    return _URL.sub("", text).strip(" ,.")


def _split_apa_segments(rest: str) -> list[str]:
    """"Titel. Container, 9(12), 993–1004." -> ["Titel", "Container, 9(12), …"].

    Getrennt wird am Satzzeichen vor einem Leerzeichen — aber nicht hinter
    einer Initiale oder einer gängigen Abkürzung, die im Titel stehen darf.
    Frage- und Ausrufezeichen zählen mit: Titel wie "What is a data
    ecosystem? In Proceedings Of The 19th…" enden ohne Punkt, und ohne diese
    Grenze wandert der ganze Konferenzband in den Titel.
    """
    parts = re.split(
        r"(?<!\b[A-ZÄÖÜ])(?<!\bvgl)(?<!\bNo)(?<!\bed)[.?!]\s+", rest.strip()
    )
    return [p.strip(" .,") for p in parts if p.strip(" .,")]


# --- 4. Felder ziehen --------------------------------------------------------

_PAGES_GERMAN = re.compile(
    r"(?:S\.|Seiten?|pp?\.)\s*(\d{1,4}\s*[-–—]\s*\d{1,4}|\d{1,4})", re.IGNORECASE
)
_PAGES_APA = re.compile(
    r"(?:(?:S\.|pp?\.)\s*)?(\d{1,4}\s*[–—-]\s*\d{1,4})(?=[.,)\s]|$)"
)
_ACCESS_DATE = re.compile(
    r"(?:Zugriff\s+am|abgerufen am|retrieved)\s*:?\s*([\d]{1,2}\.[\d]{1,2}\.[\d]{2,4})",
    re.IGNORECASE,
)
_SITE = re.compile(r"Auf den Seiten\s+(?:der|des|von)?:?\s*([^,]+)", re.IGNORECASE)
# Ort und Jahr am Ende einer deutschen Buchangabe: "Cham 2017",
# "Berlin, Heidelberg 2016", "Shelter Island 2018".
_PLACE_YEAR = re.compile(
    r",\s*(?:(?P<edition>\d{1,2})\.?,?\s+)?"
    r"(?P<place>[A-ZÄÖÜ][\wÄÖÜäöüß.\-]*(?:\s+[A-ZÄÖÜ][\wÄÖÜäöüß.\-]*){0,2}"
    r"(?:,\s*[A-ZÄÖÜ][\wÄÖÜäöüß.\-]+)?)"
    r"\s+(?P<year>(?:19|20)\d{2})\.?\s*$"
)
_CONF_PLACE_YEAR = re.compile(
    r",\s*(?P<place>[A-ZÄÖÜ][^,]{1,40}?)\s+(?P<year>(?:19|20)\d{2})\s*$"
)
# Auflage in APA: "(2nd ed.)", "(3. Aufl.)".
_APA_EDITION = re.compile(r"\((\d{1,2})(?:st|nd|rd|th|\.)?\s*(?:ed\.|Aufl\.)\)", re.IGNORECASE)
_INITIALS = re.compile(r"^(?:[A-ZÄÖÜ]\.?\s*)+$")
_ET_AL = re.compile(r"\bet\.?\s?al\.?|u\.\s?a\.", re.IGNORECASE)


@dataclass
class ParsedEntry:
    """Ein deterministisch zerlegter Verzeichniseintrag."""

    raw_text: str
    style: str = STYLE_APA
    ref_type: str = "unknown"
    type_reason: str = ""
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    title: str | None = None
    pages: str | None = None
    doi: str | None = None
    url: str | None = None
    journal: str | None = None       # Zeitschrift, Konferenzband oder Verlag
    volume: str | None = None
    publisher: str | None = None     # Verlagsort bzw. Seitenbetreiber
    details: dict = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    needs_llm: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def parse_entry(entry: str, style: str = STYLE_APA) -> ParsedEntry:
    """Einen Eintrag zerlegen. Wirft nie — was nicht erkannt wird, bleibt None
    und taucht in `missing` auf."""
    text = re.sub(r"\s{2,}", " ", clean_markdown(entry).strip())
    ref_type, reason = classify_type(text, style)
    parsed = ParsedEntry(
        raw_text=text, style=style, ref_type=ref_type, type_reason=reason
    )

    year_match = _YEAR_IN_PARENS.search(text)
    if year_match:
        value = _YEAR_VALUE.search(year_match.group(1))
        parsed.year = int(value.group(0)) if value else None
        # "(o.J.)" / "(n.d.)" ist eine Angabe, keine Lücke: das Jahr fehlt in
        # der Quelle selbst und muss nicht vom LLM nachgetragen werden.
        if parsed.year is None:
            parsed.details["year_note"] = year_match.group(1).strip()
        parsed.authors = _parse_authors(text[: year_match.start()])
        rest = text[year_match.end():].lstrip(" ,.")
    else:
        rest = text

    doi = _DOI.search(text)
    if doi:
        parsed.doi = doi.group(0).rstrip(".,;")
    url = _URL.search(text)
    # Ein doi.org-Link ist die DOI-Notation, keine Online-Quelle: als `url`
    # würde er später den URL-Workflow auslösen statt den DOI-Workflow.
    if url and "doi.org" not in url.group(0):
        parsed.url = url.group(0).rstrip(".,;")

    if style == STYLE_APA:
        _parse_apa(parsed, rest)
    elif ref_type == "website":
        _parse_german_online(parsed, rest)
    elif ref_type == "book":
        _parse_german_book(parsed, rest)
    else:
        _parse_german_container(parsed, rest, ref_type)

    _flag_gaps(parsed)
    return parsed


def _parse_authors(segment: str) -> list[str]:
    """"Abedjan, Z., Golab, L., Naumann, F." -> ["Abedjan, Z.", …].

    Nachname und Initialen stehen in beiden Stilen als eigene, durch Komma
    getrennte Stücke; zusammengesetzt wird paarweise. Stücke ohne Initialen
    (Körperschaften wie "DAMA International") bleiben als Ganzes stehen.
    """
    segment = segment.strip().rstrip(",; ")
    if not segment:
        return []
    segment = _ET_AL.sub("et al.", segment)
    # "&", "und" und "and" verbinden die letzten beiden Namen wie ein Komma.
    # Ohne "and" bleibt in "…, Möller, F., and Otto, B." ein Autor namens
    # "and Otto" stehen, der in keinem Nachweis auftaucht.
    segment = re.sub(r"\s+(?:&|und|and)\s+", ", ", segment, flags=re.IGNORECASE)
    parts = [p.strip() for p in re.split(r"[;,]", segment) if p.strip()]
    authors: list[str] = []
    for part in parts:
        if _INITIALS.match(part) and authors:
            authors[-1] = f"{authors[-1]}, {part}"
        elif part.lower().startswith("et al"):
            authors.append("et al.")
        else:
            authors.append(part)
    return authors


# --- APA ---------------------------------------------------------------------

def _split_title_and_container(segments: list[str]) -> tuple[list[str], str]:
    """Aus den Punkt-getrennten Stücken Titel und Container bestimmen.

    Normalfall "Titel. Container, 24(3), 265–278" ist zweiteilig. Titel dürfen
    aber selbst aus zwei Sätzen bestehen ("'The problem-centred expert
    interview'. Combining qualitative interviewing approaches …") — dann wäre
    das zweite Stück fälschlich der Zeitschriftenname. Trägt das *letzte* Stück
    die Container-Signatur (Band, Seiten oder ein Zeitschriftenwort), gilt es
    als Container und alles davor als Titel.
    """
    if len(segments) < 2:
        return segments, ""
    last = segments[-1]
    if (
        len(segments) > 2
        and (_APA_VOLUME.search(last) or _PAGES_APA.search(last) or _JOURNAL_WORD.search(last))
    ):
        return segments[:-1], last
    return segments[:1], " ".join(segments[1:]).strip(" .,")


def _parse_apa(parsed: ParsedEntry, rest: str) -> None:
    """"Titel. Container, Band(Heft), Seiten. https://doi.org/…"."""
    body = _strip_links(rest)
    edition = _APA_EDITION.search(body)
    if edition:
        parsed.details["edition"] = edition.group(1)
        body = body[: edition.start()] + body[edition.end():]

    segments = _split_apa_segments(body)
    if not segments:
        return
    title_parts, container = _split_title_and_container(segments)
    parsed.title = _clean_title(". ".join(title_parts))
    if not container:
        return

    pages = _PAGES_APA.search(container)
    if pages:
        parsed.pages = pages.group(1).replace(" ", "")
        container = (container[: pages.start()] + container[pages.end():]).strip(" ,.")

    volume = _APA_VOLUME.search(container)
    if volume:
        parsed.volume = volume.group(1)
        if volume.group("issue"):
            parsed.details["issue"] = volume.group("issue")
        container = container[: volume.start()].strip(" ,.")

    if parsed.ref_type == "book":
        # Ohne Band, Heft und DOI ist der Container der Verlag, nicht die
        # Zeitschrift — APA nennt bei Büchern den Verlag, nicht den Ort.
        parsed.publisher = container or None
    else:
        parsed.journal = container or None


# --- Deutscher "in:"-Stil ----------------------------------------------------

def _parse_german_online(parsed: ParsedEntry, rest: str) -> None:
    site = _SITE.search(rest)
    if site:
        parsed.publisher = site.group(1).strip().rstrip(":,. ")
    access = _ACCESS_DATE.search(rest)
    if access:
        parsed.details["access_date"] = access.group(1)
    url = _URL.search(rest)
    cut = min((m.start() for m in (site, url, access) if m), default=len(rest))
    parsed.title = _clean_title(rest[:cut])


def _parse_german_book(parsed: ParsedEntry, rest: str) -> None:
    match = _PLACE_YEAR.search(rest)
    if not match:
        parsed.title = _clean_title(rest)
        return
    parsed.publisher = match.group("place").strip()
    if match.group("edition"):
        parsed.details["edition"] = match.group("edition")
    parsed.details["publication_year"] = int(match.group("year"))
    head = rest[: match.start()].rstrip(" ,.")
    # Eine allein stehende Zahl vor dem Ort ist die Auflage, kein Titelteil.
    edition_tail = re.search(r",\s*(\d{1,2})\.?$", head)
    if edition_tail and "edition" not in parsed.details:
        parsed.details["edition"] = edition_tail.group(1)
        head = head[: edition_tail.start()]
    parsed.title = _clean_title(head)


def _parse_german_container(parsed: ParsedEntry, rest: str, ref_type: str) -> None:
    """Journal-, Konferenz- und unklare Einträge: alles mit "in: …"."""
    parts = _IN_MARK.split(rest, maxsplit=1)
    parsed.title = _clean_title(parts[0])
    if len(parts) == 1:
        return
    container = parts[1].strip()

    pages = _PAGES_GERMAN.search(container)
    if pages:
        parsed.pages = pages.group(1).replace(" ", "")
        container = container[: pages.start()].rstrip(" ,.")

    if ref_type == "conference":
        place = _CONF_PLACE_YEAR.search(container)
        if place:
            parsed.details["location"] = place.group("place").strip()
            parsed.details["conference_year"] = int(place.group("year"))
            container = container[: place.start()].rstrip(" ,.")
        parsed.journal = container.strip().rstrip(",.")
        return

    # Zeitschrift: hinter dem Namen stehen Band, Jahr und Heft als eigene
    # Zahlengruppen — von hinten gelesen, weil der Name selbst Kommata
    # enthalten kann.
    numbers = list(re.finditer(r",\s*(\d{1,4})\b", container))
    name_end = numbers[0].start() if numbers else len(container)
    parsed.journal = container[:name_end].strip().rstrip(",.")
    values = [n.group(1) for n in numbers]
    if values:
        parsed.volume = values[0]
    for value in values[1:]:
        if re.fullmatch(r"(?:19|20)\d{2}", value):
            parsed.details.setdefault("container_year", int(value))
        else:
            parsed.details.setdefault("issue", value)


def _clean_title(text: str) -> str | None:
    title = text.strip().strip('"“”„').strip(" ,.;:")
    return title or None


# Pflichtfelder je Typ. Bei APA belegt der DOI die Quelle, deshalb genügt dort
# entweder Zeitschriftenname oder DOI.
_REQUIRED = {
    "article": ("authors", "year", "title", "journal"),
    "conference": ("authors", "year", "title", "journal"),
    "book": ("authors", "year", "title", "publisher"),
    "website": ("authors", "year", "title", "url"),
    "unknown": ("authors", "year", "title"),
}


def _flag_gaps(parsed: ParsedEntry) -> None:
    for name in _REQUIRED[parsed.ref_type]:
        if name == "year" and parsed.details.get("year_note"):
            continue
        if name == "journal" and parsed.doi:
            continue  # DOI identifiziert die Quelle eindeutig
        if not getattr(parsed, name):
            parsed.missing.append(name)
    # APA nennt bei Online-Quellen den Betreiber; steht da nichts ausser einer
    # URL, ist der Typ nicht entschieden — ein Buchscan, ein Bericht und eine
    # Webseite sehen dann gleich aus (z. B. "Yin, R. K. (2017). Case Study
    # Research and Applications. http://cds.cern.ch/…" ist ein Buch).
    if (
        parsed.style == STYLE_APA
        and parsed.ref_type == "website"
        and not (parsed.journal or parsed.publisher)
        and "access_date" not in parsed.details
    ):
        parsed.missing.append("container")
    parsed.needs_llm = bool(parsed.missing) or parsed.ref_type == "unknown"


# --- Zusammenbau -------------------------------------------------------------


def parse_bibliography(markdown: str, style: str | None = None) -> list[ParsedEntry]:
    """Das bereinigte Literaturverzeichnis in geparste Einträge überführen.

    `style` überschreibt die Stilerkennung (STYLE_APA / STYLE_GERMAN).
    """
    raw_entries = split_entries(markdown)
    chosen = style or detect_style(raw_entries)
    entries = [parse_entry(e, chosen) for e in raw_entries]
    open_count = sum(1 for e in entries if e.needs_llm)
    log.info(
        "%d Einträge deterministisch zerlegt (%s), %d brauchen das LLM",
        len(entries), chosen, open_count,
    )
    return entries
