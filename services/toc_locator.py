"""Stufe 2 des Einlese-Workflows: Literaturverzeichnis über das
Inhaltsverzeichnis lokalisieren.

Ablauf (auf dem Markdown aus services.document_intake):

    1. Inhaltsverzeichnis-Zeilen finden — pymupdf4llm rendert das
       Inhaltsverzeichnis als Markdown-Tabelle, jede Zeile in der Form
       "|Titel ...................... Seite|".
    2. Den Eintrag für das Literaturverzeichnis suchen (Synonyme DE + EN,
       siehe BIBLIOGRAPHY_SYNONYMS).
    3. Seitenzahl des Eintrags und die des nächsten Gliederungspunkts lesen;
       die Differenz ergibt "von Seite / bis Seite".
    4. Die gedruckten Seitenzahlen auf PDF-Seitenindizes abbilden (die
       gedruckte Zahl steht in Kopf- oder Fusszeile der Seite).

Zur Nummerierung: Abschlussarbeiten nummerieren Vorspann und Anhang oft
römisch und nur den Fliesstext arabisch — in der Beispielarbeit kommen alle
drei Serien vor (II…VIII, "- 1 -"…, xi…cxxii). Seitenzahlen werden deshalb
zuerst als römisch gelesen und nur dann als arabisch, wenn sie nicht römisch
sind; die "bis"-Seite wird nur aus einem Folgeeintrag *derselben* Serie
bestimmt, sonst gilt das Dokumentende.

Nur für den PDF-Zweig: eine .docx trägt ihre Seitenzahlen in Word-Feldern,
die im extrahierten Text gar nicht auftauchen.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass

log = logging.getLogger("referenzpruefer.toc")


class TocLookupError(Exception):
    """Inhaltsverzeichnis oder Literaturverzeichnis-Eintrag nicht auffindbar."""


# Überschriften-Synonyme für das Literaturverzeichnis, deutsch und englisch.
# Reine Wortlisten — der Abgleich in _is_bibliography_title normalisiert
# vorher (Nummernpräfix, Umlaute, Bindestriche, Gross-/Kleinschreibung).
BIBLIOGRAPHY_SYNONYMS_DE = (
    "literaturverzeichnis",
    "literatur- und quellenverzeichnis",
    "quellen- und literaturverzeichnis",
    "quellenverzeichnis",
    "literaturliste",
    "literaturangaben",
    "quellenangaben",
    "verwendete literatur",
    "verwendete quellen",
    "zitierte literatur",
    "literatur",
    "quellen",
    "bibliographie",
    "bibliografie",
    "schrifttum",
    "referenzen",
)

BIBLIOGRAPHY_SYNONYMS_EN = (
    "references",
    "reference",
    "reference list",
    "list of references",
    "bibliography",
    "works cited",
    "literature cited",
    "cited literature",
    "literature",
    "sources",
)

BIBLIOGRAPHY_SYNONYMS = BIBLIOGRAPHY_SYNONYMS_DE + BIBLIOGRAPHY_SYNONYMS_EN


# Eine Inhaltsverzeichniszeile: Titel, Punktfüllung, Seitenzahl. Die
# Punktfüllung (>= 3 Punkte) ist das verlässliche Erkennungsmerkmal — ohne
# sie würde jede Fliesstextzeile mit abschliessender Zahl mitgezählt.
_TOC_LINE = re.compile(r"^(?P<title>.*?\S)\s*\.{3,}\s*(?P<page>\S.*?)$")

# Nummernpräfix eines Gliederungspunkts: "10.", "3.2.1", "A.", "Kapitel 4".
_NUMBER_PREFIX = re.compile(
    r"^(?:kapitel\s+|chapter\s+|anhang\s+|appendix\s+)?"
    r"(?:\d+(?:\.\d+)*\.?|[a-z]\.)\s+",
    re.IGNORECASE,
)

# Seitenzahl-Token: "- 81 -" (Bindestrich-Deko), "81", "cix", "VIII".
_PAGE_TOKEN = re.compile(r"^[\s\-–—]*(?P<page>[0-9]+|[ivxlcdmIVXLCDM]+)[\s\-–—.]*$")

_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
_ROMAN_CANONICAL = re.compile(
    r"^m{0,4}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})$"
)

# Nummerierungsserien: eine "bis"-Seite darf nur aus einem Folgeeintrag
# derselben Serie kommen (siehe Modul-Docstring).
STYLE_ROMAN_UPPER = "roman-upper"
STYLE_ROMAN_LOWER = "roman-lower"
STYLE_ARABIC = "arabic"


@dataclass(frozen=True)
class TocEntry:
    """Ein Gliederungspunkt aus dem Inhaltsverzeichnis."""

    title: str          # "10. Literaturverzeichnis"
    page_label: str     # "cix" — genau so, wie es im Verzeichnis steht
    page_number: int    # 109 — der numerische Wert
    style: str          # STYLE_ROMAN_LOWER
    line_index: int     # Zeilennummer im Markdown, für Diagnose


@dataclass(frozen=True)
class BibliographyRange:
    """Ergebnis der Lokalisierung: Seitenbereich des Literaturverzeichnisses."""

    entry: TocEntry             # der gefundene Verzeichnis-Eintrag
    next_entry: TocEntry | None  # der Folgeeintrag, der das Ende bestimmt
    start_page: int             # gedruckte Seitenzahl, numerisch
    end_page: int | None        # None = bis Dokumentende
    start_label: str
    end_label: str | None


# --- 1./2. Inhaltsverzeichnis parsen -----------------------------------------


def parse_toc_entries(markdown: str) -> list[TocEntry]:
    """Alle Inhaltsverzeichniszeilen des Markdowns als TocEntry.

    Arbeitet zeilenweise über das ganze Dokument statt erst den
    Inhaltsverzeichnis-Block abzugrenzen: die Punktfüllung kommt praktisch
    nur im Inhalts-, Abbildungs- und Tabellenverzeichnis vor, und ein paar
    Einträge zu viel schaden nicht — gesucht wird ohnehin ein bestimmter.
    """
    entries: list[TocEntry] = []
    for i, raw in enumerate(markdown.splitlines()):
        line = _strip_table_markup(raw)
        if not line:
            continue
        match = _TOC_LINE.match(line)
        if not match:
            continue
        parsed = _parse_page_token(match.group("page"))
        if parsed is None:
            continue
        number, style, label = parsed
        title = match.group("title").strip()
        if not title:
            continue
        entries.append(
            TocEntry(
                title=title,
                page_label=label,
                page_number=number,
                style=style,
                line_index=i,
            )
        )
    return entries


def find_bibliography_entry(entries: list[TocEntry]) -> TocEntry | None:
    """Den Literaturverzeichnis-Eintrag suchen — den letzten passenden.

    Bewusst der letzte: ein Anhang kann ein eigenes kleines Quellenverzeichnis
    führen, und das Hauptverzeichnis steht in aller Regel am Ende der
    Gliederung. Kandidaten mit exaktem Synonymtreffer schlagen dabei alles
    andere, weshalb hier nur exakt (nach Normalisierung) verglichen wird.
    """
    hits = [e for e in entries if _is_bibliography_title(e.title)]
    if not hits:
        return None
    return hits[-1]


def _is_bibliography_title(title: str) -> bool:
    return _normalize_title(title) in BIBLIOGRAPHY_SYNONYMS


def _normalize_title(title: str) -> str:
    """Titel auf die reine Bezeichnung normalisieren: Nummernpräfix weg,
    Umlaute/ß gefaltet, Binde-/Gedankenstriche und Mehrfach-Leerzeichen
    vereinheitlicht, klein geschrieben."""
    text = title.strip().strip(":").strip()
    text = _NUMBER_PREFIX.sub("", text)
    text = text.replace("ß", "ss")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[–—]", "-", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().strip(":").strip().lower()


def _strip_table_markup(raw: str) -> str:
    """Markdown-Tabellenzeile auf ihren Inhalt reduzieren; Trennzeilen
    ("|---|") und Leerzeilen ergeben ""."""
    line = raw.strip()
    if not line:
        return ""
    if set(line) <= set("|:- \t"):
        return ""
    if line.startswith("|") or line.endswith("|"):
        line = line.strip("|")
        # Zellgrenzen sind hier Spaltenwechsel (Titel | Seite), kein Inhalt.
        line = line.replace("|", " ")
    return re.sub(r"\s{2,}", " ", line).strip()


def _parse_page_token(token: str) -> tuple[int, str, str] | None:
    """"- 81 -" / "cix" / "VIII" -> (Wert, Serie, Label) oder None."""
    match = _PAGE_TOKEN.match(token.strip())
    if not match:
        return None
    label = match.group("page")
    # Römisch zuerst: nur wenn das fehlschlägt, arabisch (siehe Docstring).
    value = roman_to_int(label)
    if value is not None:
        style = STYLE_ROMAN_UPPER if label.isupper() else STYLE_ROMAN_LOWER
        return value, style, label
    if label.isdigit():
        return int(label), STYLE_ARABIC, label
    return None


def roman_to_int(text: str) -> int | None:
    """Römische Zahl -> Wert, oder None wenn keine (kanonische) römische Zahl.

    Kanonisch geprüft, damit weder "MIX" noch "DIV" als Seitenzahl
    durchrutschen, wenn sie in Wahrheit ein Wort sind. Gemischte
    Gross-/Kleinschreibung wird abgelehnt — echte Seitenzahlen sind einheitlich.
    """
    if not text or not (text.isupper() or text.islower()):
        return None
    lowered = text.lower()
    if not set(lowered) <= set(_ROMAN_VALUES):
        return None
    if not _ROMAN_CANONICAL.fullmatch(lowered):
        return None
    total = 0
    previous = 0
    for char in reversed(lowered):
        value = _ROMAN_VALUES[char]
        total += -value if value < previous else value
        previous = max(previous, value)
    return total


def int_to_roman(value: int, *, upper: bool = False) -> str:
    """Wert -> römische Zahl. Nur für die Anzeige der berechneten "bis"-Seite."""
    if value <= 0:
        raise ValueError("Römische Zahlen beginnen bei 1.")
    pairs = (
        (1000, "m"), (900, "cm"), (500, "d"), (400, "cd"),
        (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
        (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"),
    )
    out = []
    for number, numeral in pairs:
        while value >= number:
            out.append(numeral)
            value -= number
    text = "".join(out)
    return text.upper() if upper else text


# --- 3. Seitenbereich bestimmen ----------------------------------------------


def bibliography_page_range(entries: list[TocEntry]) -> BibliographyRange:
    """Von-/Bis-Seite des Literaturverzeichnisses aus dem Inhaltsverzeichnis.

    Ende = Seite des nächsten Gliederungspunkts minus 1. Der Folgeeintrag muss
    zur selben Nummerierungsserie gehören und darf nicht auf derselben Seite
    beginnen (Unterpunkte tun das); gibt es keinen, läuft der Bereich bis zum
    Dokumentende (end_page = None).
    """
    entry = find_bibliography_entry(entries)
    if entry is None:
        raise TocLookupError(
            "Kein Eintrag für ein Literaturverzeichnis im Inhaltsverzeichnis "
            "gefunden."
        )
    position = entries.index(entry)
    next_entry = None
    for candidate in entries[position + 1:]:
        if candidate.style != entry.style:
            continue
        if candidate.page_number > entry.page_number:
            next_entry = candidate
            break

    end_page = next_entry.page_number - 1 if next_entry else None
    upper = entry.style == STYLE_ROMAN_UPPER
    if end_page is None:
        end_label = None
    elif entry.style == STYLE_ARABIC:
        end_label = str(end_page)
    else:
        end_label = int_to_roman(end_page, upper=upper)

    log.info(
        "Literaturverzeichnis laut Inhaltsverzeichnis: %r, Seite %s bis %s",
        entry.title, entry.page_label, end_label or "Dokumentende",
    )
    return BibliographyRange(
        entry=entry,
        next_entry=next_entry,
        start_page=entry.page_number,
        end_page=end_page,
        start_label=entry.page_label,
        end_label=end_label,
    )


# --- 4. Gedruckte Seitenzahl -> PDF-Seitenindex ------------------------------


def find_printed_page(doc, label: str, style: str, *, start_at: int = 0) -> int | None:
    """Index (0-basiert) der PDF-Seite, deren Kopf-/Fusszeile `label` trägt.

    Gesucht wird nur in den je vier ersten und letzten nichtleeren Zeilen einer
    Seite und nur als allein stehendes Token — im Fliesstext steht "xi" sonst
    schnell mitten in einer Zeile. Die Serie muss passen, damit die römische
    Vorspann-Zählung (II) nicht mit der Anhang-Zählung (ii) kollidiert.
    """
    want = label.strip()
    for index in range(start_at, doc.page_count):
        lines = [ln.strip() for ln in doc[index].get_text("text").splitlines()]
        lines = [ln for ln in lines if ln]
        for candidate in lines[:4] + lines[-4:]:
            parsed = _parse_page_token(candidate)
            if parsed is None:
                continue
            _, candidate_style, candidate_label = parsed
            if candidate_style != style:
                continue
            if candidate_label == want:
                return index
    return None


def locate_pdf_page_range(doc, page_range: BibliographyRange) -> tuple[int, int]:
    """Den gedruckten Seitenbereich auf PDF-Seitenindizes abbilden.

    Das Ende wird über den *Folgeeintrag* bestimmt (dessen Seite minus eine
    PDF-Seite), nicht über die berechnete "bis"-Beschriftung: die letzte Seite
    des Verzeichnisses trägt ihre Nummer zwar, aber ein Suchfehler dort würde
    den Bereich stumm abschneiden — die Startseite des Folgekapitels ist der
    robustere Anker. Ohne Folgeeintrag reicht der Bereich bis zur letzten Seite.
    """
    start = find_printed_page(doc, page_range.start_label, page_range.entry.style)
    if start is None:
        raise TocLookupError(
            f"Die gedruckte Seite {page_range.start_label!r} wurde im PDF nicht "
            "gefunden — Kopf-/Fusszeile ohne Seitenzahl?"
        )
    end = doc.page_count - 1
    if page_range.next_entry is not None:
        following = find_printed_page(
            doc,
            page_range.next_entry.page_label,
            page_range.next_entry.style,
            start_at=start + 1,
        )
        if following is not None and following - 1 >= start:
            end = following - 1
        else:
            log.warning(
                "Folgeeintrag %r (Seite %s) im PDF nicht gefunden — "
                "Literaturverzeichnis läuft bis Dokumentende.",
                page_range.next_entry.title, page_range.next_entry.page_label,
            )
    return start, end


# --- Seitenmöbel entfernen (Kopfzeile + Seitenzahl) --------------------------

# Wie viele nichtleere Zeilen an Seitenanfang und -ende überhaupt als
# Kopf-/Fusszeilenblock in Frage kommen. Zwei decken den üblichen Fall
# "Kapitelname + Seitenzahl" ab; mehr wäre gefährlich, weil eine Seite auch
# mit zwei gleich lautenden Kurzangaben beginnen könnte.
_FURNITURE_SCAN_LINES = 2

# Ab so vielen Seiten gilt eine identische Rand-Zeile als laufende Kopfzeile,
# und nur bis zu dieser Länge: eine Literaturangabe, die zufällig zweimal
# gleich lautet, ist länger als jede Kopfzeile.
_RUNNING_HEADER_MIN_REPEATS = 2
_RUNNING_HEADER_MAX_LEN = 80

# Beginn eines neuen Verzeichniseintrags: Nummerierung ("[12]", "3.") oder
# "Nachname, I." — die Initiale mit Punkt ist entscheidend, sonst gilt auch
# "GmbH, https://…" als Eintragsanfang.
_ENTRY_START = re.compile(
    r"^(?:[\[(]?\d{1,3}[\])\.]\s+|[A-ZÄÖÜ][^\s,]{1,30},\s*[A-ZÄÖÜ]\.)"
)

# Jahresangabe in Klammern — das zweite, unabhängige Merkmal eines neuen
# Eintrags, für Körperschaften ("Statistisches Bundesamt (2021)") und
# Autorenreihen, die die Initialen-Regel nicht treffen.
_ENTRY_YEAR = re.compile(r"\((?:\d{4}[a-z]?|o\.\s?J\.|n\.\s?d\.)\)", re.IGNORECASE)

# Nur der Zeilenanfang wird auf die Jahresangabe geprüft: mitten in einer
# Fortsetzung steht die Jahreszahl der Quelle oft ebenfalls in Klammern.
_ENTRY_YEAR_SCAN_CHARS = 120


def strip_page_furniture(pages: list[str], chapter_title: str = "") -> str:
    """Kopfzeilen und Seitenzahlen aus den Seiten-Markdowns entfernen.

    Gearbeitet wird seitenweise, weil die Seitengrenze die einzige verlässliche
    Information darüber ist, wo eine Kopf-/Fusszeile stehen kann: entfernt wird
    nur in den äussersten `_FURNITURE_SCAN_LINES` Zeilen jeder Seite, und auch
    dort nur, was allein stehende Seitenzahl ist oder sich als Zeile auf
    mehreren Seiten wiederholt. Eine über den Seitenumbruch laufende
    Literaturangabe bleibt damit unangetastet.

    Die echte Abschnittsüberschrift (`# 10. Literaturverzeichnis`) bleibt
    stehen: sie trägt ihre Markdown-Auszeichnung und ist deshalb nicht
    zeichengleich mit der laufenden Kopfzeile, die pymupdf4llm als schlichten
    Text ausgibt.
    """
    zones = [_furniture_zone(page) for page in pages]
    counts: dict[str, int] = {}
    for zone in zones:
        for line in set(zone):
            counts[line] = counts.get(line, 0) + 1
    repeated = {
        line
        for line, n in counts.items()
        if n >= _RUNNING_HEADER_MIN_REPEATS and len(line) <= _RUNNING_HEADER_MAX_LEN
    }
    title = _normalize_title(chapter_title) if chapter_title else ""

    cleaned = [_strip_one_page(page, repeated, title) for page in pages]
    body = _join_pages([page for page in cleaned if page.strip()])
    return re.sub(r"\n{3,}", "\n\n", body).strip() + "\n"


def _join_pages(pages: list[str]) -> str:
    """Seiten aneinanderhängen und dabei über den Seitenumbruch laufende
    Einträge wieder zusammenfügen.

    Nach dem Entfernen von Kopfzeile und Seitenzahl bleibt zwischen den beiden
    Hälften einer umbrochenen Quellenangabe eine Absatzgrenze stehen. Beginnt
    die erste Zeile der Folgeseite nicht wie ein neuer Eintrag, gehört sie an
    die letzte Zeile der Vorseite. Die Prüfung sitzt bewusst auf der
    Fortsetzungsseite: ein Eintragsanfang ist an "Nachname, I." oder der
    Jahresklammer sicher zu erkennen, ein Eintragsende dagegen nicht — APA-nahe
    Angaben enden mal mit Punkt, mal mit einer Seitenzahl.
    """
    out = ""
    stitched = 0
    for page in pages:
        if not out:
            out = page
            continue
        first = next((ln for ln in page.splitlines() if ln.strip()), "")
        if starts_new_entry(first):
            out += "\n\n" + page
        else:
            out = out.rstrip() + " " + page.lstrip()
            stitched += 1
    if stitched:
        log.info("%d über den Seitenumbruch laufende Einträge zusammengefügt", stitched)
    return out


def starts_new_entry(line: str) -> bool:
    """Sieht diese Zeile nach dem Beginn eines Verzeichniseintrags aus?

    Überschriften (und Leerzeilen) zählen als Anfang: an sie wird nie
    angehängt.
    """
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return True
    if _ENTRY_START.match(stripped):
        return True
    return bool(_ENTRY_YEAR.search(stripped[:_ENTRY_YEAR_SCAN_CHARS]))


def _furniture_zone(page: str) -> list[str]:
    """Die nichtleeren Rand-Zeilen einer Seite — nur dort wird gesucht."""
    lines = [ln.strip() for ln in page.splitlines() if ln.strip()]
    if len(lines) <= 2 * _FURNITURE_SCAN_LINES:
        return lines
    return lines[:_FURNITURE_SCAN_LINES] + lines[-_FURNITURE_SCAN_LINES:]


def _is_furniture(line: str, repeated: set[str], title: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True  # Leerzeile: beim Abtragen des Randes einfach überspringen
    # pymupdf4llm hebt eine gross gesetzte Seitenzahl gelegentlich als
    # Überschrift hervor ("# cix") — eine Zeile, die nur aus einer Seitenzahl
    # besteht, ist auch mit Auszeichnung eine Seitenzahl.
    bare = re.sub(r"^#{1,6}\s*", "", stripped).strip("*_ ")
    if _parse_page_token(bare) is not None:
        return True
    if stripped in repeated:
        return True
    # Einseitige Verzeichnisse haben keine Wiederholung, an der sich die
    # Kopfzeile erkennen liesse — dort greift der Titel aus dem
    # Inhaltsverzeichnis. Nur ohne Markdown-Auszeichnung, damit die echte
    # Überschrift stehen bleibt.
    return bool(title) and not stripped.startswith("#") and (
        _normalize_title(stripped) == title
    )


def _strip_one_page(page: str, repeated: set[str], title: str) -> str:
    lines = page.splitlines()
    start, seen = 0, 0
    while start < len(lines) and seen < _FURNITURE_SCAN_LINES:
        if not _is_furniture(lines[start], repeated, title):
            break
        if lines[start].strip():
            seen += 1
        start += 1

    end, seen = len(lines), 0
    while end > start and seen < _FURNITURE_SCAN_LINES:
        if not _is_furniture(lines[end - 1], repeated, title):
            break
        if lines[end - 1].strip():
            seen += 1
        end -= 1

    return "\n".join(lines[start:end]).strip()


# --- Zusammenbau -------------------------------------------------------------


@dataclass(frozen=True)
class BibliographyExtract:
    """Das ausgeschnittene Literaturverzeichnis samt Herkunftsangaben."""

    markdown: str
    page_range: BibliographyRange
    pdf_start: int  # 0-basierter PDF-Seitenindex
    pdf_end: int    # 0-basiert, inklusive

    @property
    def page_count(self) -> int:
        return self.pdf_end - self.pdf_start + 1


def extract_bibliography_markdown(
    pdf_path: str, markdown: str, *, clean: bool = True
) -> BibliographyExtract:
    """Den kompletten Schritt 2 ausführen: Inhaltsverzeichnis lesen,
    Literaturverzeichnis lokalisieren, dessen Seiten als Markdown rendern.

    clean=True entfernt anschliessend laufende Kopfzeilen und Seitenzahlen
    (siehe strip_page_furniture); clean=False liefert die Seiten roh.
    """
    try:
        import pymupdf4llm
        import fitz
    except ImportError as e:  # pragma: no cover - Import-Guard
        raise TocLookupError(
            "PDF-Markdown-Unterstützung fehlt: pymupdf4llm/PyMuPDF ist nicht "
            "installiert (pip install -r requirements.txt)."
        ) from e

    entries = parse_toc_entries(markdown)
    if not entries:
        raise TocLookupError(
            "Kein Inhaltsverzeichnis gefunden (keine Zeilen mit Punktführung "
            "und Seitenzahl)."
        )
    page_range = bibliography_page_range(entries)

    doc = fitz.open(pdf_path)
    try:
        start, end = locate_pdf_page_range(doc, page_range)
        # page_chunks: eine Zeichenkette pro Seite. Die Seitengrenze ist genau
        # die Information, die das Entfernen von Kopfzeile und Seitenzahl
        # braucht — sie geht im zusammenhängenden Markdown verloren.
        chunks = pymupdf4llm.to_markdown(
            doc,
            pages=list(range(start, end + 1)),
            page_chunks=True,
            show_progress=False,
        )
    finally:
        doc.close()

    # Gleiche Behandlung wie im Einlese-Pfad: Inline-HTML raus, sonst steht
    # ein <mark> mitten in einem Zeitschriftennamen.
    from services.pdf_parser_md import strip_inline_html

    pages = [strip_inline_html(chunk.get("text", "")) for chunk in chunks]
    if clean:
        section = strip_page_furniture(pages, page_range.entry.title)
    else:
        section = "\n\n".join(pages)

    return BibliographyExtract(
        markdown=section, page_range=page_range, pdf_start=start, pdf_end=end
    )
