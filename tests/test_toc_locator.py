"""Tests für Stufe 2: Literaturverzeichnis über das Inhaltsverzeichnis finden."""
from __future__ import annotations

import pytest

from services.toc_locator import (
    STYLE_ARABIC,
    STYLE_ROMAN_LOWER,
    STYLE_ROMAN_UPPER,
    TocLookupError,
    bibliography_page_range,
    extract_bibliography_markdown,
    find_bibliography_entry,
    int_to_roman,
    parse_toc_entries,
    roman_to_int,
    starts_new_entry,
    strip_page_furniture,
)


# --- Seitenzahl-Parsing ------------------------------------------------------

@pytest.mark.parametrize(
    "text,expected",
    [("i", 1), ("iv", 4), ("cix", 109), ("cxxii", 122), ("VIII", 8), ("MCMXCIV", 1994)],
)
def test_roman_to_int(text, expected):
    assert roman_to_int(text) == expected


@pytest.mark.parametrize("text", ["", "12", "iiii", "vx", "Cix", "abc", "-"])
def test_roman_to_int_rejects_non_roman(text):
    assert roman_to_int(text) is None


def test_int_to_roman_roundtrip():
    for value in (1, 4, 9, 40, 109, 122, 1994):
        assert roman_to_int(int_to_roman(value)) == value
        assert roman_to_int(int_to_roman(value, upper=True)) == value


# --- Inhaltsverzeichnis parsen ----------------------------------------------

TOC_MARKDOWN = """\
### Gliederung

|Abkürzungsverzeichnis ............................. VIII|
|---|
|1 Einleitung ...................................... - 1 -|
|1.1 Problemstellung ............................... - 2 -|
|12. Anhang ........................................ xi|
|12.5 Suchstrings .................................. cvi|
|10. Literaturverzeichnis .......................... cix|
|14. Eigenständigkeitserklärung .................... cxxii|

Fließtext ohne Punktführung 42
"""


def test_parse_toc_entries_reads_all_numbering_styles():
    entries = parse_toc_entries(TOC_MARKDOWN)
    by_title = {e.title: e for e in entries}
    assert by_title["Abkürzungsverzeichnis"].page_number == 8
    assert by_title["Abkürzungsverzeichnis"].style == STYLE_ROMAN_UPPER
    assert by_title["1 Einleitung"].page_number == 1
    assert by_title["1 Einleitung"].style == STYLE_ARABIC
    assert by_title["10. Literaturverzeichnis"].page_number == 109
    assert by_title["10. Literaturverzeichnis"].style == STYLE_ROMAN_LOWER


def test_parse_toc_entries_ignores_prose_and_table_rules():
    entries = parse_toc_entries(TOC_MARKDOWN)
    assert all("Fließtext" not in e.title for e in entries)
    assert all(e.title.strip("|-: ") for e in entries)


def test_find_bibliography_entry_strips_number_prefix():
    entry = find_bibliography_entry(parse_toc_entries(TOC_MARKDOWN))
    assert entry.title == "10. Literaturverzeichnis"


@pytest.mark.parametrize(
    "title",
    [
        "10. Literaturverzeichnis",
        "Quellenverzeichnis",
        "6 Literatur",
        "Bibliografie",
        "Literatur- und Quellenverzeichnis",
        "7. References",
        "Bibliography",
        "Works Cited",
        "List of References",
    ],
)
def test_synonyms_are_recognised(title):
    md = f"|{title} ........................ cix|\n"
    assert find_bibliography_entry(parse_toc_entries(md)) is not None


@pytest.mark.parametrize(
    "title",
    ["Diskussion der Literatur", "Anhang", "Abbildungsverzeichnis"],
)
def test_unrelated_headings_are_not_matched(title):
    md = f"|{title} ........................ cix|\n"
    assert find_bibliography_entry(parse_toc_entries(md)) is None


# --- Seitenbereich -----------------------------------------------------------

def test_page_range_from_next_entry():
    result = bibliography_page_range(parse_toc_entries(TOC_MARKDOWN))
    assert (result.start_label, result.end_label) == ("cix", "cxxi")
    assert (result.start_page, result.end_page) == (109, 121)
    assert result.next_entry.title == "14. Eigenständigkeitserklärung"


def test_page_range_runs_to_document_end_without_next_entry():
    md = "|Literaturverzeichnis ............ cix|\n"
    result = bibliography_page_range(parse_toc_entries(md))
    assert result.end_page is None and result.end_label is None


def test_page_range_ignores_next_entry_of_other_numbering_style():
    # Ein arabisch nummerierter Folgeeintrag gehört zu einer anderen Serie;
    # aus "cix" und "- 5 -" darf keine Seitendifferenz gebildet werden.
    md = (
        "|Literaturverzeichnis ............ cix|\n"
        "|Nachwort ........................ - 5 -|\n"
    )
    result = bibliography_page_range(parse_toc_entries(md))
    assert result.next_entry is None and result.end_page is None


def test_page_range_skips_subentries_on_the_same_page():
    md = (
        "|10 Literaturverzeichnis ......... cix|\n"
        "|10.1 Onlinequellen .............. cix|\n"
        "|11 Anhang ....................... cxx|\n"
    )
    result = bibliography_page_range(parse_toc_entries(md))
    assert result.next_entry.title == "11 Anhang"
    assert result.end_page == 119


def test_missing_bibliography_entry_raises():
    md = "|1 Einleitung .................... - 1 -|\n"
    with pytest.raises(TocLookupError):
        bibliography_page_range(parse_toc_entries(md))


# --- Kopfzeilen und Seitenzahlen entfernen -----------------------------------

def test_strip_page_furniture_removes_header_and_page_number():
    pages = [
        "10. Literaturverzeichnis\n\ncix\n\n# 10. Literaturverzeichnis\n\nAbel, A. (2019), Titel",
        "10. Literaturverzeichnis\n\ncx\n\nBerg, B. (2020), Titel",
    ]
    out = strip_page_furniture(pages, "10. Literaturverzeichnis")
    assert "cix" not in out and "cx\n" not in out
    # Die echte Überschrift trägt Markdown-Auszeichnung und bleibt stehen,
    # die identische laufende Kopfzeile verschwindet.
    assert out.count("Literaturverzeichnis") == 1
    assert out.startswith("# 10. Literaturverzeichnis")
    assert "Abel, A. (2019)" in out and "Berg, B. (2020)" in out


def test_strip_page_furniture_stitches_entries_spanning_a_page_break():
    pages = [
        "10. Literaturverzeichnis\n\ncix\n\nAbel, A. (2019), Ein sehr langer Titel, der",
        "10. Literaturverzeichnis\n\ncx\n\nüber den Seitenumbruch läuft, Berlin 2019",
    ]
    out = strip_page_furniture(pages, "10. Literaturverzeichnis")
    # Die Fortsetzung hängt an derselben Zeile, nicht durch eine Leerzeile
    # getrennt (dort standen vorher Kopfzeile und Seitenzahl).
    assert "Titel, der über den Seitenumbruch läuft, Berlin 2019" in out
    assert len([ln for ln in out.splitlines() if ln.strip()]) == 1


def test_strip_page_furniture_does_not_stitch_separate_entries():
    pages = [
        "10. Literaturverzeichnis\n\ncix\n\nAbel, A. (2019), Erster Titel, Berlin 2019",
        "10. Literaturverzeichnis\n\ncx\n\nBerg, B. (2020), Zweiter Titel, Bonn 2020",
    ]
    out = strip_page_furniture(pages, "10. Literaturverzeichnis")
    assert len([ln for ln in out.splitlines() if ln.strip()]) == 2


@pytest.mark.parametrize(
    "line",
    [
        "Abel, A. (2019), Titel",
        "Vom Brocke, J., Simons, A. (2015), Standing on the Shoulders",
        "[12] Abel, A., Titel",
        "3. Abel, A., Titel",
        "Statistisches Bundesamt (2021), Datenreport",
        "Sztuka, A. (o.J.), Sensitivitätsanalyse",
        "# 10. Literaturverzeichnis",
    ],
)
def test_starts_new_entry_recognises_entry_openings(line):
    assert starts_new_entry(line)


@pytest.mark.parametrize(
    "line",
    [
        "GmbH, https://www.handelsblatt.com/technik/it-internet, Zugriff am 13.01.2024",
        "über den Seitenumbruch läuft, Berlin 2019",
        "Warehouse Quality, in: Journal of Computer Information Systems, 59, S.384",
    ],
)
def test_starts_new_entry_rejects_continuations(line):
    assert not starts_new_entry(line)


def test_strip_page_furniture_single_page_uses_toc_title():
    # Ohne zweite Seite gibt es keine Wiederholung — die Kopfzeile wird über
    # den Titel aus dem Inhaltsverzeichnis erkannt.
    pages = ["Literaturverzeichnis\n\nix\n\nAbel, A. (2019), Titel"]
    out = strip_page_furniture(pages, "9 Literaturverzeichnis")
    assert out.strip() == "Abel, A. (2019), Titel"


def test_strip_page_furniture_leaves_the_middle_of_a_page_alone():
    # Eine Zahl mitten im Text (z. B. eine Bandangabe in eigener Zeile) darf
    # nicht als Seitenzahl gelten.
    body = "\n\n".join(["Kopf", "ix"] + [f"Eintrag {n}, Berlin" for n in range(8)]
                       + ["ix", "Kopf"])
    out = strip_page_furniture([body, body], "Kopf")
    assert "Kopf" not in out and "\nix\n" not in out
    assert out.count("Eintrag 0, Berlin") == 2


# --- Ende-zu-Ende auf einem echten PDF ---------------------------------------

def test_extract_bibliography_markdown_cuts_the_right_pages(make_pdf):
    pytest.importorskip("pymupdf4llm")
    # Seite 1 = Inhaltsverzeichnis, dann vier Seiten mit gedruckter römischer
    # Seitenzahl in der Kopfzeile: ix, x + xi (Literaturverzeichnis), xii (Anhang).
    # Zwei Leerzeilen Abstand: enger gesetzt fasst pymupdf4llm die Zeilen zu
    # einem einzigen Absatz zusammen, und das Verzeichnis wäre nicht mehr
    # zeilenweise lesbar.
    gap = ["", ""]
    path = make_pdf([
        ["Gliederung", *gap,
         "1 Einleitung ............................ - 1 -", *gap,
         "9 Literaturverzeichnis .................. x", *gap,
         "10 Anhang ............................... xii"],
        ["9 Vorheriges Kapitel", *gap, "ix", *gap, "Nicht Teil des Verzeichnisses."],
        ["9 Literaturverzeichnis", *gap, "x", *gap, "Müller, A. (2019), Beispieltitel"],
        ["9 Literaturverzeichnis", *gap, "xi", *gap, "Berg, B. (2020), Zweiter Titel"],
        ["10 Anhang", *gap, "xii", *gap, "Interviewtranskript"],
    ])
    from services.document_intake import read_document

    extract = extract_bibliography_markdown(path, read_document(path))
    assert (extract.pdf_start, extract.pdf_end) == (2, 3)
    assert extract.page_count == 2
    assert "Müller" in extract.markdown and "Berg" in extract.markdown
    assert "Interviewtranskript" not in extract.markdown
    assert "Nicht Teil des Verzeichnisses" not in extract.markdown
    # Gedruckte Seitenzahlen sind weg, die laufende Kopfzeile steht höchstens
    # noch einmal da — als Abschnittsüberschrift.
    body = [ln.strip() for ln in extract.markdown.splitlines() if ln.strip()]
    assert not any(ln in ("x", "xi") for ln in body)
    assert sum("Literaturverzeichnis" in ln for ln in body) <= 1


def test_extract_raises_when_no_toc_present(make_pdf):
    pytest.importorskip("pymupdf4llm")
    path = make_pdf([["Nur Fließtext ohne Verzeichnis."]])
    from services.document_intake import read_document

    with pytest.raises(TocLookupError):
        extract_bibliography_markdown(path, read_document(path))
