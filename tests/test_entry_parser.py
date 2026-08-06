"""Tests für Stufe 3: Verzeichniseinträge deterministisch zerlegen.

Zwei Zitierstile: APA ist der Standard, der deutsche "in:"-Stil bleibt
unterstützt. Tests, die den deutschen Stil meinen, geben ihn explizit an —
sonst gilt in `parse_entry` wie in der Anwendung APA.
"""
from __future__ import annotations

import pytest

from services.entry_parser import (
    STYLE_APA,
    STYLE_GERMAN,
    classify_type,
    clean_markdown,
    detect_style,
    normalize_bibliography,
    parse_bibliography,
    parse_entry,
    split_entries,
)


# --- Markdown-Reste ----------------------------------------------------------

def test_clean_markdown_removes_emphasis_bullets_and_stray_spaces():
    raw = "- Abel, A. (2019). Titel. _Journal Of Tests_ , _9_ (2), 1– 9."
    assert clean_markdown(raw) == "Abel, A. (2019). Titel. Journal Of Tests, 9(2), 1–9."


def test_clean_markdown_repairs_a_url_broken_by_the_pdf_reflow():
    raw = "Titel, http://www.manager wiki.com/strategiebe wertung/47-x, Zugriff am: 07.01.2024"
    assert "http://www.managerwiki.com/strategiebewertung/47-x" in clean_markdown(raw)


@pytest.mark.parametrize(
    "raw",
    [
        # Fliesstext hinter der URL darf nicht angeklebt werden.
        "Titel. https://doi.org/10.1234/abc data quality matters",
        "Titel, https://example.org/x.html, Zugriff am 18.09.2023",
        "Titel. https://doi.org/10.1234/abc Zugriff am 01.01.2024",
    ],
)
def test_clean_markdown_leaves_text_after_a_url_alone(raw):
    assert clean_markdown(raw) == raw


# --- Glätten -----------------------------------------------------------------

def test_normalize_bibliography_puts_one_entry_per_line():
    # So kommt es aus dem PDF: eine Angabe über mehrere Absätze verteilt, der
    # Container in eigener Zeile, dazwischen Leerzeilen.
    raw = (
        "# References\n\n"
        "Gerber, E. F., Auret, L. & Aldrich, C. (2014). The Application of\n\n"
        "Classification Methods. _IFAC Proceedings_\n\n"
        "_Volumes_ , _47_ (3), 11464–11469. https://doi.org/10.3182/2014\n\n"
        "Goodfellow, I., Bengio, Y. & Courville, A. (2016). _Deep learning_ . MIT Press.\n"
    )
    out = normalize_bibliography(raw)
    lines = out.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("Gerber") and lines[0].endswith("10.3182/2014")
    assert "IFAC Proceedings Volumes, 47(3)" in lines[0]
    assert lines[1] == "Goodfellow, I., Bengio, Y. & Courville, A. (2016). Deep learning. MIT Press."


def test_normalize_bibliography_is_idempotent():
    raw = (
        "Abel, A. (2019). Titel. Journal Of Tests, 9(2), 1–9.\n\n"
        "Berg, B. (2020). Deep learning.\n\nMIT Press.\n"
    )
    once = normalize_bibliography(raw)
    assert normalize_bibliography(once) == once


def test_normalize_joins_a_word_broken_by_a_hyphen():
    raw = "Abel, A. (2019). Eine Klassifi-\nkation der Fehler. MIT Press.\n"
    assert "Klassifikation" in normalize_bibliography(raw)


def test_clean_markdown_repairs_a_double_hyphen_from_the_reflow():
    assert clean_markdown("Faktoren miteinbe- - ziehen, X") == "Faktoren miteinbeziehen, X"
    # Vor "und" ist der Strich ein Ergänzungsstrich und bleibt stehen.
    assert clean_markdown("Politik- - und Sozial") == "Politik- - und Sozial"


def test_normalize_keeps_the_german_ergaenzungsstrich():
    # "Daten- und Informationsqualität" ist kein Trennstrich am Zeilenende.
    raw = "Abel, A. (2019). Daten-\nund Informationsqualität. MIT Press.\n"
    assert "Daten- und Informationsqualität" in normalize_bibliography(raw)


# --- Einträge trennen --------------------------------------------------------

def test_split_one_entry_per_line():
    md = (
        "# 10. Literaturverzeichnis\n\n"
        "Abel, A. (2019), Erster Titel, Berlin 2019\n\n"
        "Berg, B. (2020), Zweiter Titel, Bonn 2020\n"
    )
    assert len(split_entries(md)) == 2


def test_split_separates_two_entries_glued_into_one_line():
    # Im PDF fehlt hier der Absatzumbruch — beide Angaben stehen auf einer Zeile.
    md = (
        "Gandomi, A., Haider, M. (2015), Beyond the hype, in: International "
        "Journal of Information Management, 33, 2015, 2, S.137-144. "
        "Gansor, T., Totok, A. (2015), Von der Strategie zum BICC, 2, Heidelberg 2015\n"
    )
    entries = split_entries(md)
    assert len(entries) == 2
    assert entries[1].startswith("Gansor")


def test_split_does_not_cut_an_author_list():
    # "…, Paris, N. Griffon, N. (2018)" — "N." ist ein Vorname, kein Satzende.
    md = (
        "Daniel., C., Serre, P., Orlava, N., Bréant, S., Paris, N. Griffon, N. "
        "(2018), Initializing a hospital-wide data quality program, in: Computer "
        "Methods and Programs in Biomedicine, 181, 2019\n"
    )
    assert len(split_entries(md)) == 1


def test_split_does_not_cut_at_an_editor_inside_an_entry():
    md = (
        "Juran, M.J. (1951), How to think about Quality, in: Juran, M.J., "
        "Godfrey, A.B. (Hrsg., 1951), Jurans Quality Handbook, New York 1951\n"
    )
    assert len(split_entries(md)) == 1


def test_split_appends_a_continuation_line():
    md = (
        "Abel, A. (2019), Ein Titel, der\n"
        "über zwei Zeilen läuft, Berlin 2019\n"
    )
    entries = split_entries(md)
    assert len(entries) == 1
    assert "über zwei Zeilen läuft" in entries[0]


def test_split_keeps_entries_without_initials():
    # Körperschaften und Einzelnamen beginnen nicht mit "Nachname, I.".
    md = (
        "Abel, A. (2019), Erster Titel, Berlin 2019\n"
        "DAMA International (2017), DAMA-DMBOK, Basking Ridge 2017\n"
        "Munawar (2021), Extract Transform Loading, in: Proceedings of ICCSAI, "
        "Jakarta 2021\n"
    )
    assert len(split_entries(md)) == 3


def test_split_keeps_a_wrapped_apa_author_list_together():
    # Hängender Einzug: die Autorenliste bricht um, die Folgezeile beginnt mit
    # einer Initiale und trägt die Jahresklammer.
    md = (
        "Abedjan, Z., Chu, X., Deng, D., Fernandez, R. C., Ilyas, I. F., Papotti,\n"
        "- P., Stonebraker, M. & Tang, N. (2016). Detecting data errors. "
        "Proceedings Of The VLDB Endowment, 9(12), 993–1004.\n"
    )
    entries = split_entries(md)
    assert len(entries) == 1
    assert entries[0].startswith("Abedjan") and "Stonebraker" in entries[0]


def test_split_starts_a_new_entry_when_the_author_line_wraps_without_a_year():
    # Die Folgezeile trägt das Jahr, die vorige nur Namen — trotzdem sind es
    # zwei Einträge, weil beide mit "Nachname, I." beginnen.
    md = (
        "Agyemang, E. F. (2024). Anomaly detection. Scientific African, e02386.\n"
        "Alhassan, I., Sammon, D., Daly, M., Nagle, T., Heavin,\n"
        "- C., Dennehy, D. & Qaffas, A. (2023). Coding techniques. AISeL.\n"
    )
    entries = split_entries(md)
    assert len(entries) == 2
    assert entries[1].startswith("Alhassan") and "Qaffas" in entries[1]


# --- Stil erkennen -----------------------------------------------------------

def test_detect_style_apa():
    entries = [
        "Abel, A. (2019). Titel. Journal Of Tests, 9(2), 1–9.",
        "Berg, B. (2020). Anderer Titel. MIT Press.",
    ]
    assert detect_style(entries) == STYLE_APA


def test_detect_style_german():
    entries = [
        "Abel, A. (2019), Titel, in: Zeitschrift für Tests, 9, 2019, 2, S.1-9",
        "Berg, B. (2020), Anderer Titel, Bonn 2020",
    ]
    assert detect_style(entries) == STYLE_GERMAN


def test_detect_style_defaults_to_apa_without_evidence():
    assert detect_style(["Irgendein Text ohne Jahresklammer"]) == STYLE_APA


# --- Typ bestimmen, APA ------------------------------------------------------

@pytest.mark.parametrize(
    "entry,expected",
    [
        (
            "Abel, A. (2019). Titel. Journal Of Tests, 9(2), 1–9. "
            "https://doi.org/10.1234/abc",
            "article",
        ),
        (
            "Abel, A. (2019). Titel. Proceedings Of The 58th Hawaii "
            "International Conference On System Sciences.",
            "conference",
        ),
        # "In Proceedings…" ist ein Konferenzbeitrag, kein unklares Sammelwerk.
        (
            "Abel, A. (2023). Titel. In Proceedings of the 56th Hawaii "
            "International Conference on System Sciences.",
            "conference",
        ),
        (
            "Abel, A. (2021). Titel. In Lecture notes in computer science "
            "(S. 67–77). https://doi.org/10.1007/abc",
            "unknown",
        ),
        ("Abel, A. (2016). Deep learning. MIT Press.", "book"),
        (
            "Abel, A. (2023). Titel. AIS Electronic Library (AISeL). "
            "https://aisel.aisnet.org/x/1",
            "website",
        ),
    ],
)
def test_classify_type_apa(entry, expected):
    assert classify_type(entry, STYLE_APA)[0] == expected


def test_doi_link_is_not_treated_as_an_online_source():
    parsed = parse_entry(
        "Abel, A. (2019). Titel. Journal Of Tests, 9(2), 1–9. "
        "https://doi.org/10.1234/abc.2019"
    )
    assert parsed.ref_type == "article"
    assert parsed.doi == "10.1234/abc.2019"
    # Als `url` würde der DOI-Link später den URL-Workflow auslösen.
    assert parsed.url is None


# --- Typ bestimmen, deutscher Stil -------------------------------------------

@pytest.mark.parametrize(
    "entry,expected",
    [
        (
            "Abel, A. (2019), Titel, in: Expert Systems With Applications, 175, 2021",
            "article",
        ),
        (
            "Abel, A. (2019), Titel, in Neurocomputing, 503, 2022, S.92-108",
            "article",
        ),
        (
            "Abel, A. (2019), Titel, in: Proceedings of the 21st International "
            "Conference on Big Data, Linz 2019",
            "conference",
        ),
        ("Abel, A. (2019), Ein Buchtitel, 2, Cham 2019", "book"),
        (
            "Abel, A. (2019), Titel, Auf den Seiten der Medium, "
            "https://example.org/x, Zugriff am 15.01.2024",
            "website",
        ),
        (
            "Abel, A. (2004), Titel, in: Berg, B. (Hrsg., 2004), Sammelband, Bonn 2004",
            "unknown",
        ),
    ],
)
def test_classify_type_german(entry, expected):
    assert classify_type(entry, STYLE_GERMAN)[0] == expected


def test_online_beats_conference_keyword_in_german_style():
    entry = (
        "Abel, A. (2019), Proceedings-Übersicht, https://example.org/proc, "
        "Zugriff am 01.01.2024"
    )
    assert classify_type(entry, STYLE_GERMAN)[0] == "website"


# --- Felder ziehen, APA ------------------------------------------------------

def test_parse_apa_journal_entry():
    parsed = parse_entry(
        "Gröger, C. (2021). There is no AI without data. Communications Of The "
        "ACM, 64(11), 98–108. https://doi.org/10.1145/3448247"
    )
    assert parsed.ref_type == "article"
    assert parsed.authors == ["Gröger, C."]
    assert parsed.year == 2021
    assert parsed.title == "There is no AI without data"
    assert parsed.journal == "Communications Of The ACM"
    assert parsed.volume == "64"
    assert parsed.details["issue"] == "11"
    assert parsed.pages == "98–108"
    assert parsed.doi == "10.1145/3448247"
    assert not parsed.needs_llm


def test_parse_apa_title_with_two_sentences():
    # Der Titel besteht selbst aus zwei Sätzen; der Container ist das letzte
    # Stück, erkennbar an Band, Seiten und Zeitschriftenwort.
    parsed = parse_entry(
        "Döringer, S. (2020). ‘The problem-centred expert interview’. Combining "
        "qualitative interviewing approaches. International Journal Of Social "
        "Research Methodology, 24(3), 265–278. https://doi.org/10.1080/13645579"
    )
    assert parsed.journal == "International Journal Of Social Research Methodology"
    assert parsed.title.startswith("‘The problem-centred expert interview’")
    assert "Combining qualitative interviewing approaches" in parsed.title


def test_parse_apa_book_uses_publisher_not_place():
    parsed = parse_entry("Goodfellow, I., Bengio, Y. & Courville, A. (2016). Deep learning. MIT Press.")
    assert parsed.ref_type == "book"
    assert parsed.title == "Deep learning"
    assert parsed.publisher == "MIT Press"
    assert not parsed.needs_llm


def test_parse_apa_online_without_container_is_flagged():
    # Buchscan, Bericht und Webseite sehen ohne Betreiberangabe gleich aus.
    parsed = parse_entry(
        "Yin, R. K. (2017). Case Study Research and Applications: Design and "
        "Methods. http://cds.cern.ch/record/2634179"
    )
    assert parsed.ref_type == "website"
    assert parsed.needs_llm and "container" in parsed.missing


def test_parse_apa_edition():
    parsed = parse_entry("Abel, A. (2019). Ein Buchtitel (2nd ed.). Springer.")
    assert parsed.details["edition"] == "2"
    assert parsed.publisher == "Springer"


# --- Felder ziehen, deutscher Stil -------------------------------------------

def test_parse_german_journal_entry():
    parsed = parse_entry(
        "Abedjan, Z., Golab, L., Naumann, F. (2016), Profiling relational data: "
        "a survey, in: The VLDB Journal, 24, 2016, 4, S.557-581",
        STYLE_GERMAN,
    )
    assert parsed.ref_type == "article"
    assert parsed.authors == ["Abedjan, Z.", "Golab, L.", "Naumann, F."]
    assert parsed.year == 2016
    assert parsed.title == "Profiling relational data: a survey"
    assert parsed.journal == "The VLDB Journal"
    assert parsed.volume == "24"
    assert parsed.details["issue"] == "4"
    assert parsed.pages == "557-581"
    assert not parsed.needs_llm


def test_parse_german_conference_entry():
    parsed = parse_entry(
        "Homayouni, H. (2018), Testing ETL Processes, in: Proceedings of 2018 "
        "IEEE International Symposium on Software Reliability Engineering "
        "Workshops (ISSREW), Memphis 2018, S. 158-161",
        STYLE_GERMAN,
    )
    assert parsed.ref_type == "conference"
    assert parsed.journal.startswith("Proceedings of 2018 IEEE")
    assert parsed.details["location"] == "Memphis"
    assert parsed.details["conference_year"] == 2018
    assert parsed.pages == "158-161"
    assert not parsed.needs_llm


def test_parse_german_book_entry_with_edition():
    parsed = parse_entry(
        "Aggrawal, C.C. (2017), Outlier Analysis, 2, Cham 2017", STYLE_GERMAN
    )
    assert parsed.ref_type == "book"
    assert parsed.title == "Outlier Analysis"
    assert parsed.publisher == "Cham"
    assert parsed.details["edition"] == "2"
    assert not parsed.needs_llm


def test_parse_german_book_with_two_place_names_and_missing_comma():
    # "…, 14 Berlin, Heidelberg 2016" — im Verzeichnis fehlt das Komma nach
    # der Auflage, der Ort besteht aus zwei Städten.
    parsed = parse_entry(
        "Backhaus, K., Erichson, B. (2016), Multivariate Analysemethoden, Eine "
        "anwendungsorientierte Einführung, 14 Berlin, Heidelberg 2016",
        STYLE_GERMAN,
    )
    assert parsed.publisher == "Berlin, Heidelberg"
    assert parsed.details["edition"] == "14"
    assert parsed.title.endswith("Einführung")


def test_parse_german_online_entry():
    parsed = parse_entry(
        "Bosch (2022a), Unternehmensführung, Auf den Seiten der Robert Bosch "
        "GmbH, https://www.bosch.com/de/unternehmen/, Zugriff am 17.09.2023",
        STYLE_GERMAN,
    )
    assert parsed.ref_type == "website"
    assert parsed.authors == ["Bosch"]
    assert parsed.title == "Unternehmensführung"
    assert parsed.url == "https://www.bosch.com/de/unternehmen/"
    assert parsed.publisher == "Robert Bosch GmbH"
    assert parsed.details["access_date"] == "17.09.2023"
    assert not parsed.needs_llm


def test_missing_year_marked_as_stated_not_as_gap():
    parsed = parse_entry(
        "Sztuka, A. (o.J.), Sensitivitätsanalyse, Auf den Seiten der manager-wiki, "
        "http://www.manager-wiki.com/x, Zugriff am: 07.01.2024",
        STYLE_GERMAN,
    )
    assert parsed.year is None
    assert parsed.details["year_note"].startswith("o.")
    assert "year" not in parsed.missing
    assert not parsed.needs_llm


@pytest.mark.parametrize(
    "segment,expected",
    [
        ("Kingma, D., Rezende, D. & Mohamed, S. (2014), T, Bonn 2014",
         ["Kingma, D.", "Rezende, D.", "Mohamed, S."]),
        ("Gandomi, A., Haider, M, (2015), T, Bonn 2015",
         ["Gandomi, A.", "Haider, M"]),
        ("Anand, N.; Kumar, M. (2013), T, Bonn 2013",
         ["Anand, N.", "Kumar, M."]),
        ("DAMA International (2017), T, Bonn 2017", ["DAMA International"]),
    ],
)
def test_author_splitting(segment, expected):
    assert parse_entry(segment, STYLE_GERMAN).authors == expected


# --- Lücken melden -----------------------------------------------------------

def test_entry_without_authors_is_flagged_for_the_llm():
    parsed = parse_entry(
        "Warehouse and Business Intelligence (DW/BI) Implementation, in: "
        "Proceedings of ICIMCIS, Jakarta 2020, S.313-318",
        STYLE_GERMAN,
    )
    assert parsed.needs_llm
    assert "authors" in parsed.missing and "year" in parsed.missing


def test_parse_bibliography_detects_the_style_itself():
    md = (
        "# References\n\n"
        "Abel, A. (2019). Titel. Journal Of Tests, 9(2), 1–9. "
        "https://doi.org/10.1234/abc\n\n"
        "Berg, B. (2020). Deep learning. MIT Press.\n"
    )
    entries = parse_bibliography(md)
    assert [e.style for e in entries] == [STYLE_APA, STYLE_APA]
    assert [e.ref_type for e in entries] == ["article", "book"]
    assert all(not e.needs_llm for e in entries)


def test_parse_bibliography_style_can_be_forced():
    md = "Abel, A. (2019), Titel, in: Journal of Tests, 5, 2019, 2, S.1-9\n"
    entries = parse_bibliography(md, STYLE_GERMAN)
    assert entries[0].journal == "Journal of Tests"
