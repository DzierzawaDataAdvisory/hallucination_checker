# Laufzeit- und Qualitätsoptimierung der Referenzverifikation

**Datum:** 2026-08-03
**Status:** Design, abgestimmt
**Ausgangsfrage:** Die Anwendung braucht auch auf leistungsfähiger Hardware zu lange. Wo geht die Zeit hin, und was bringt am meisten?

---

## 1. Datengrundlage

Alle Zahlen stammen aus einem realen, vollständigen Lauf, der im Repo liegt:
`eval_out/Masterarbeit_Fabian_Dzierzawa_912769__text__gemma4_e2b.json` (02.07.2026).

| Parameter | Wert |
|---|---|
| Dokument | Masterarbeit, 126 Referenzen, **kein einziger DOI** |
| Modell | `gemma4:e2b` (Dev-Laptop, RTX 4070) |
| PDF-Engine | `text` |
| `verify_concurrency` | 4 |
| `CONTACT_MAILTO` / `S2_API_KEY` | nicht gesetzt |
| Gesamtlaufzeit | **4629 s** |

Der Lauf ist älter als die Chunked Extraction und das `DETERMINISTIC_VERIFY`-Gate;
beide fehlen entsprechend im `run_config`-Snapshot. Für die hier relevanten
Fragen (Routing, Quellenbeitrag, Kandidatenlisten, LLM-Urteile) ist er
unverändert aussagekräftig, weil diese Pfade seither nicht geändert wurden.

### 1.1 Routing und Ergebnisse

| Workflow | verified | mismatch | not_found | skipped | gesamt |
|---|--:|--:|--:|--:|--:|
| `title_search` | 56 | 19 | 39 | 0 | **114** |
| `url` | 0 | 5 | 7 | 0 | **12** |
| `doi` | — | — | — | — | **0** |

### 1.2 Die Wall-Clock war praktisch vollständig serialisiertes LLM-Dekodieren

| Posten | Anzahl |
|---|--:|
| Extraktion (Einzelcall) | 1 |
| `_pick_best_candidate` | 113 |
| `classify_result` | 92 |
| **Summe LLM-Calls** | **206** |

4629 s / 206 = **22,5 s pro Call**; 206 × 22,5 s = 4635 s ≈ die gemessenen 4629 s.

Daraus folgt zweierlei:

1. Trotz `verify_concurrency: 4` lief jeder LLM-Call **nacheinander** —
   `OLLAMA_NUM_PARALLEL` war nicht gesetzt (siehe `memory/dev_environment.md`).
2. Die gesamte HTTP-Arbeit lief **im Schatten** der LLM-Calls und trug null zur
   Wall-Clock bei. Connection-Pooling und Throttle-Tuning hätten in diesem Lauf
   nichts gebracht.

*Vorbehalt:* 206 ist eine Untergrenze — `llm_json_call` wiederholt bei
ungültigem JSON, diese Retries sind in der Zählung nicht sichtbar. 22,5 s/Call
ist damit eine Obergrenze.

**Konsequenz für die Priorisierung: Der Hebel ist die Anzahl der LLM-Calls,
nicht die HTTP-Schicht.**

---

## 2. Befunde

### B1 — Von vier Kandidatenquellen trägt eine

Über 114 `title_search`-Referenzen:

| Quelle | Refs mit ≥1 Treffer | Kandidaten gesamt |
|---|--:|--:|
| CrossRef | 113 (99,1 %) | 333 |
| Semantic Scholar | 18 (15,8 %) | 45 |
| OpenAlex | **0 (0 %)** | 0 |
| arXiv | **0 (0 %)** | 0 |

### B2 — Semantic Scholar antwortet ohne Key mit 429; der Retry-Code verbrennt darauf ~10 s

Direkte Messung gegen `api.semanticscholar.org` (03.08.2026):

```
HTTP 429  {"message": "Too Many Requests. ... apply for a key for higher rate
           limits. https://www.semanticscholar.org/product/api#api-key-form"}
Antwortzeit: 1,16 s
```

In `fetch_semantic_scholar` ergibt das pro Referenz: 3 Anfragen à ~1 s
+ `sleep(1.5)` + `sleep(3.0)` + 0,5 s Throttle ≈ **10 s**, Ergebnis: null
Kandidaten. Da `gather_title_candidates` alle Quellen per `asyncio.gather`
parallel abfragt, **diktiert S2 die HTTP-Latenz jeder einzelnen Referenz**:
gemessen ~10,2 s mit S2, ~1,5 s ohne.

Nebenbefund: `_S2_MIN_INTERVAL = 0.5` (= 2 req/s) war nie das dokumentierte
anonyme Budget von 100 req / 5 min (= 1 req / 3 s). Der Wert passt zum
*gekeyten* Limit von 1 req/s und ist auch dafür noch 2× zu schnell.

### B3 — arXiv liefert systematisch sachfremde Treffer

`fetch_arxiv` baut `search_query = f"ti:{title}"`. Ohne Anführungszeichen
zerfällt der Query in Einzeltokens.

| Query | Top-3-Treffer |
|---|---|
| `ti:Attention Is All You Need` *(aktuell)* | „Quit When You Can…", „GAN Vocoder…", „‚All You Need' is Not All You Need…" |
| `ti:"Attention Is All You Need"` | **„Attention Is All You Need"**, „Not All Attention…", „Tensor Product Attention…" |

Der Kommentar in `services/title_search.py:254` — *„arXiv expects the search
query as a plain string; their parser handles quoting internally"* — ist
widerlegt. arXiv schiebt derzeit **3 sachfremde Kandidaten in jede Titelsuche**,
also rund ein Drittel der Kandidatenliste. Das bläht den Pick-Prompt und
erhöht das Risiko einer Fehlwahl.

*(Im Lauf von 07/2026 lieferte arXiv noch 0 Treffer — damals vermutlich noch der
in CLAUDE.md dokumentierte 301-Ausfall. Der aktuelle Zustand ist „liefert
Müll", nicht „liefert nichts".)*

### B4 — OpenAlex lebt, sobald `CONTACT_MAILTO` gesetzt ist

Mit gesetzter Adresse lieferte OpenAlex bei **jeder** von 7 Stichproben
1–3 Treffer in ~1 s, der Top-Treffer jeweils korrekt. Ohne Adresse: HTTP 503
(„Anonymous search is temporarily rate-limited"), also 0 Treffer — genau das
Bild aus B1. Keine Codeänderung nötig, reine Konfiguration.

### B5 — Rund die Hälfte aller LLM-Calls ist deterministisch entscheidbar

Beide Gates wurden offline gegen die 126 echten Ergebnisse nachgespielt.

**Classify-Gate** (`_deterministic_match`, existiert bereits, war im Lauf noch
nicht aktiv):

- **53 von 92** Classify-Calls (58 %) würden ohne LLM entschieden
- 6 davon hatte der LLM als `mismatch` (5) bzw. `not_found` (1) bewertet

**Pick-Gate** (existiert **nicht**, wäre neu — Fuzzy-Titel-Match mit
Eindeutigkeitsmarge):

| Schwelle | deterministisch | **andere Wahl als LLM** | fällt an LLM | nicht auswertbar |
|--:|--:|--:|--:|--:|
| 0,92 | **55** | **0** | 32 | 27 |
| 0,95 | 53 | **0** | 34 | 27 |
| 0,98 | 51 | **0** | 36 | 27 |

Null Abweichungen bei allen drei Schwellen: wo der Titel eindeutig passt, wählt
der LLM ohnehin genau diesen Kandidaten.

**Nachtrag nach Umsetzung (2026-08-03):** dieselbe Replay-Messung gegen den
implementierten `_deterministic_pick` inklusive `dedupe_candidates` ergibt
**67 von 113** statt 55 — wieder bei null abweichenden Entscheidungen. Die
Dedup-Stufe ist also für 12 Referenzen allein verantwortlich: dort war die
Wahl eindeutig, aber ein doppelter Treffer hatte die Marge gebunden. Der
Identitätsvergleich muss dabei über den DOI laufen, nicht über den Rohtitel —
Dubletten unterscheiden sich regelmäßig nur in der Groß-/Kleinschreibung.

### B6 — Die 6 Kipp-Fälle des Classify-Gates sprechen mehrheitlich für das Gate

| Fall | LLM-Urteil | Bewertung |
|---|---|---|
| Turken et al. (2023) | `not_found`, „Autoren weichen signifikant ab" | Autoren sind **identisch** — LLM falsch |
| Staar et al. (2019) | `mismatch`, „Konferenz vs. Journal" | Alles identisch; Procedia CIRP ist beides — LLM zu streng |
| Gandomi/Haider (2015) | `mismatch`, Volume 33 vs. 35 | Quelle existiert; Bandangabe ≠ Halluzination |
| Singhal (2022) | `mismatch`, Autoren | **LLM hat recht**: „Singhal, W." vs. „Singhal, Bharat" |
| vom Brocke (2015) | `mismatch`, Autorenliste | **LLM hat recht**: 4 von 6 Autoren im Dokument |
| Winter/Baskerville (2010) | `mismatch`, Volume 52 vs. 2 | **Zitation korrekt** — Dokument nennt WIRTSCHAFTSINFORMATIK Bd. 52, CrossRef die englische Parallelausgabe BISE Bd. 2 (siehe 4.4); **außerdem: Titel enthält `&amp;`** |

Das Gate ist in 3 Fällen besser als das Modell und in 1 schlechter. Der eine
ist strukturell reparierbar: das Gate prüft heute nur den **Nachnamen des
Erstautors**. Über alle Autoren mit Initial geprüft, fängt es Singhal.

**Korrektur zu vom Brocke:** hier hatte ich das LLM-Urteil zunächst als richtig
eingestuft. Das ist falsch. Der Classify-Prompt schreibt ausdrücklich vor:
„Ebenfalls KEINE Abweichung: mit ‚et al.' oder auf wenige Namen gekürzte
Autorenlisten (APA7-Konvention)". Das Dokument nennt 4 der 6 Autoren — nach den
eigenen Regeln des Projekts also keine Abweichung. Das Modell hat seine
Anweisung missachtet; das Gate liegt richtig. Die Autorenprüfung ist deshalb
bewusst **einseitig**: jeder zitierte Autor muss im Datensatz vorkommen,
zusätzliche Namen im Datensatz sind unerheblich.

Nebenbefund aus Fall 6: **HTML-Entities werden in den CrossRef-Metadaten nicht
dekodiert** (`&amp;` statt `&`). Das verfälscht Titelvergleich und Reportanzeige.

---

## 3. Ziele und Nicht-Ziele

**Ziele**

1. Anzahl der LLM-Calls pro Lauf etwa halbieren, ohne Verifikationsqualität zu verlieren
2. HTTP-Latenz pro Referenz von ~10 s auf ~1,5 s senken
3. Von 4 Kandidatenquellen wieder 3 nutzbar machen (CrossRef, OpenAlex, arXiv)
4. Nach dem Umbau messbar machen, wo die verbleibende Zeit liegt

**Nicht-Ziele (bewusst ausgeklammert)**

- Umbau der Extraktion (TOC-Seitenbereich, layoutbasierte Segmentierung). Eigenständig
  sinnvoll für Robustheit, aber laufzeitmäßig < 3 % — eigene Spec, eigener Zyklus.
- Shared `httpx.AsyncClient` / Connection-Pooling. Erst relevant, wenn echte
  LLM-Parallelität läuft und HTTP aus dem Schatten tritt.
- Modell- und Serverkonfiguration auf der Zielmaschine (Thinking-Modus,
  `OLLAMA_NUM_PARALLEL`). Konfiguration, kein Code; multiplikativ zu allem hier.

---

## 4. Architektur

### 4.1 Neues Modul `services/candidate_match.py`

Die deterministischen Vergleichsprimitive liegen heute privat in `graph/nodes.py`
(`_normalize_cmp`, `_surname`, `_deterministic_match`, `_TITLE_MATCH_RATIO`).
Das neue Pick-Gate sitzt in `graph/workflows.py` und braucht dieselben
Funktionen — ein Import quer zwischen zwei Node-Modulen wäre die falsche
Abhängigkeitsrichtung, und `nodes.py` trägt bereits Nodes, Prompts und
Matching-Logik zugleich.

Deshalb ein Modul mit genau einer Aufgabe: **deterministischer bibliografischer
Vergleich. Kein LLM, kein I/O, keine Graph-Abhängigkeit.**

```python
# services/candidate_match.py

def normalize_title(s: str) -> str: ...
def surname(name: str) -> str: ...
def initial(name: str) -> str: ...
def title_ratio(a: str, b: str) -> float: ...

def authors_match(
    ref_authors: list[str], meta_authors: list[str]
) -> tuple[bool, list[str]]:
    """Alle Referenzautoren gegen die Metadaten, Nachname + erster Initial.
    Gibt (ok, abweichungen) zurück — die Abweichungsliste wandert in
    VerificationResult.discrepancies."""

def dedupe_candidates(cands: list[dict]) -> list[dict]:
    """Nach DOI, sonst nach normalisiertem Titel. CrossRef liefert dasselbe
    Werk mehrfach; Duplikate zerstören sonst die Eindeutigkeitsmarge."""

def pick_unambiguous(
    ref: Reference, cands: list[dict], *, threshold: float, margin: float
) -> int | None:
    """Index des eindeutig besten Kandidaten, sonst None."""

def verify_match(ref: Reference, meta: dict) -> MatchVerdict | None:
    """Ersetzt _deterministic_match. Gibt Begründung + Feldhinweise zurück."""
```

`MatchVerdict` ist ein kleines Dataclass/Pydantic-Modell mit `reasoning: str`
und `notes: list[str]` (Volume-/Seitenhinweise, siehe 4.4).

`graph/nodes.py` und `graph/workflows.py` importieren daraus; die privaten
Helfer in `nodes.py` entfallen.

### 4.2 Pick-Gate in `title_search_workflow` — der Hauptgewinn

In `graph/workflows.py`, unmittelbar vor `_pick_best_candidate`:

```
candidates = await gather_title_candidates(...)
candidates = dedupe_candidates(candidates)          # NEU

if config.DETERMINISTIC_PICK:
    idx = pick_unambiguous(ref, candidates,
                           threshold=config.PICK_MATCH_RATIO,
                           margin=config.PICK_MATCH_MARGIN)
    if idx is not None:
        → best = candidates[idx], confidence = title_ratio,
          trace += "Deterministisch gewählt: …", KEIN LLM-Call
    else:
        → pick = await _pick_best_candidate(ref, candidates)   # wie bisher
```

Der weitere Ablauf (Alternates anhängen, `_enrich_from_crossref`, `Pending`
bauen) bleibt identisch — das Gate ersetzt ausschließlich die Herkunft von
`best_match_index` und `confidence`.

Gemessene Wirkung: **55 von 113 Pick-Calls entfallen, 0 abweichende
Entscheidungen.**

### 4.3 Classify-Gate härten

In `graph/nodes.py` bzw. dem neuen Modul:

- `authors_match` über **alle** Autoren mit Initial statt nur Erstautor-Nachname
- `html.unescape` auf Titel-, Container- und Publisher-Felder in
  `normalize_crossref` (`services/external_apis.py`)

#### Nachtrag nach Umsetzung (2026-08-03)

Gemessen an den 92 Classify-Calls des Referenzlaufs: **altes Gate 53 (58 %),
gehärtetes Gate 48 (52 %)**. Die Härtung kostet also 5 LLM-Calls und kauft
dafür, dass keine Namensabweichung mehr stillschweigend als `verified`
durchgeht. Alle 5 zurückgestellten Fälle haben eine echte Diskrepanz zwischen
Dokument und Datensatz:

| Dokument | Datensatz |
|---|---|
| `Singhal, W.` | `Singhal, Bharat` |
| `Mendieta, J.` | `Mendieta, Aaron` |
| `Abdelaziz, A. M.` | `Abdelaziz, Tawfig M.` |
| `Henriques, R.H.` | `P. Henriques` |
| `Geoffrey, E.H.` | `Hinton, Geoffrey E.` |

Der letzte ist der interessanteste: im Literaturverzeichnis steht Hintons
Vorname als Nachname. Das alte Gate hätte das als `verified` abgestempelt.
Dass diese Fälle an den LLM gehen, ist die gewünschte Wirkung — sie sind
Ermessensfragen, keine entschiedenen Sachverhalte.

**Zwei Korrekturen wurden dabei nötig, beide durch die Messung aufgedeckt:**

1. **Mittelinitialen.** `Kahn, G.` für einen Datensatz `Kahn, Michael G` ist
   übliche Zitierpraxis, keine andere Person. Der Vergleich prüft deshalb gegen
   **alle** Initialen des Vornamensteils, nicht nur die erste.
2. **Seitenvergleich.** Der Extraktor legt regelmäßig die Heftnummer mit im
   `pages`-Feld ab (`2, S. 155-172` = Heft 2, Seiten 155–172), und CrossRef
   liefert teils nur die Anfangsseite. Ein naiver Stringvergleich erzeugte
   dadurch **8 Falschmeldungen auf 126 Referenzen**. Verglichen wird jetzt nur,
   wenn *beide* Seiten einen echten Bereich nennen; alles andere gilt als „keine
   Seitenangabe". Danach bleiben genau die zwei echten Fälle übrig — Gandomi
   (Band 33 vs. 35) und Winter (Band 52 vs. 2, siehe 4.4).

### 4.4 Volume-/Seiten-Policy — entschieden

Weichen ausschließlich Volume, Issue oder Seiten ab, während Titel, Autoren,
Jahr und Journal deterministisch übereinstimmen:

**Status bleibt `verified`, die Abweichung wird strukturiert in `discrepancies`
festgehalten** — Feldname, Wert laut Dokument, Wert laut Nachweis, statt
Fließtext.

`VerificationResult.discrepancies` bleibt dabei `list[str]` — kein
Schemawechsel, kein Eingriff in Report-Template oder Summary-Zähler. „Strukturiert"
meint ein **festes Format** statt freier LLM-Prosa:

```
Band: Dokument 33, Nachweis 35
Seiten: Dokument 137-145, Nachweis 137-144
```

Damit ist der Eintrag maschinell wieder zerlegbar, falls eine spätere
Forensik-Stufe darauf aufsetzt, ohne dass jetzt ein neuer Typ eingeführt wird.

Begründung: Die Anwendung beantwortet die Frage „existiert diese Quelle so?".
Eine falsche Bandangabe ist ein Zitierfehler, keine erfundene Quelle. Bei 126
Referenzen würde eine Beanstandungsliste, die „Quelle erfunden" und
„Bandnummer vertippt" vermischt, die Durchsicht erschweren.

Kein neuer Status-Wert; `Status` bleibt `verified | mismatch | not_found | skipped`.

#### Geprüft und verworfen: Existenzprüfung des angegebenen Bandes

Erwogen wurde eine schärfere Regel: unterscheiden, ob der *im Dokument
angegebene* Band überhaupt existiert. Ein falscher, aber existierender Band
wäre ein Zitierfehler; ein falscher **und nicht existierender** Band wäre ein
Indiz für generierte Metadaten. Konzeptionell ist das der richtige
Unterschied — beide Testfälle zeigen jedoch, dass er mit den verfügbaren APIs
nicht tragfähig operationalisierbar ist.

**Fall Winter/Baskerville (2010) — die Regel hätte falsch angeschlagen.**
CrossRef zum DOI `10.1007/s12599-010-0123-7`: *Business & Information Systems
Engineering*, **Band 2**, Heft 5, 2010. Das Dokument nennt Band 52. CrossRef
belegt aber: *WIRTSCHAFTSINFORMATIK* **Band 52 → Jahrgang 2010**. BISE ist die
englische Parallelausgabe von WIRTSCHAFTSINFORMATIK, beide führen eine eigene
Bandzählung — derselbe Artikel ist BISE Bd. 2 *und* WI Bd. 52. Die Zitation im
Dokument ist korrekt; sie referenziert die deutsche Ausgabe. Eine
Existenzprüfung gegen die von CrossRef gelieferte Zeitschrift hätte eine
einwandfreie Quelle als verdächtig markiert.

**Fall Gandomi/Haider (2015) — nicht entscheidbar.** CrossRef bietet keinen
Volume-Filter. Eine Stichprobe von 20 Werken des *International Journal of
Information Management* enthielt die Bände 10, 13, 14, 16, 17, 18, 20, 23, 32,
34, 37, 38 — weder den gesuchten Band 33 noch den korrekten Band 35. Aus der
Abwesenheit in einer Stichprobe folgt nichts; ein Existenzbeweis erforderte
den vollständigen Zeitschriftenbestand.

Die strukturierte Erfassung in `discrepancies` hält die Tür für eine spätere,
besser fundierte Forensik-Stufe offen, ohne jetzt ein Urteil auf eine
unsichere Heuristik zu stützen.

### 4.5 Quellen reparieren

| Quelle | Änderung | Datei |
|---|---|---|
| arXiv | `search_query = f'ti:"{title}"'`, Anführungszeichen aus dem Titel vorher entfernen; falschen Kommentar korrigieren | `services/title_search.py` |
| Semantic Scholar | in `gather_title_candidates` auslassen, wenn `config.S2_API_KEY` leer ist; einmaliger Log-Hinweis beim Start | `services/title_search.py` |
| Semantic Scholar | mit Key: `_S2_MIN_INTERVAL` auf 1,0 korrigieren | `services/title_search.py` |
| OpenAlex | keine Codeänderung — `CONTACT_MAILTO` setzen genügt | — |

Das S2-Gating sitzt bewusst in `gather_title_candidates` und nicht in
`fetch_semantic_scholar`: so entstehen weder Throttle-Wartezeit noch Request.
`fetch_semantic_scholar` bleibt eigenständig aufrufbar und testbar.

### 4.6 Instrumentierung (zuletzt)

`services/timing.py`: ContextVar-Kollektor nach dem Vorbild von
`graph.llm.set_output_sink` — ein Sammel-Objekt pro Job, in das die
nebenläufigen `verify_one`-Worker Phasendauern eintragen (asyncio ist
single-threaded, Appends sind unkritisch).

`llm_json_call` bekommt einen optionalen `label`-Parameter
(`"extract" | "pick" | "classify"`), damit Zeiten dem Aufrufort zugeordnet
werden. Ergebnis wird neben `run_config_snapshot` in den Report geschrieben.

Wichtig für die Darstellung: **kumulierte Phasenzeit und Wall-Clock getrennt
ausweisen.** Unter Nebenläufigkeit ist die Summe der Phasenzeiten größer als die
Wall-Clock; eine einzelne Zahl wäre irreführend.

#### Nachtrag nach Umsetzung (2026-08-03)

Erfasst werden drei Arten von Marken:

| Präfix | Bedeutung | Beispiel |
|---|---|---|
| `llm:` | LLM-Call je Aufrufstelle, Retries eingeschlossen | `llm:extract`, `llm:pick`, `llm:classify` |
| `http:` | Netzwerkphase im Workflow | `http:candidates`, `http:doi`, `http:url` |
| `gate:` | deterministische Entscheidung **ohne** LLM-Call | `gate:pick`, `gate:classify` |

Die `gate:`-Marken sind der Punkt: sie beantworten „wie viele LLM-Calls hat die
Optimierung tatsächlich eingespart" direkt aus dem Report, statt aus einer
Differenz zweier Läufe.

`label` ist ein Parameter von `llm_json_call` und kein Wrapper um die
Aufrufstellen. Das kostet eine Signaturänderung (17 Test-Doubles mussten den
Parameter annehmen), garantiert aber, dass **keine** Aufrufstelle aus der
Abrechnung fallen kann: ein unbenannter Call landet unter `llm:unlabelled`
statt unsichtbar zu bleiben. Bei einer Instrumentierung, deren einziger Zweck
Vollständigkeit ist, ist das die richtige Seite des Tauschs.

Ohne installierten Kollektor sind `record`, `count` und `timed` No-ops und
`aggregate_results` lässt den `timings`-Schlüssel **weg** statt ihn auf `null`
zu setzen — so unterscheidet ein Konsument „nicht gemessen" von „zu null
gemessen". Installiert wird der Kollektor in `_run_graph_job` (Web-App) und in
`scripts/eval_matrix.py`, jeweils direkt neben dem bestehenden Output-Sink.

---

## 5. Konfiguration

Neue Schalter in `config.py`, alle env-überschreibbar und in
`run_config_snapshot()` aufzunehmen:

| Name | Default | Zweck |
|---|---|---|
| `DETERMINISTIC_PICK` | `1` | Pick-Gate aktiv; `0` erzwingt den LLM-Pick |
| `PICK_MATCH_RATIO` | `0.92` | Mindest-Titelähnlichkeit des besten Kandidaten |
| `PICK_MATCH_MARGIN` | `0.05` | Mindestabstand zum zweitbesten Kandidaten |

Bestehend und unverändert: `DETERMINISTIC_VERIFY`, `FUZZY_MATCH_THRESHOLD`.

---

## 6. Fehlerbehandlung

- **Gate schlägt fehl / wirft:** darf nie den Lauf abbrechen. `pick_unambiguous`
  und `verify_match` sind reine Funktionen ohne I/O; ein unerwarteter Fehler
  wird geloggt und führt zum bisherigen LLM-Pfad. Das Gate ist immer nur eine
  Abkürzung, nie der einzige Weg.
- **S2 deaktiviert:** kein Fehler, sondern Normalbetrieb ohne Key. Einmaliger
  `log.info`, kein `errors`-Eintrag, keine Auswirkung auf den Status.
- **arXiv-Query mit Sonderzeichen:** Anführungszeichen im Titel werden vor dem
  Einbetten entfernt, damit der Query nicht zerbricht.
- **Leere Kandidatenliste nach Dedup:** wie bisher `not_found`, kein LLM-Call.

---

## 7. Tests

Neue Tests in `tests/test_candidate_match.py`:

- `normalize_title` / `surname` / `initial`: Diakritika, „Nachname, Vorname" vs.
  „Vorname Nachname", leere Eingaben
- `authors_match`: identische Listen; abgekürzte vs. ausgeschriebene Vornamen
  (**kein** Mismatch); falsches Initial (**Mismatch** — Fall Singhal);
  fehlende Autoren (**Mismatch** — Fall vom Brocke); Reihenfolge egal
- `dedupe_candidates`: gleicher DOI, gleicher Titel ohne DOI, leere Liste
- `pick_unambiguous`: eindeutiger Treffer; zwei fast gleich gute Kandidaten →
  `None`; alle unter Schwelle → `None`; genau ein Kandidat
- `verify_match`: die 6 Kipp-Fälle aus B6 als Fixtures, mit den hier
  festgelegten Sollergebnissen

Erweiterungen in `tests/test_source_fixes.py` (dort liegen bereits die
HTTP-Tests der vorherigen Quellen-Reparaturen — https, Redirects,
mailto-Plumbing, S2-Key-Header):

- arXiv-Query enthält den Titel **in Anführungszeichen** (Request-Assertion, gemockt)
- Anführungszeichen im Titel werden vor dem Einbetten entfernt
- `gather_title_candidates` ruft S2 **nicht** auf, wenn `S2_API_KEY` leer ist
- `gather_title_candidates` ruft S2 auf, wenn ein Key gesetzt ist

Erweiterungen in `tests/test_workflows.py`:

- `title_search_workflow` macht keinen LLM-Call, wenn `pick_unambiguous` greift
- bei zwei fast gleich guten Kandidaten läuft `_pick_best_candidate` wie bisher
- `DETERMINISTIC_PICK=0` erzwingt den LLM-Pfad

Erweiterungen in `tests/test_nodes.py`:

- `classify_result` macht keinen LLM-Call, wenn `verify_match` greift
- Volume-Abweichung ⇒ `verified` **mit** `discrepancies`-Eintrag im Format aus 4.4

Regressionsschutz: die bestehende Suite (226 Tests) muss grün bleiben.

---

## 8. Erwartete Wirkung und Verifikation

| Kennzahl | vorher (gemessen) | erwartet |
|---|--:|--:|
| LLM-Calls pro Lauf | 206 | **~98** |
| HTTP-Latenz pro Referenz | ~10,2 s | **~1,5 s** |
| Aktive Kandidatenquellen | 1,2 von 4 | 3 von 4 |
| Laufzeit bei 22,5 s/Call | 4629 s | **~2200 s** |

**Stand nach Umsetzung von 4.1–4.5** (jeweils gegen dieselben 126 Referenzen
nachgemessen, nicht geschätzt):

| Posten | vorher | nachher |
|---|--:|--:|
| Extraktion | 1 (Einzelcall) | ~6 (gechunkt) |
| `_pick_best_candidate` | 113 | **46** |
| `classify_result` | 92 | **44** |
| **Summe LLM-Calls** | **206** | **~96** |
| HTTP-Latenz pro Referenz | ~10,2 s | **~1,9 s** (live gemessen) |

**Verifikation:** `python scripts/eval_matrix.py data/<thesis>.pdf` mit
identischem Modell und Parser wie im Referenzlauf. Zu vergleichen sind
Laufzeit, LLM-Call-Zahl (aus der neuen Instrumentierung) und — wichtiger —
die Statusverteilung gegen die Baseline 56/24/46/0. Ein deutlicher Anstieg von
`verified` ist erwartbar und erwünscht, weil OpenAlex und arXiv wieder
Kandidaten liefern; ein Anstieg von `mismatch` wäre ein Warnsignal.

Multiplikativ, aber außerhalb dieser Spec: `OLLAMA_NUM_PARALLEL ≥ 4` und
Instruct- statt Thinking-Modus auf der Zielmaschine.

---

## 9. Risiken und offene Punkte

- **Das Pick-Gate ist an genau einem Dokument validiert.** 0 Abweichungen bei
  55 Entscheidungen ist ein starkes, aber nicht allgemeines Signal — das
  Dokument hat einen einheitlichen Zitierstil und CrossRef als dominante Quelle.
  `DETERMINISTIC_PICK=0` bleibt deshalb als Rückfallschalter bestehen.
- **Sobald OpenAlex und arXiv wieder liefern, wachsen die Kandidatenlisten**
  von im Schnitt 3,3 auf geschätzt 6–9. Das erhöht die Wahrscheinlichkeit, dass
  die Eindeutigkeitsmarge reißt, und senkt damit die Trefferquote des
  Pick-Gates. Die Dedup-Stufe wirkt gegen, die tatsächliche Quote muss nach dem
  Umbau neu gemessen werden.
- **Der Referenzlauf nutzte `gemma4:e2b`.** Ob die Gate-Entscheidungen auch
  gegen `nemotron-cascade-2` deckungsgleich sind, ist ungeprüft — dort ist eher
  zu erwarten, dass das Modell seltener danebenliegt und die Gates entsprechend
  weniger Fehler ausbügeln.
- **Parallelausgaben derselben Zeitschrift sind ein blinder Fleck.** Der Fall
  Winter/Baskerville (4.4) zeigt: BISE und WIRTSCHAFTSINFORMATIK publizieren
  denselben Artikel unter eigener Bandzählung. Jede Regel, die Feldabweichungen
  gegen *einen* gefundenen Datensatz bewertet, wird solche Fälle als Abweichung
  führen. Mit der hier gewählten Policy ist das harmlos (Status bleibt
  `verified`, es entsteht nur ein Hinweis) — eine schärfere Regel wäre es nicht.
- **`xml.etree.ElementTree` parst die arXiv-Antwort** und ist laut
  Python-Doku anfällig für Entity-Expansion-DoS. arXiv ist eine vertrauenswürdige
  HTTPS-Gegenstelle, das Risiko damit gering — als Härtung notiert, nicht Teil
  dieser Spec.

---

## 10. Reihenfolge der Umsetzung

1. `services/candidate_match.py` + Tests (Grundlage für 2 und 3)
2. Pick-Gate in `title_search_workflow` + Config-Schalter
3. Classify-Gate härten (`authors_match`, `html.unescape`, Volume-Policy)
4. Quellen: arXiv-Quoting, S2-Gating, `_S2_MIN_INTERVAL`
5. `services/timing.py` + `label` in `llm_json_call` + Report-Ausweis
6. Referenzlauf gegen die Baseline aus Abschnitt 1
