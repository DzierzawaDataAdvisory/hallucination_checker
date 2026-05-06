# Spezifikation: Akademische Referenzprüfung mit lokalem LLM

## Kontext & Ziel

Baue eine lokal lauffähige Web-Applikation zur automatisierten Prüfung von
Literaturangaben in wissenschaftlichen Abschlussarbeiten. Ein Nutzer lädt eine
`.docx`-Datei hoch. Die App extrahiert alle Literaturangaben, prüft sie über
definierte Workflows gegen öffentliche Metadaten-APIs und erstellt einen
strukturierten Verifikationsbericht.

Das LLM läuft lokal via **vLLM** (OpenAI-kompatibler API-Server) oder
**Ollama**. Die Verifikationslogik wird als **LangGraph**-Graph umgesetzt.
Das Frontend ist eine schlanke Web-UI auf Basis von **FastAPI + Jinja2 + HTMX**.
Kein React, kein Build-Step – alles serverseitig gerendert.

---

## Tech-Stack (alle Versionen explizit pinnen in requirements.txt)

```
Python              >= 3.11
fastapi
uvicorn[standard]
python-docx
langgraph           >= 0.2
langchain-openai    # für OpenAI-kompatibler lokaler LLM-Endpoint
httpx               # async HTTP für externe APIs
jinja2
python-multipart    # für Datei-Upload in FastAPI
pydantic            >= 2.0
aiosqlite           # für LangGraph SQLite-Checkpointer
```

Keine Cloud-LLM-Abhängigkeit. Kein LangSmith-Tracing in der Standardkonfiguration.

---

## Projektstruktur

```
referenzpruefung/
├── main.py                  # FastAPI-App, Routen
├── config.py                # Konfiguration (LLM-URL, Modellname, Schwellwerte)
├── graph/
│   ├── __init__.py
│   ├── state.py             # LangGraph State-Schema
│   ├── nodes.py             # Alle Graph-Knoten als Funktionen
│   ├── workflows.py         # Die drei Verifikations-Workflows als Subgraphen
│   └── graph.py             # Haupt-Graph-Aufbau und Kompilierung
├── services/
│   ├── docx_parser.py       # DOCX einlesen, Literaturverzeichnis extrahieren
│   ├── external_apis.py     # doi.org, Semantic Scholar, OpenAlex, arXiv
│   └── report.py            # Berichts-Generierung (Markdown + HTML)
├── templates/
│   ├── base.html
│   ├── index.html           # Upload-Seite
│   └── report.html          # Ergebnis-Ansicht
├── static/
│   └── style.css
├── requirements.txt
└── README.md
```

---

## Konfiguration (config.py)

```python
LLM_BASE_URL = "http://localhost:11434/v1"  # Ollama oder vLLM
LLM_MODEL    = "qwen2.5:32b"               # Modellname wie in Ollama registriert
LLM_TEMPERATURE = 0.0                       # Deterministische Ausgaben für Extraktion

# Verifikations-Schwellwerte
FUZZY_MATCH_THRESHOLD   = 0.75   # Mindest-Konfidenz bei Titelsuche
MAX_API_RETRIES         = 3
API_TIMEOUT_SECONDS     = 10

# Externe APIs (alle ohne API-Key nutzbar)
DOI_API_URL             = "https://doi.org/{doi}"
CROSSREF_API_URL        = "https://api.crossref.org/works/{doi}"
SEMANTIC_SCHOLAR_URL    = "https://api.semanticscholar.org/graph/v1/paper/search"
OPENALEX_URL            = "https://api.openalex.org/works"
ARXIV_URL               = "http://export.arxiv.org/api/query"
```

---

## Datenmodell (graph/state.py)

```python
from typing import TypedDict, Literal, Optional
from pydantic import BaseModel

class Reference(BaseModel):
    """Eine einzelne Literaturangabe, wie aus dem Dokument extrahiert."""
    raw_text: str                          # Original-Zitationstext
    authors: list[str]
    title: Optional[str]
    year: Optional[int]
    doi: Optional[str]
    url: Optional[str]
    journal: Optional[str]
    volume: Optional[str]
    pages: Optional[str]
    publisher: Optional[str]
    isbn: Optional[str]
    ref_type: Literal["article", "book", "website", "conference", "unknown"]

class VerificationResult(BaseModel):
    """Ergebnis der Prüfung einer einzelnen Referenz."""
    reference: Reference
    status: Literal["verified", "mismatch", "not_found", "skipped"]
    confidence: float                      # 0.0 – 1.0
    workflow_used: Literal["doi", "url", "title_search", "none"]
    found_metadata: Optional[dict]         # Rohdaten aus der API
    discrepancies: list[str]               # z.B. ["Jahreszahl falsch: 2019 vs. 2021"]
    reasoning: str                         # LLM-Begründung in natürlicher Sprache

class GraphState(TypedDict):
    """Globaler State des LangGraph-Graphen."""
    docx_path: str
    raw_references: list[Reference]
    results: list[VerificationResult]
    current_index: int
    errors: list[str]
```

---

## LangGraph Graph-Architektur (graph/graph.py)

Der Haupt-Graph verarbeitet alle Referenzen sequenziell (mit optionaler
Parallelisierung via `Send()`-API). Jeder Knoten ist eine reine Funktion –
kein Klassen-Overhead.

```
START
  │
  ▼
[parse_docx]          → Dokument einlesen, Seiten nach Literaturverzeichnis durchsuchen
  │
  ▼
[extract_references]  → LLM extrahiert strukturiertes JSON aller Referenzen
  │
  ▼
[route_per_reference] → Schleife über alle Referenzen, ruft verify_one auf
  │
  ▼ (für jede Referenz)
[verification_router] → Entscheidet Workflow anhand DOI / URL / Fallback
  │
  ├─ DOI vorhanden    → [workflow_doi]
  ├─ URL vorhanden    → [workflow_url]
  └─ keines davon     → [workflow_title_search]
  │
  ▼
[classify_result]     → LLM bewertet Übereinstimmung, setzt Status + Begründung
  │
  ▼
[aggregate_results]   → Alle Ergebnisse zusammenführen
  │
  ▼
[generate_report]     → Markdown + HTML-Bericht erstellen
  │
  ▼
END
```

### Graph-Aufbau (Pseudocode-Skizze):

```python
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.aiosqlite import AsyncSqliteSaver

builder = StateGraph(GraphState)
builder.add_node("parse_docx",          nodes.parse_docx)
builder.add_node("extract_references",  nodes.extract_references)
builder.add_node("verification_router", nodes.verification_router)
builder.add_node("workflow_doi",        workflows.doi_workflow)
builder.add_node("workflow_url",        workflows.url_workflow)
builder.add_node("workflow_title",      workflows.title_search_workflow)
builder.add_node("classify_result",     nodes.classify_result)
builder.add_node("aggregate_results",   nodes.aggregate_results)
builder.add_node("generate_report",     nodes.generate_report)

builder.add_edge(START,                   "parse_docx")
builder.add_edge("parse_docx",            "extract_references")
builder.add_edge("extract_references",    "verification_router")
builder.add_conditional_edges(
    "verification_router",
    nodes.route_decision,              # gibt "doi" | "url" | "title" zurück
    {"doi": "workflow_doi", "url": "workflow_url", "title": "workflow_title"}
)
for wf in ["workflow_doi", "workflow_url", "workflow_title"]:
    builder.add_edge(wf, "classify_result")
builder.add_edge("classify_result",       "verification_router")  # zurück für nächste Quelle, oder zu aggregate
builder.add_edge("aggregate_results",     "generate_report")
builder.add_edge("generate_report",       END)

memory = AsyncSqliteSaver.from_conn_string("checkpoints.db")
graph  = builder.compile(checkpointer=memory)
```

> Hinweis: Die Schleife „zurück zu verification_router" muss über eine
> Bedingung in `route_decision` gesteuert werden: solange `current_index <
> len(raw_references)`, weiter iterieren; sonst zu `aggregate_results`.

---

## Die drei Verifikations-Workflows (graph/workflows.py)

### Workflow A – DOI (Priorität 1)

```
1. GET https://doi.org/{doi}  (Accept: application/json)
   → liefert normierte CrossRef-Metadaten
   Fallback: GET https://api.crossref.org/works/{doi}

2. Felder extrahieren: title, author[].family, published.date-parts, container-title

3. LLM-Prompt (strukturiert, JSON-Output):
   "Vergleiche die angegebene Referenz mit den API-Metadaten.
    Prüfe: Autoren, Titel (semantisch, nicht zeichengenau), Jahr, Zeitschrift.
    Gib zurück: { match: bool, discrepancies: [...], confidence: 0.0–1.0 }"

4. Ergebnis → classify_result
```

### Workflow B – URL / Handle (Priorität 2, wenn kein DOI)

```
1. URL abrufen (httpx, Timeout 10s, max 3 Versuche)
   → HTML parsen: <title>, Open-Graph-Tags (og:title, og:author, og:published_time),
     Schema.org-JSON-LD falls vorhanden

2. LLM bewertet: Stimmt die Seite mit der angegebenen Quelle überein?
   Gibt confidence + discrepancies zurück.

3. Ergebnis → classify_result
```

### Workflow C – Titelsuche (Fallback, wenn kein DOI und keine URL)

```
1. Parallel (asyncio.gather):
   a) Semantic Scholar:
      GET /paper/search?query={title}&fields=title,authors,year,externalIds
      → Top-3 Treffer
   b) OpenAlex:
      GET /works?filter=title.search:{title}&per-page=3
      → Top-3 Treffer
   c) arXiv (nur wenn Kontext wissenschaftlich):
      GET /api/query?search_query=ti:{title}&max_results=3

2. Alle Treffer (max. 9) dem LLM übergeben:
   "Welcher Treffer passt am besten zur angegebenen Referenz?
    Gib zurück: { best_match_index: int|null, confidence: 0.0–1.0,
                  discrepancies: [...], reasoning: str }"

3. confidence < FUZZY_MATCH_THRESHOLD → status = "not_found"
   confidence >= FUZZY_MATCH_THRESHOLD → status = "verified" oder "mismatch"

4. Ergebnis → classify_result
```

---

## LLM-Knoten (graph/nodes.py)

### Referenz-Extraktion (extract_references)

System-Prompt:
```
Du bist ein präziser Bibliografie-Parser.
Antworte AUSSCHLIESSLICH mit einem JSON-Array.
Kein erklärender Text, keine Markdown-Blöcke.
```

User-Prompt:
```
Extrahiere alle Literaturangaben aus folgendem Text.
Für jede Angabe erzeuge ein Objekt mit den Feldern:
raw_text, authors (Liste), title, year, doi, url,
journal, volume, pages, publisher, isbn, ref_type.
Setze unbekannte Felder auf null.

TEXT:
{literaturverzeichnis_text}
```

### Ergebnis-Klassifikation (classify_result)

System-Prompt:
```
Du bist ein akademischer Qualitätsprüfer.
Antworte AUSSCHLIESSLICH mit JSON.
```

User-Prompt:
```
Referenz laut Dokument:
{reference_json}

Gefundene Metadaten (API):
{found_metadata_json}

Aufgedeckte Abweichungen:
{discrepancies_list}

Konfidenz der Suche: {confidence}

Klassifiziere das Ergebnis:
- status: "verified" | "mismatch" | "not_found"
- final_confidence: float
- reasoning: ein Satz auf Deutsch, der das Ergebnis erklärt
Antworte als: { "status": ..., "final_confidence": ..., "reasoning": ... }
```

---

## DOCX-Parser (services/docx_parser.py)

```python
import re
from docx import Document

SECTION_KEYWORDS = [
    "literaturverzeichnis", "quellenverzeichnis", "references",
    "bibliography", "literatur", "quellen"
]

def extract_literature_section(path: str) -> str:
    """
    Liest die DOCX und gibt den Text ab dem Literaturverzeichnis zurück.
    Strategie:
    1. Suche Heading-Absätze, deren Text einem SECTION_KEYWORD entspricht.
    2. Gib alles danach bis Dokumentende zurück.
    3. Fallback: Suche nach dem letzten Abschnitt mit > 5 Absätzen,
       die mit [1], (1), Author, Jahr-Muster beginnen.
    """
    doc = Document(path)
    paragraphs = [p.text.strip() for p in doc.paragraphs]
    
    start_idx = None
    for i, text in enumerate(paragraphs):
        if any(kw in text.lower() for kw in SECTION_KEYWORDS):
            start_idx = i + 1
            break
    
    if start_idx is None:
        # Fallback: Regex-Suche nach typischen Zitierstilen
        ref_pattern = re.compile(
            r"^(\[?\d+\]?\.?\s+[A-ZÄÖÜ]|[A-ZÄÖÜ][a-z]+,\s+[A-Z]\.)"
        )
        for i, text in enumerate(paragraphs):
            if ref_pattern.match(text):
                start_idx = i
                break
    
    if start_idx is None:
        raise ValueError("Kein Literaturverzeichnis gefunden.")
    
    return "\n".join(paragraphs[start_idx:])
```

---

## Web-UI (FastAPI + HTMX)

### Routen (main.py)

```
GET  /                → Upload-Formular anzeigen
POST /verify          → DOCX entgegennehmen, Graph starten,
                        Job-ID zurückgeben, Polling-URL anzeigen
GET  /status/{job_id} → HTMX-Polling: Fortschrittsbalken + aktuelle Referenz
GET  /report/{job_id} → Fertigen Bericht anzeigen (HTML)
GET  /report/{job_id}/download → Markdown-Download
```

### index.html

- Drag-and-Drop-Upload für `.docx`
- Nach Upload: HTMX pollt `/status/{job_id}` alle 2 Sekunden
- Fortschrittsanzeige: "Prüfe Referenz 7 von 42: Müller et al. (2019)…"
- Kein Page-Reload, alles via HTMX-Swap

### report.html

Strukturierter Bericht mit:

**Zusammenfassung oben:**
```
Geprüft: 42 Quellen
✓ Verifiziert:    31 (74 %)
⚠ Abweichungen:    6 (14 %)
✗ Nicht gefunden:  5 (12 %)
```

**Detailtabelle (eine Zeile pro Referenz):**
| Status | Autor(en) | Titel (gekürzt) | Jahr | Workflow | Abweichungen | Begründung |
|--------|-----------|-----------------|------|----------|--------------|------------|
| ✓ | … | … | … | DOI | – | Alle Felder übereinstimmend |
| ⚠ | … | … | … | Titelsuche | Jahr: 2019 vs. 2021 | … |
| ✗ | … | … | … | Titelsuche | – | Kein passender Treffer gefunden |

- Zeilen mit `⚠` und `✗` sind rot/orange hinterlegt
- Jede Zeile aufklappbar (Details + original `raw_text`)
- Download-Button: Markdown-Report

---

## Fehlerbehandlung

- API-Timeout oder HTTP-Fehler: Retry bis `MAX_API_RETRIES`, dann `status = "skipped"` mit Fehlermeldung im Bericht
- LLM gibt kein valides JSON zurück: Retry mit expliziterem Prompt (max. 2×), dann `status = "skipped"`
- Kein Literaturverzeichnis gefunden: Fehlermeldung in der UI, kein Graph-Start
- DOCX beschädigt oder kein Text: Fehlermeldung in der UI

---

## Externe API-Hinweise

Alle APIs sind ohne Registrierung nutzbar. Empfohlene HTTP-Header setzen:
```
User-Agent: "ReferenzPruefer/1.0 (lokale Abschlussarbeitspruefung)"
```
Für Semantic Scholar gilt ein Rate-Limit von 100 Anfragen/5 Min ohne API-Key.
Requests auf 1–2 pro Sekunde drosseln (`asyncio.sleep(0.5)` zwischen Anfragen).

---

## README.md (minimal)

Das README soll enthalten:
1. Voraussetzungen (Python 3.11+, Ollama oder vLLM installiert und Modell geladen)
2. Installation: `pip install -r requirements.txt`
3. Starten: `uvicorn main:app --reload`
4. Konfiguration: Welche Zeilen in `config.py` anpassen (LLM_BASE_URL, LLM_MODEL)
5. Welches Modell empfohlen wird und warum (Qwen2.5:32b für 32 GB VRAM)

---

## Wichtige Implementierungshinweise für Claude Code

1. **Alle LLM-Aufrufe mit `temperature=0.0`** – Reproduzierbarkeit ist wichtiger als Kreativität
2. **JSON-Output immer mit Pydantic validieren** – nie blind `json.loads()` ohne try/except
3. **Kein Streaming im MVP** – erst nach stabilem JSON-Parsing implementieren
4. **SQLite-Checkpointer aktivieren** – damit kann ein langer Lauf bei Fehler fortgesetzt werden
5. **Parallele API-Calls in Workflow C** via `asyncio.gather()` – spart bei 40+ Quellen viel Zeit
6. **HTMX für Polling** – kein WebSocket, kein JavaScript-Framework notwendig
7. **Fortschritt im State speichern** – `current_index` im GraphState hochzählen, damit die UI ihn abrufen kann
8. **Kein Embedding, kein Vektorstore** – alles über Prompts und strukturierte API-Antworten
