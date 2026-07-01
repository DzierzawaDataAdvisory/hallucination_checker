# Referenzprüfer

Lokal lauffähige Web-App zur automatisierten Prüfung von Literaturangaben in
wissenschaftlichen Abschlussarbeiten. `.docx` oder `.pdf` hochladen →
Literaturverzeichnis finden → Referenzen mit lokalem LLM extrahieren → jede
Quelle gegen öffentliche Metadaten-APIs (CrossRef, Semantic Scholar, OpenAlex,
arXiv) prüfen → strukturierten Bericht erhalten.

Kein Cloud-LLM, keine API-Keys, keine Embeddings, kein Vector Store.

## Voraussetzungen

- Python 3.11+
- [Ollama](https://ollama.com/) oder vLLM mit OpenAI-kompatibler API auf
  `http://localhost:11434/v1`
- Ein lokales Chat-Modell (bereits gepullt / geladen). Empfehlungen:
  - **Prod**: `nemotron-cascade-2` (30B MoE / 3B aktiv, 256K Kontext, ≈ 24 GB
    VRAM — passt auf eine ADA-Klasse-GPU). Läuft im Thinking- oder
    Instruct-Modus; `graph/llm.py` entfernt `<think>`-Blöcke, damit das
    JSON-Parsing in beiden Fällen funktioniert (Instruct-Modus ist für den
    Durchsatz vorzuziehen).
  - **Dev**: kleines Modell wie `gemma3:4b` / `gemma4:e2b` (≈ 4–8 GB VRAM),
    per `LLM_MODEL` überschrieben. Kleine Modelle (≤ 4B) sind beim JSON-Parsing
    weniger zuverlässig — siehe Einschränkungen.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS
pip install -r requirements.txt         # Laufzeit
# pip install -r requirements-dev.txt   # Laufzeit + pytest
```

`pymupdf4llm` (für die alternative PDF-Engine `PDF_PARSER=md`) steht in
`requirements.txt`, wird aber erst *lazy* importiert, wenn die Engine
tatsächlich läuft — sie zieht `numpy`/`onnxruntime` nach.

## Konfiguration (Umgebungsvariablen)

Alle Werte haben Defaults — anpassen nur, wenn dein Setup abweicht.

| Variable                  | Default                          | Zweck                                                |
| ------------------------- | -------------------------------- | ---------------------------------------------------- |
| `LLM_BASE_URL`            | `http://localhost:11434/v1`      | OpenAI-kompatibler LLM-Endpoint                      |
| `LLM_MODEL`               | `nemotron-cascade-2`             | Modellname (in Ollama registriert / vLLM geladen)    |
| `LLM_TEMPERATURE`         | `0.0`                            | 0.0 für reproduzierbare Extraktion/Klassifikation    |
| `LLM_API_KEY`             | `not-needed`                     | Manche OpenAI-Clients verlangen *irgendeinen* Wert   |
| `LLM_JSON_MAX_RETRIES`    | `2`                              | Wiederholungen bei kaputtem LLM-JSON-Output          |
| `FUZZY_MATCH_THRESHOLD`   | `0.75`                           | Konfidenzschwelle (relevant ab Titel-Workflow)       |
| `MAX_API_RETRIES`         | `3`                              | Wiederholungen pro externer API-Anfrage              |
| `API_TIMEOUT_SECONDS`     | `10`                             | HTTP-Timeout für Metadaten-APIs                      |
| `PDF_PARSER`              | `text`                           | PDF-Engine: `text` (PyMuPDF) oder `md` (PyMuPDF4LLM) |
| `CHECKPOINT_DB_PATH`      | `checkpoints.db`                 | SQLite-Datei für LangGraph-Checkpoints               |
| `UPLOAD_DIR`              | `uploads`                        | Zwischenablage für hochgeladene Dateien              |
| `MAX_UPLOAD_BYTES`        | `52428800` (50 MB)               | Obergrenze für Uploads                               |
| `MAX_URL_RESPONSE_BYTES`  | `5242880` (5 MB)                 | Obergrenze pro gescrapter HTML-Landingpage           |
| `JOB_RETENTION_HOURS`     | `24`                             | Aufbewahrung fertiger Jobs im In-Memory-Speicher     |
| `MAX_JOBS_RETAINED`       | `50`                             | Absolute LRU-Obergrenze für gehaltene Jobs           |
| `LOG_LEVEL`               | `INFO`                           | Root-Log-Level                                       |

Beispiel für die Dev-Maschine (PowerShell):

```powershell
$env:LLM_MODEL = "gemma3:4b"
uvicorn main:app --reload
```

## Starten

```bash
uvicorn main:app --reload
```

Browser auf <http://localhost:8000> öffnen, `.docx`- oder `.pdf`-Datei hochladen.
Der Fortschritt wird per HTMX-Polling angezeigt; am Ende erscheint der Bericht,
den du zusätzlich als Markdown herunterladen kannst.

## PDF-Extraktion (zwei Engines, ein Vertrag)

Für PDFs gibt es zwei austauschbare Extraktoren mit identischer Schnittstelle
(`extract_literature_section(path) -> str`); die Wahl steuert `PDF_PARSER`:

- `text` (Default) — `services/pdf_parser.py`, PyMuPDFs Text-Layer in
  Lesereihenfolge. Adjazenz-basierte Bereinigung entfernt Kopfzeilen und
  Seitenzahlen, erhält aber Seitenzahlen im Lesefluss (z. B. das „444“ eines
  umgebrochenen Bereichs „S. 436–444“).
- `md` — `services/pdf_parser_md.py`, PyMuPDF4LLM strukturiertes Markdown,
  zurück auf einfache Zeilen geflacht. Reflowt umgebrochene Zitate auf je eine
  Zeile (gut für den Extraktor), kann aber echte Binde­striche schlucken.

`PDF_PARSER` wird im `run_config_snapshot` mitgeschrieben, sodass ein Bericht
festhält, welche Engine ihn erzeugt hat. Zwei Engines an einer Datei
vergleichen:

```bash
.venv\Scripts\python.exe scripts\compare_pdf_parsers.py thesis.pdf
PDF_PARSER=md uvicorn main:app --reload   # App auf der md-Engine laufen lassen
```

Eingescannte / reine Bild-PDFs (ohne Text-Layer) werden nicht unterstützt —
sie werden erkannt und mit klarer Fehlermeldung abgelehnt (kein OCR).

## Aktueller Stand

- ✅ DOCX-Parser (Heading-Match + Heuristik-Fallback für zitatförmige Absätze)
- ✅ PDF-Parser mit zwei austauschbaren Engines (`text` / `md`, A/B-vergleichbar)
- ✅ LLM-Referenzextraktion (mit JSON-Retry-Logik, Pydantic-validiert)
- ✅ DOI-Workflow gegen CrossRef
- ✅ URL-Workflow (Open Graph + Schema.org JSON-LD + Highwire `citation_*` + Dublin Core)
- ✅ Titel-Such-Workflow (Semantic Scholar + OpenAlex + arXiv parallel; LLM wählt besten Treffer)
- ✅ LLM-basierte Klassifikation (`verified` / `mismatch` / `not_found` / `skipped`)
- ✅ HTMX-Polling für Fortschrittsanzeige
- ✅ SQLite-Checkpointer (Lauf wiederherstellbar)
- ✅ Markdown-Download des Berichts (`/report/{id}/download`)
- ✅ pytest-Suite (184 Tests, ~3 s)
- 🚧 Gutachten-Ausfüller (Stufe 1): `services/gutachten_filler.py` befüllt eine
  Word-Vorlage aus extrahierten Feldern — eigenständiges Modul, noch nicht an
  Graph/Web-App angebunden.
- ⏳ End-to-End-Tests (siehe [docs/E2E_TESTS.md](docs/E2E_TESTS.md))

Nur Quellen ohne DOI, URL **und** Titel werden mit Status `skipped` markiert
(passiert in der Praxis selten — meist wenn der LLM-Extraktor an einer
ungewöhnlich formatierten Zeile scheitert).

## Tests

```bash
pytest                                  # gesamte Suite (184 Tests, ~3 s)
pytest -k docx                          # Teilmenge per Name
pytest tests/test_url_fetcher.py -v     # eine Datei, ausführlich
```

## Bekannte Einschränkungen

- **Single-process**: Job-Status liegt in einem Prozess-Dictionary.
  Mit `uvicorn --workers > 1` siehst du nur die Jobs deines aktuellen Workers.
  Für lokalen Einzelgebrauch unproblematisch.
- **Frontend-Assets über CDN**: `templates/base.html` lädt Tailwind, daisyUI
  (jsDelivr) und htmx (unpkg). Für vollständig offline-fähigen Betrieb die
  Dateien nach `static/` kopieren und die `<script>`/`<link>`-Tags anpassen.
- **Kleine Modelle (≤ 4B Parameter)** sind weniger zuverlässig beim
  JSON-Parsing. Wenn die Extraktion flackert: größeres Modell auf der
  Prod-Maschine versuchen.
- **Keine OCR**: eingescannte PDFs ohne Text-Layer werden abgelehnt, nicht
  gelesen.

## Architektur in 30 Sekunden

```
docx/pdf Upload  →  parse_docx (dispatch nach Endung)  →  extract_references (LLM)
                                       ↓
              ┌─────────── verification_router ←─────────────┐
              │                    ↓                         │
              │    route_decision: doi | url | title | skip | done
              │       ↓       ↓        ↓          ↓      ↓   │
              │ workflow_doi workflow_url workflow_title skip_node aggregate
              │ (CrossRef)  (HTML scrape) (S2+OpenAlex+arXiv,  │      ↓
              │      ↓           ↓         LLM picks best)     │   Bericht
              │      └──────→ classify_result ──────────────────┘
              │                (LLM compare)
              └────────────────────┘
```

Der State (`graph/state.py`) trägt `current_index` durch die Schleife. Die
FastAPI-Route streamt mit `graph.astream(..., stream_mode=["values","updates"])`
und schreibt `current_index`, aktuellen Referenz-Titel und Phasen-Label in einen
In-Memory-Job-Speicher, den HTMX alle 2 s pollt.
