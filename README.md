# Referenzprüfer

Lokal lauffähige Web-App zur automatisierten Prüfung von Literaturangaben in
wissenschaftlichen Abschlussarbeiten. `.docx` hochladen → Referenzen extrahieren
→ gegen öffentliche Metadaten-APIs (CrossRef etc.) prüfen → Bericht erhalten.

Kein Cloud-LLM, keine API-Keys.

## Voraussetzungen

- Python 3.11+
- [Ollama](https://ollama.com/) oder vLLM mit OpenAI-kompatibler API auf
  `http://localhost:11434/v1`
- Ein lokales Chat-Modell. Empfehlungen:
  - **Prod**: `qwen2.5:32b` (≈ 20 GB VRAM)
  - **Dev**: `gemma3:4b` o. ä. (≈ 4–6 GB VRAM)

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS
pip install -r requirements.txt
```

## Konfiguration (Umgebungsvariablen)

Alle Werte haben Defaults — anpassen nur, wenn dein Setup abweicht.

| Variable                  | Default                          | Zweck                                                |
| ------------------------- | -------------------------------- | ---------------------------------------------------- |
| `LLM_BASE_URL`            | `http://localhost:11434/v1`      | OpenAI-kompatibler LLM-Endpoint                      |
| `LLM_MODEL`               | `qwen2.5:32b`                    | Modellname (in Ollama registriert / vLLM geladen)    |
| `LLM_TEMPERATURE`         | `0.0`                            | 0.0 für reproduzierbare Extraktion                   |
| `LLM_API_KEY`             | `not-needed`                     | Manche OpenAI-Clients verlangen *irgendeinen* Wert    |
| `FUZZY_MATCH_THRESHOLD`   | `0.75`                           | Konfidenzschwelle (relevant ab Titel-Workflow)       |
| `MAX_API_RETRIES`         | `3`                              | Wiederholungen pro externer API-Anfrage              |
| `API_TIMEOUT_SECONDS`     | `10`                             | HTTP-Timeout für Metadaten-APIs                      |
| `LLM_JSON_MAX_RETRIES`    | `2`                              | Wiederholungen bei kaputtem LLM-JSON-Output          |
| `CHECKPOINT_DB_PATH`      | `checkpoints.db`                 | SQLite-Datei für LangGraph-Checkpoints               |
| `UPLOAD_DIR`              | `uploads`                        | Zwischenablage für hochgeladene Dateien              |

Beispiel für die Dev-Maschine (PowerShell):

```powershell
$env:LLM_MODEL = "gemma3:4b"
uvicorn main:app --reload
```

## Starten

```bash
uvicorn main:app --reload
```

Browser auf <http://localhost:8000> öffnen, `.docx` hochladen.

## Aktueller Stand (MVP)

- ✅ DOCX-Parser mit Heading- und Heuristik-Fallback
- ✅ LLM-Referenzextraktion (mit JSON-Retry-Logik)
- ✅ DOI-Workflow gegen CrossRef
- ✅ URL-Workflow (Open Graph + Schema.org JSON-LD + Highwire `citation_*` + Dublin Core)
- ✅ Titel-Such-Workflow (Semantic Scholar + OpenAlex + arXiv parallel; LLM wählt besten Treffer)
- ✅ LLM-basierte Klassifikation (`verified` / `mismatch` / `not_found` / `skipped`)
- ✅ HTMX-Polling für Fortschrittsanzeige
- ✅ SQLite-Checkpointer (Lauf wiederherstellbar)
- ✅ Markdown-Download des Berichts (`/report/{id}/download`)
- ⏳ Weitere End-to-End-Tests (siehe [docs/E2E_TESTS.md](docs/E2E_TESTS.md))

Nur Quellen ohne DOI, URL **und** Titel werden mit Status `skipped` markiert
(passiert in der Praxis selten — meist wenn der LLM-Extraktor an einer
ungewöhnlich formatierten Zeile scheitert).

## Bekannte Einschränkungen

- **Single-process**: Job-Status liegt in einem Prozess-Dictionary.
  Mit `uvicorn --workers > 1` siehst du nur die Jobs deines aktuellen Workers.
  Für lokalen Einzelgebrauch unproblematisch.
- **HTMX über CDN**: `templates/base.html` lädt htmx von `unpkg.com`. Für
  vollständig offline-fähigen Betrieb die Datei nach `static/` kopieren und
  den `<script>`-Tag anpassen.
- **Kleine Modelle (≤ 4B Parameter)** sind weniger zuverlässig beim
  JSON-Parsing. Wenn die Extraktion flackert: größeres Modell auf der
  Prod-Maschine versuchen.

## Architektur in 30 Sekunden

```
docx Upload  →  parse_docx  →  extract_references (LLM)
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
FastAPI-Route streamt mit `graph.astream(..., stream_mode="values")` und
schreibt `current_index` und aktuellen Referenz-Titel in einen In-Memory-
Job-Speicher, den HTMX alle 2 s pollt.
