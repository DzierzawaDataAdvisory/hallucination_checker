# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository status

Implementation in progress. [SPEC_referenzpruefung.md](SPEC_referenzpruefung.md) is the original design spec (German); the code intentionally diverges from it in places — see "Deviations from spec" below. Code lives at the repo root (not in a `referenzpruefung/` subdir), so `uvicorn main:app` works without a parent package.

**What's done:** DOCX parser, PDF parser (two interchangeable engines — see Architecture), LLM extraction with JSON-retry, DOI workflow (CrossRef), URL workflow (OG / JSON-LD / Highwire `citation_*` / Dublin Core), title-search workflow (Semantic Scholar + OpenAlex + arXiv parallel; workflow-internal LLM picks best of up to 9 candidates), `classify_result`, FastAPI app with HTMX polling, AsyncSqliteSaver checkpointer, Markdown-download of the report (`/report/{id}/download`), 184-test pytest suite.

**What's not done:** end-to-end tests (see [docs/E2E_TESTS.md](docs/E2E_TESTS.md) for the planned list). The Gutachten filler ([services/gutachten_filler.py](services/gutachten_filler.py), [graph/gutachten_state.py](graph/gutachten_state.py)) is a standalone Stufe-1 module — it fills a Word template from `GutachtenField`s but is not yet wired into the graph or the web app.

User-facing strings (UI, report, error messages) are German. Code identifiers and comments stay English; only display text is German.

## Domain in one paragraph

Local web app to verify bibliographies in academic theses. User uploads a `.docx` or `.pdf`; the app extracts citations with a local LLM, then verifies each one against public metadata APIs (CrossRef/DOI, Semantic Scholar, OpenAlex, arXiv) through one of three workflows, and returns a structured report. No cloud LLMs, no API keys, no embeddings, no vector store.

## Architecture (the parts that span files)

- **LangGraph state machine** drives verification. Single `GraphState` TypedDict ([graph/state.py](graph/state.py)) carries `raw_references`, `results`, `current_index`, and a per-iteration `pending: Pending` slot the workflows write to. `results` and `errors` use `Annotated[list, operator.add]` reducers — nodes return `{"results": [r]}` to append.
- **Four routing destinations, strict priority**: DOI (`workflow_doi` → CrossRef) → URL (`workflow_url` → HTML scrape) → title-search (`workflow_title` → S2 + OpenAlex + arXiv parallel) → `skip_node` (only for refs with none of those three fields, which should be rare). The router is a no-op node; routing happens in the conditional edge keyed on `route_decision` ([graph/nodes.py:67-77](graph/nodes.py#L67-L77)).
- **The LLM has three call sites**: (1) `extract_references` parses bibliography text into `list[Reference]`; (2) `title_search_workflow._pick_best_candidate` picks the best of up to 9 search hits (workflow-internal — necessary because the "rank N candidates" task is structurally different from the "compare two metadata blobs" task); (3) `classify_result` compares the chosen reference against the workflow's `pending.found_metadata` and emits the final status. DOI and URL workflows are pure Python + HTTP — only title-search has its own LLM step.
- **`pending.found_metadata` is the unified workflow-output contract.** Both DOI and URL workflows produce the same flat shape (`title`, `authors`, `year`, `publisher`, `container_title`, `doi`, `url`, `type`); `classify_result` doesn't need to know which workflow ran. New workflows must conform to this shape.
- **HTMX polling, not WebSockets.** Browser polls `/status/{job_id}/fragment` every 2s. `_run_graph_job` ([main.py](main.py)) consumes `graph.astream(stream_mode=["values", "updates"])` — `values` snapshots drive `current_index` + current ref title, `updates` names the node that just ran for the German phase label — and writes both into a process-local `app.state.jobs` dict. On completion, the fragment endpoint sets `HX-Redirect` to navigate to `/report/{job_id}`.
- **AsyncSqliteSaver checkpointer** (`checkpoints.db`) is bound to the FastAPI lifespan in [main.py](main.py) — `aiosqlite.connect(...)` + `AsyncSqliteSaver(conn).setup()` rather than the spec's `from_conn_string` context manager (the latter doesn't fit cleanly with FastAPI's lifespan).
- **Two interchangeable PDF extraction engines, one contract.** [services/document_parser.py](services/document_parser.py) dispatches `.pdf` by the `PDF_PARSER` env var to one of two parsers that expose the *same* `extract_literature_section(path) -> str`: `text` (default) → [services/pdf_parser.py](services/pdf_parser.py), PyMuPDF's plain reading-order text layer; `md` → [services/pdf_parser_md.py](services/pdf_parser_md.py), PyMuPDF4LLM structured Markdown flattened back to plain lines. Both share the downstream `find_literature_section` + `_clean_bibliography_body`, so the engine is the *only* variable — this is a deliberate A/B setup (`PDF_PARSER` is recorded in `run_config_snapshot`). The `md` engine reflows wrapped citations onto one line each (good for the extractor) but its de-hyphenation can drop real compound hyphens, and it emits inline HTML (`<u>`, `<mark>`) that the flattener strips. `pymupdf4llm` is an optional dep (pulls numpy/onnxruntime) — imported lazily so it only loads when `PDF_PARSER=md` actually runs.

## Non-obvious implementation rules (from the spec)

- All LLM calls use `temperature=0.0`. Reproducibility > creativity for both extraction and classification.
- Every LLM JSON response must be Pydantic-validated. Never `json.loads` raw output without a try/except + retry-with-stricter-prompt path (max 2 retries → status `skipped`).
- LLM prompts force "JSON only, no markdown fences, no prose" — keep it that way; the parser depends on it.
- Throttle Semantic Scholar to 1–2 req/s (`asyncio.sleep(0.5)`) — it has a 100/5min rate limit without a key.
- Always send `User-Agent: "ReferenzPruefer/1.0 (lokale Abschlussarbeitspruefung)"` on outbound API calls.
- API failures retry up to `MAX_API_RETRIES` (3), then the result is `skipped` (not an exception that aborts the run).
- LLM endpoint is OpenAI-compatible (`http://localhost:11434/v1` for Ollama, vLLM also works) — use `langchain-openai`, not the Ollama-native client.

## Deviations from spec — read before editing

- **Code at repo root**, not under `referenzpruefung/`. `from graph.x import ...` and `from services.y import ...` work without a parent package.
- **Modern LangGraph imports**: spec's `langgraph.checkpoint.aiosqlite` moved to `langgraph.checkpoint.sqlite.aio` (separate `langgraph-checkpoint-sqlite` package).
- **`results` uses an `operator.add` reducer** rather than full-list rewrites — nodes append by returning `{"results": [r]}`.
- **URL workflow does no LLM call of its own.** Spec describes a workflow-internal "does this page match the reference" LLM step, then a separate `classify_result`. We collapsed both into `classify_result` to halve the LLM calls per URL ref. The workflow just produces normalized page metadata in the same shape DOI does.
- **Title-search workflow keeps its own LLM call** (against the spec's pattern of "two LLM calls per ref"). The "pick best of N" task is structurally different from "compare two metadata blobs" — splitting it gives smaller models a focused prompt for each. Two LLM calls per title-search ref is acceptable; the alternative (feeding 9 candidates into `classify_result` directly) bloats that prompt and degrades smaller models more than it costs us in throughput.
- **Semantic Scholar throttle is module-global state** in [services/title_search.py](services/title_search.py) (`_s2_last_call`). Single-process FastAPI is fine; if the app ever runs with multiple workers, replace with a proper rate limiter or accept occasional 429s (we already retry on 429 with backoff).
- **`recursion_limit: 2000`** on graph invocation in `_run_graph_job`. The default of 25 fails on bibliographies > ~6 entries because each ref takes 4 super-steps (router → workflow → classify → router).
- **`config.py` reads from env**, not hardcoded. `LLM_MODEL` defaults to `qwen2.5:32b` for prod but is overridden in dev (see `memory/dev_environment.md`). When suggesting model changes, always go via env var.

## Commands

```
pip install -r requirements-dev.txt    # includes runtime deps
uvicorn main:app --reload              # dev server, http://localhost:8000
pytest                                  # full suite (184 tests, ~3s)
pytest -k docx                          # subset by name
pytest tests/test_url_fetcher.py -v     # one file, verbose
python -m compileall -q config.py main.py graph services tests   # syntax check without running
python scripts/compare_pdf_parsers.py thesis.pdf   # A/B the two PDF engines (text vs md), extraction only, no LLM
PDF_PARSER=md uvicorn main:app --reload            # run the app on the PyMuPDF4LLM engine
python -m tools.eval_models --models gemma4:e2b nemotron-3-nano:4b --runs 2   # offline: benchmark models at the 3 LLM call sites
python scripts/eval_matrix.py thesis.pdf --models nemotron-cascade-2 gemma4:12b-it-qat --parsers text md   # e2e grid: {engine} x {model}, full graph + live APIs
```

A local LLM must be reachable at `LLM_BASE_URL` (default `http://localhost:11434/v1`) with the model in `LLM_MODEL` already pulled. The `.venv\Scripts\python.exe` path is what to use on Windows; activate with `.venv\Scripts\activate`.

End-to-end tests aren't written yet — [docs/E2E_TESTS.md](docs/E2E_TESTS.md) lists the ten that should land before considering the project release-ready, with what to mock and what to assert for each.
