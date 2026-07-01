# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository status

Implementation in progress. [SPEC_referenzpruefung.md](SPEC_referenzpruefung.md) is the original design spec (German); the code intentionally diverges from it in places — see "Deviations from spec" below. Code lives at the repo root (not in a `referenzpruefung/` subdir), so `uvicorn main:app` works without a parent package.

**What's done:** DOCX parser, PDF parser (two interchangeable engines — see Architecture), LLM extraction with JSON-retry, DOI workflow (CrossRef), URL workflow (OG / JSON-LD / Highwire `citation_*` / Dublin Core), title-search workflow (Semantic Scholar + OpenAlex + arXiv + CrossRef bibliographic search, parallel; workflow-internal LLM picks best of up to 12 candidates, then a CrossRef DOI-lookup enriches the pick's metadata), `classify_result`, FastAPI app with HTMX polling, AsyncSqliteSaver checkpointer, Markdown-download of the report (`/report/{id}/download`), parallel per-reference verification (Send fan-out, `VERIFY_CONCURRENCY`), 226-test pytest suite.

**What's not done:** end-to-end tests (see [docs/E2E_TESTS.md](docs/E2E_TESTS.md) for the planned list). The Gutachten filler ([services/gutachten_filler.py](services/gutachten_filler.py), [graph/gutachten_state.py](graph/gutachten_state.py)) is a standalone Stufe-1 module — it fills a Word template from `GutachtenField`s but is not yet wired into the graph or the web app.

User-facing strings (UI, report, error messages) are German. Code identifiers and comments stay English; only display text is German.

## Domain in one paragraph

Local web app to verify bibliographies in academic theses. User uploads a `.docx` or `.pdf`; the app extracts citations with a local LLM, then verifies each one against public metadata APIs (CrossRef/DOI, Semantic Scholar, OpenAlex, arXiv) through one of three workflows, and returns a structured report. No cloud LLMs, no API keys, no embeddings, no vector store.

## Architecture (the parts that span files)

- **LangGraph state machine** drives verification. Single `GraphState` TypedDict ([graph/state.py](graph/state.py)) carries `raw_references` and `results`. `errors` uses an `Annotated[list, operator.add]` reducer; `results` uses a custom `_merge_results` reducer that accumulates like `operator.add` **and** stable-sorts by `VerificationResult.source_index`, so the report shows references in document order even though workers finish out of order. `current_index` is a vestigial cursor from the old sequential loop (set once, never advanced); there is no shared `pending` channel — see the fan-out bullet.
- **References are verified concurrently (Send fan-out / map-reduce).** After `extract_references`, the conditional edge `fan_out_references` ([graph/nodes.py](graph/nodes.py)) emits one `Send("verify_one", {"ref", "index"})` per reference; langgraph runs them in a single parallel super-step, bounded by the run's top-level `max_concurrency` (= `config.VERIFY_CONCURRENCY`, default 4; set 1 for the old strictly-sequential behaviour). `verify_one` does route → workflow → classify for one reference, reusing the unchanged per-ref functions via a single-reference mini-state (`{"raw_references":[ref], "current_index":0}`) and threading the workflow's `Pending` output as a **local** value into `classify_result` — never through a shared channel, which would raise `InvalidUpdateError` under concurrent writes. It returns only the reducer-backed `results`/`errors` channels; `aggregate_results` fans in once after all workers finish.
- **Four routing destinations, strict priority** (decided per reference inside `verify_one` via `route_decision`): DOI (`doi_workflow` → CrossRef) → URL (`url_workflow` → HTML scrape) → title-search (`title_search_workflow` → S2 + OpenAlex + arXiv + CrossRef search, parallel) → skip (only for refs with none of those three fields, which should be rare; handled by `skip_node`).
- **The LLM has three call sites** (all can now run concurrently across references): (1) `extract_references` parses bibliography text into `list[Reference]` (runs once, before the fan-out); (2) `title_search_workflow._pick_best_candidate` picks the best of up to 12 search hits (workflow-internal — necessary because the "rank N candidates" task is structurally different from the "compare two metadata blobs" task; after the pick, `_enrich_from_crossref` upgrades a non-CrossRef hit that carries a DOI to CrossRef's authoritative record via a DOI lookup — pure HTTP, no LLM); (3) `classify_result` compares the chosen reference against the workflow's `pending.found_metadata` and emits the final status. DOI and URL workflows are pure Python + HTTP — only title-search has its own LLM step.
- **`pending.found_metadata` is the unified workflow-output contract.** Both DOI and URL workflows produce the same flat shape (`title`, `authors`, `year`, `publisher`, `container_title`, `doi`, `url`, `type`); `classify_result` doesn't need to know which workflow ran. `Pending` is now an in-process value threaded inside `verify_one` (not a graph channel), but the shape contract is unchanged — new workflows must conform to it.
- **HTMX polling, not WebSockets.** Browser polls `/status/{job_id}/fragment` every 2s. `_run_graph_job` ([main.py](main.py)) consumes `graph.astream(stream_mode=["values", "updates"])` — because the fan-out is a single super-step, the `values` snapshot lands only once at the end, so live progress is driven off the `updates` stream: each `verify_one` completion is counted (`current` = finished refs, `total` = `len(raw_references)`) and its verdict added to the live tally. `values` still supplies the total and the final state; `updates` also names the node for the German phase label. On completion, the fragment endpoint sets `HX-Redirect` to navigate to `/report/{job_id}`.
- **Optional live LLM output** (`SHOW_LLM_OUTPUT=1`, default off). When on, `llm_json_call` ([graph/llm.py](graph/llm.py)) switches from one-shot `ainvoke` to token-streaming `astream` and pushes each delta into a per-job sink registered through a `contextvars.ContextVar` (`set_output_sink`) — ContextVar so concurrent jobs stay isolated (each asyncio task owns its context copy). The sink is a single per-job box, and a job's parallel `verify_one` workers all inherit it, so their streams would interleave; `_run_graph_job` therefore forces `max_concurrency=1` whenever `SHOW_LLM_OUTPUT` is on (you're watching one stream, not maximizing throughput). `_run_graph_job` writes the deltas into `job["thinking"]` (rolling `LLM_OUTPUT_BUFFER_CHARS` cap) and the status fragment renders them in a scrolling box that the 2s poll refreshes. Reasoning arrives inline as `<think>…</think>` in `content` (Ollama) or as a separate `reasoning_content` delta in `additional_kwargs` (vLLM); both are forwarded, and in instruct mode the box just shows the JSON answer forming. Off keeps the throughput `ainvoke` path byte-for-byte unchanged — the sink is never consulted. Parsing is unaffected either way: the full accumulated text still runs through `_extract_json_payload`, so `<think>` stripping and JSON validation behave exactly as before.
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
- **`results` uses a custom `_merge_results` reducer** ([graph/state.py](graph/state.py)) rather than `operator.add` — it accumulates by returning `{"results": [r]}` like `operator.add`, then stable-sorts by `source_index` so the concurrent fan-out's out-of-order completions still render in document order.
- **URL workflow does no LLM call of its own.** Spec describes a workflow-internal "does this page match the reference" LLM step, then a separate `classify_result`. We collapsed both into `classify_result` to halve the LLM calls per URL ref. The workflow just produces normalized page metadata in the same shape DOI does.
- **Title-search workflow keeps its own LLM call** (against the spec's pattern of "two LLM calls per ref"). The "pick best of N" task is structurally different from "compare two metadata blobs" — splitting it gives smaller models a focused prompt for each. Two LLM calls per title-search ref is acceptable; the alternative (feeding 9 candidates into `classify_result` directly) bloats that prompt and degrades smaller models more than it costs us in throughput.
- **Semantic Scholar throttle is module-global state** in [services/title_search.py](services/title_search.py) (`_s2_last_call`), now guarded by a module `asyncio.Lock` (`_s2_lock`) so the concurrent fan-out's parallel title searches still space their S2 calls to the 1–2 req/s limit instead of racing the shared timestamp. Single-process FastAPI only; multiple worker processes would each have their own lock — accept occasional 429s (we retry on 429 with backoff) or add a cross-process limiter.
- **Concurrency is capped by `max_concurrency` (= `config.VERIFY_CONCURRENCY`, default 4)**, passed as a top-level key to the graph run in `_run_graph_job`. This bounds how many `verify_one` workers — and thus simultaneous LLM/API calls — run at once; `VERIFY_CONCURRENCY=1` restores the old strictly-sequential behaviour. `recursion_limit` is now just `200` (the map-reduce is a handful of super-steps regardless of bibliography size, so the old `2000` — sized for ~4 super-steps per ref in the sequential loop — is no longer needed).
- **`config.py` reads from env**, not hardcoded. `LLM_MODEL` defaults to `qwen2.5:32b` for prod but is overridden in dev (see `memory/dev_environment.md`). When suggesting model changes, always go via env var.

## Commands

```
pip install -r requirements-dev.txt    # includes runtime deps
uvicorn main:app --reload              # dev server, http://localhost:8000
pytest                                  # full suite (226 tests, ~4s)
VERIFY_CONCURRENCY=1 uvicorn main:app --reload     # verify references sequentially (old behaviour); default is 4 in parallel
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
