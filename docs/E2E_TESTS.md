# End-to-End Tests — To Be Written

This document lists integration / end-to-end tests that should be added once
the third workflow (title-search) is in place and the moving parts have
stabilized. Each entry: **what it covers**, **what to fake**, **what to
assert**, **why it matters**.

The current unit suite (`tests/`) covers individual modules in isolation.
What's *not* yet tested is the wiring between them — the compiled LangGraph,
the FastAPI routes, the lifespan + checkpointer, and the HTMX polling flow.

---

## 1. Graph: full happy path with mixed routing

**Covers:** `parse_docx → extract_references → fan out one `verify_one` per
reference (route → workflow → classify) → aggregate_results`, including the
concurrent Send fan-out and the order-restoring `_merge_results` reducer.

**Fakes:**
- `graph.nodes.llm_json_call` — return canned extraction output (mix of
  refs with DOI, URL only, neither) and canned classification output.
- `services.external_apis.fetch_crossref_metadata` — return canned CrossRef
  payloads keyed by DOI.
- `services.url_fetcher.fetch_url_metadata` — return canned page metadata
  keyed by URL.
- A real synthetic `.docx` written via `python-docx` with a
  `Literaturverzeichnis` heading and a few paragraph citations.

**Asserts:**
- `summary` counts match (e.g., 3 verified, 1 mismatch, 1 skipped).
- Each `VerificationResult.workflow_used` matches its routing.
- `len(results) == len(raw_references)` and `[r.source_index for r in results]`
  is `0..N-1` — the reducer restores document order despite out-of-order
  fan-in. (The fake LLM must route by prompt content, not call order, since
  the concurrent workers interleave their calls nondeterministically.)

**Why it matters:** route decisions, the fan-out, the order-restoring reducer,
and node-to-node state contracts only break when they run together. Unit tests
for each node won't catch a wiring mistake.

---

## 2. Graph: empty bibliography short-circuits cleanly

**Covers:** the case where `extract_references` returns `[]`.

**Fakes:**
- `llm_json_call` returns an empty list.
- DOCX with a `References` heading but no citation paragraphs (or one
  where the LLM correctly extracts nothing).

**Asserts:**
- `summary.total == 0`, no errors, graph reaches `END`.
- No CrossRef or URL fetches are attempted.

**Why it matters:** `route_decision` must return `"done"` when
`raw_references` is empty without falling through to a workflow.

---

## 3. Graph: extraction fails after retries → graceful abort

**Covers:** the LLM JSON-retry path bubbling out to the FastAPI runner.

**Fakes:**
- `llm_json_call` raises `LLMJSONError`.

**Asserts:**
- `JOBS[job_id]["status"] == "error"`, `error` message references the LLM.
- `docx_path` is cleaned up afterward.

**Why it matters:** confirms the runner's broad exception handler in
`_run_graph_job` catches LLM-extraction failures cleanly, and that
the user sees a meaningful error rather than a silent hang.

---

## 4. Graph: progress updates flow into JOBS dict

**Covers:** `astream(stream_mode="values")` consumption in
`_run_graph_job` and the per-step JOBS update.

**Fakes:** mocked LLM + APIs as in test 1, with ~5 references so the
loop runs noticeably.

**Asserts:**
- During the run, `JOBS[job_id]["progress"]["current"]` strictly increases
  (capture mid-run via a hook on one of the workflow nodes).
- `JOBS[job_id]["current_ref"]` reflects the title currently being processed.
- After completion, `progress.current == progress.total`.

**Why it matters:** the polling UI is only useful if progress actually
advances. Easy to break silently when refactoring the streaming loop.

---

## 5. Graph: SQLite checkpointer round-trip

**Covers:** `AsyncSqliteSaver` actually persists state.

**Setup:** spin up the graph against a temp `checkpoints.db`, run it
partially (e.g., interrupt after ~3 of 10 refs by raising in a node),
then re-invoke with the same `thread_id` — verify it picks up where
it left off rather than restarting.

**Asserts:**
- After resumption, only the remaining refs trigger workflow calls
  (count fetch_crossref_metadata invocations across runs).
- Final `summary.total == 10`.

**Why it matters:** the checkpointer is the entire point of
`AsyncSqliteSaver` — if it's wired wrong (e.g., compiled without the
checkpointer), nothing will complain and resumption silently won't work.

---

## 6. FastAPI: full upload → poll → report flow

**Covers:** all four routes (`GET /`, `POST /verify`, `GET /status/{id}`,
`GET /report/{id}`) with HTMX semantics.

**Setup:** `httpx.AsyncClient(app=app, base_url="http://test")` against
the FastAPI app, with the graph nodes mocked as in test 1.

**Asserts:**
- `POST /verify` with a `.docx` returns 303 → `/status/{id}`.
- `GET /status/{id}/fragment` while running returns 200 with the progress
  HTML.
- `GET /status/{id}/fragment` after completion returns 200 with empty
  body and `HX-Redirect: /report/{id}` header.
- `GET /report/{id}` returns 200 with the summary and a row per reference.

**Why it matters:** the HTMX redirect convention is non-obvious; if the
header name is wrong or the body is non-empty when redirecting, the
browser will see a flash of the fragment instead of navigating.

---

## 7. FastAPI: rejects non-.docx upload

**Covers:** the file-extension guard in `/verify`.

**Asserts:** uploading `something.pdf` → 400, response renders `index.html`
with the error message.

---

## 8. FastAPI: `/report/{id}` for unfinished job → 425

**Covers:** the "report not ready" path.

**Asserts:** request `/report/{id}` while `status == "running"` → 425.

---

## 9. URL workflow: real-page parsing snapshots (optional, network-gated)

**Covers:** `parse_html_metadata` against actual publisher pages.

**Setup:** record HTML once via `httpx` against a known-stable URL
(arXiv abstract page, an OpenAlex landing page, a Springer landing page,
a Wikipedia article) and store the HTML under `tests/fixtures/html/`.
The test parses each fixture and asserts the expected fields.

**Why optional:** these fixtures need refreshing when publishers redesign.
Mark with `@pytest.mark.slow` or skip-by-default; run them quarterly.

**Suggested fixtures to record:**
- `arxiv_abstract.html` — citation_* meta tags
- `springer_article.html` — JSON-LD ScholarlyArticle
- `wikipedia_article.html` — minimal og:* tags, no JSON-LD
- `nature_article.html` — JSON-LD with `@graph` wrapper
- `blog_post.html` — og:* only, no academic metadata

---

## 10. CrossRef: real DOI lookup smoke test (optional, network-gated)

**Covers:** `fetch_crossref_metadata` against a known-stable DOI.

**Suggested DOI:** `10.1038/nphys1170` (a Nature paper from 2008 — unlikely
to disappear).

**Asserts:** non-`None` payload, has `title`, `author`, `issued.date-parts`.

**Why it matters:** confirms our headers, retry logic, and JSON parsing
work against the real API. Catches CrossRef-side breaking changes early.

---

## Test infrastructure to add when implementing

- `tests/fixtures/` — synthetic `.docx` files and HTML snapshots.
- `tests/conftest.py` — fixtures for: a fully-mocked LLM that responds
  per node, a fake CrossRef that maps DOI → payload, a fake URL fetcher.
- A `pytest.mark.slow` marker registered in `pytest.ini`, default-skipped,
  opt-in via `pytest -m slow`.
- `httpx.AsyncClient(transport=httpx.ASGITransport(app=app))` for FastAPI
  integration tests (the modern replacement for `app=app` since httpx 0.28).
