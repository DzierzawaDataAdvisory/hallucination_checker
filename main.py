"""FastAPI app: upload a .docx, run the verification graph, show the report."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import aiosqlite
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from starlette.exceptions import HTTPException as StarletteHTTPException

import config
from graph.graph import build_graph
from graph.llm import set_output_sink
from services.timing import RunTimings, set_timings
from services.docx_parser import LiteratureSectionNotFound
from services.report_markdown import render_markdown_report


def _configure_logging() -> None:
    """Idempotent root-logger setup. Honours LOG_LEVEL; emits a single line
    format suitable for both `uvicorn --reload` consoles and pipe-to-file."""
    root = logging.getLogger()
    if getattr(root, "_referenzpruefer_configured", False):
        return
    level = getattr(logging, config.LOG_LEVEL, logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)-7s %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    root.setLevel(level)
    root.addHandler(handler)
    # Quiet down libraries that are otherwise noisy at INFO.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    root._referenzpruefer_configured = True  # type: ignore[attr-defined]


_configure_logging()
log = logging.getLogger("referenzpruefer.app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs(config.UPLOAD_DIR, exist_ok=True)
    conn = await aiosqlite.connect(config.CHECKPOINT_DB_PATH)
    saver = AsyncSqliteSaver(conn)
    await saver.setup()
    app.state.graph = build_graph().compile(checkpointer=saver)
    app.state.jobs = {}
    # Keep references to running background tasks so Python's GC doesn't
    # collect them mid-run (asyncio.create_task warns about fire-and-forget).
    app.state.tasks = {}
    log.info(
        "startup: model=%s base_url=%s temp=%s threshold=%s",
        config.LLM_MODEL,
        config.LLM_BASE_URL,
        config.LLM_TEMPERATURE,
        config.FUZZY_MATCH_THRESHOLD,
    )
    try:
        yield
    finally:
        await conn.close()
        log.info("shutdown: checkpoint DB closed")


app = FastAPI(lifespan=lifespan, title="Referenzprüfer")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


def _static_url(path: str) -> str:
    """Static asset URL with a cache-busting `?v=<mtime>` suffix. Because the
    filename never changes, browsers would otherwise serve a stale cached copy
    after an edit (e.g. the old empty style.css) — the mtime stamp forces a
    fresh fetch whenever the file actually changes. Falls back to no suffix if
    the file can't be stat'd."""
    try:
        stamp = int(os.path.getmtime(os.path.join("static", path)))
        return f"/static/{path}?v={stamp}"
    except OSError:
        return f"/static/{path}"


# Exposed to templates as static_url('style.css'); replaces url_for('static', …)
# so every asset link is cache-busted.
templates.env.globals["static_url"] = _static_url


# German titles/fallback messages for the styled error page. When a route
# raises HTTPException with its own (German) detail, that detail wins; the
# generic messages below cover Starlette's English reason-phrase defaults
# (e.g. unknown paths → "Not Found").
_ERROR_TITLES = {
    404: "Nicht gefunden",
    405: "Methode nicht erlaubt",
    413: "Datei zu groß",
    425: "Noch nicht bereit",
    500: "Interner Fehler",
}
_ERROR_MESSAGES = {
    404: "Die angeforderte Seite oder der Prüfauftrag existiert nicht (mehr).",
    405: "Diese Aktion ist auf dieser Adresse nicht erlaubt.",
    413: "Die hochgeladene Datei überschreitet die zulässige Größe.",
    425: "Der Bericht ist noch nicht fertig — bitte warte, bis die Prüfung abgeschlossen ist.",
    500: "Auf dem Server ist ein unerwarteter Fehler aufgetreten.",
}
# Starlette fills `detail` with the HTTP reason phrase by default; treat those
# as "no custom message" so the German fallbacks are used instead.
_DEFAULT_DETAILS = {
    "Not Found", "Method Not Allowed", "Internal Server Error",
    "Unsupported Media Type", "Request Entity Too Large", "Too Early",
}


def _render_error(request: Request, code: int, detail: object) -> Response:
    """Render the styled error page, or a compact fragment for HTMX polls so a
    failed poll degrades gracefully instead of swapping in a whole page."""
    if request.headers.get("HX-Request"):
        return HTMLResponse(
            f'<div class="alert alert--err" role="alert">'
            f'<div class="alert__body">Fehler {code}</div></div>',
            status_code=code,
        )
    custom = detail if isinstance(detail, str) and detail not in _DEFAULT_DETAILS else None
    message = custom or _ERROR_MESSAGES.get(code) or "Ein Fehler ist aufgetreten."
    return templates.TemplateResponse(
        request,
        "error.html",
        {"code": code, "title": _ERROR_TITLES.get(code, "Fehler"), "message": message},
        status_code=code,
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return _render_error(request, exc.status_code, exc.detail)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    log.exception("unhandled error on %s: %s", request.url.path, exc)
    return _render_error(request, 500, None)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.post("/verify")
async def verify(request: Request, file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in (".docx", ".pdf"):
        return templates.TemplateResponse(
            request,
            "index.html",
            {"error": "Bitte eine .docx- oder .pdf-Datei hochladen."},
            status_code=400,
        )

    # Fast-fail on outrageous Content-Length before reading anything.
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > config.MAX_UPLOAD_BYTES:
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "error": (
                    f"Datei zu groß ({int(content_length) / 1024 / 1024:.1f} MB > "
                    f"{config.MAX_UPLOAD_BYTES / 1024 / 1024:.0f} MB)."
                )
            },
            status_code=413,
        )

    # Read body with hard cap to defend against missing/lying Content-Length.
    data = await file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(data) > config.MAX_UPLOAD_BYTES:
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "error": (
                    f"Datei zu groß (Obergrenze "
                    f"{config.MAX_UPLOAD_BYTES / 1024 / 1024:.0f} MB)."
                )
            },
            status_code=413,
        )

    job_id = str(uuid.uuid4())
    upload_path = os.path.join(config.UPLOAD_DIR, f"{job_id}{ext}")
    with open(upload_path, "wb") as f:
        f.write(data)

    _evict_old_jobs(request.app.state.jobs)
    request.app.state.jobs[job_id] = {
        "status": "running",
        "progress": {"current": 0, "total": None},
        "current_ref": None,
        "phase": "Vorbereitung…",
        "phase_node": None,
        # Macro-phase index for the UI stepper (0=Hochladen done, 1=Dokument
        # lesen … 4=Bericht). Driven by _NODE_STEPS as nodes run.
        "step": 1,
        # Running per-status tally, surfaced as live counters in the status UI.
        "live_summary": {"verified": 0, "mismatch": 0, "not_found": 0, "skipped": 0},
        # Live LLM stream, split into readable reasoning prose and the JSON
        # answer forming (only populated when SHOW_LLM_OUTPUT is on).
        "llm_reasoning": "",
        "llm_answer": "",
        "result": None,
        "error": None,
        "created_at": time.time(),
        "finished_at": None,
    }

    task = asyncio.create_task(
        _run_graph_job(request.app, job_id, upload_path), name=f"job-{job_id}"
    )
    request.app.state.tasks[job_id] = task
    task.add_done_callback(lambda _t: request.app.state.tasks.pop(job_id, None))

    log.info("job %s: queued, upload=%s (%d bytes)", job_id, upload_path, len(data))
    return RedirectResponse(f"/status/{job_id}", status_code=303)


def _evict_old_jobs(jobs: dict[str, dict]) -> None:
    """Drop finished jobs older than JOB_RETENTION_HOURS, then enforce an
    absolute LRU cap. Running jobs are never evicted."""
    if not jobs:
        return
    now = time.time()
    cutoff = now - config.JOB_RETENTION_HOURS * 3600
    expired = [
        jid for jid, j in jobs.items()
        if j.get("status") != "running"
        and j.get("finished_at") is not None
        and j["finished_at"] < cutoff
    ]
    for jid in expired:
        jobs.pop(jid, None)
    if expired:
        log.info("evicted %d jobs older than %.1fh", len(expired), config.JOB_RETENTION_HOURS)

    if len(jobs) <= config.MAX_JOBS_RETAINED:
        return
    # Sort finished jobs by finish-time, drop the oldest until under cap.
    finished = sorted(
        ((jid, j.get("finished_at") or 0.0) for jid, j in jobs.items()
         if j.get("status") != "running"),
        key=lambda t: t[1],
    )
    to_drop = len(jobs) - config.MAX_JOBS_RETAINED
    for jid, _ in finished[:to_drop]:
        jobs.pop(jid, None)
    log.info("evicted %d jobs over LRU cap of %d", to_drop, config.MAX_JOBS_RETAINED)


@app.get("/status/{job_id}", response_class=HTMLResponse)
async def status_page(request: Request, job_id: str):
    job = request.app.state.jobs.get(job_id)
    if not job:
        return templates.TemplateResponse(
            request, "status_lost.html", {"job_id": job_id}, status_code=404
        )
    if job["status"] == "done":
        return RedirectResponse(f"/report/{job_id}", status_code=303)
    return templates.TemplateResponse(
        request, "status.html", {"job_id": job_id, "job": job}
    )


@app.get("/status/{job_id}/fragment", response_class=HTMLResponse)
async def status_fragment(request: Request, job_id: str):
    job = request.app.state.jobs.get(job_id)
    if not job:
        # Return a terminal fragment with no hx-trigger so HTMX stops polling.
        # 200 (not 404) so HTMX swaps it instead of treating it as an error.
        return templates.TemplateResponse(
            request, "status_lost_fragment.html", {"job_id": job_id}
        )
    if job["status"] == "done":
        # HX-Redirect tells HTMX to navigate the browser to the report URL.
        return Response("", headers={"HX-Redirect": f"/report/{job_id}"})
    return templates.TemplateResponse(
        request,
        "status_fragment.html",
        {"job_id": job_id, "job": job},
        # Never let the browser serve a cached poll response — the live view
        # must always reflect the current server state.
        headers={"Cache-Control": "no-store"},
    )


@app.get("/report/{job_id}", response_class=HTMLResponse)
async def report_page(request: Request, job_id: str):
    job = request.app.state.jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job nicht gefunden.")
    if job["status"] != "done":
        raise HTTPException(425, "Bericht noch nicht fertig.")
    final_state = job["result"] or {}
    return templates.TemplateResponse(
        request,
        "report.html",
        {
            "job_id": job_id,
            "results": final_state.get("results") or [],
            "summary": final_state.get("summary") or {},
            "errors": final_state.get("errors") or [],
            "run_config": final_state.get("run_config") or {},
            "timings": final_state.get("timings") or {},
        },
    )


@app.get("/report/{job_id}/download")
async def report_download(request: Request, job_id: str):
    """Return the verification report as a Markdown file (attachment)."""
    job = request.app.state.jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job nicht gefunden.")
    if job["status"] != "done":
        raise HTTPException(425, "Bericht noch nicht fertig.")
    final_state = job["result"] or {}
    body = render_markdown_report(
        summary=final_state.get("summary"),
        results=final_state.get("results"),
        errors=final_state.get("errors"),
        run_config=final_state.get("run_config"),
        timings=final_state.get("timings"),
    )
    filename = f"referenzbericht-{job_id[:8]}.md"
    return Response(
        content=body,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# German phase labels per graph node, surfaced in the status UI. The
# per-reference work now fans out into a single `verify_one` node (route +
# workflow + classify happen inside it), so there is one label for the whole
# parallel verification phase rather than one per sub-step.
_NODE_PHASES: dict[str, str] = {
    "parse_docx": "Dokument wird gelesen…",
    "extract_references": "Referenzen werden mit LLM extrahiert…",
    "verify_one": "Referenzen werden geprüft (DOI, URL, Titelsuche)…",
    "aggregate_results": "Ergebnisse werden zusammengefasst…",
}

# Maps each graph node to a macro-phase index for the UI stepper:
# 0=Hochladen (done on arrival), 1=Dokument lesen, 2=Referenzen extrahieren,
# 3=Referenzen prüfen (the parallel fan-out), 4=Bericht.
_NODE_STEPS: dict[str, int] = {
    "parse_docx": 1,
    "extract_references": 2,
    "verify_one": 3,
    "aggregate_results": 4,
}

_LIVE_STATUSES = ("verified", "mismatch", "not_found", "skipped")


def _make_output_sink(job: dict) -> Any:
    """Build a sink for graph.llm's live-output stream. Reasoning prose and the
    JSON answer are kept in *separate* buffers (by the sink's `kind`) so the UI
    can render the model's thinking as readable prose and the answer as
    formatted JSON, instead of one raw blob. "reset" clears both at the start of
    each LLM call; deltas append with a rolling char cap so a long reasoning
    stream can't grow the in-memory job dict unboundedly. Note: Ollama surfaces
    reasoning inline as <think>…</think> within the answer stream — that inline
    case is split out later at render time (_format_live_llm)."""
    cap = config.LLM_OUTPUT_BUFFER_CHARS

    def sink(delta: str, kind: str) -> None:
        if kind == "reset":
            job["llm_reasoning"] = ""
            job["llm_answer"] = ""
            return
        key = "llm_reasoning" if kind == "reasoning" else "llm_answer"
        buf = job.get(key, "") + delta
        if len(buf) > cap:
            buf = buf[-cap:]
        job[key] = buf

    return sink


# Reasoning emitted inline by thinking models (Ollama surfaces it in `content`
# rather than a separate field). Mirrors graph.llm's stripping, but here we keep
# the reasoning text to *show* it rather than discard it.
_THINK_FULL = re.compile(r"<think\b[^>]*>(.*?)</think>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN = re.compile(r"<think\b[^>]*>", re.IGNORECASE)


def _split_think(text: str) -> tuple[str, str]:
    """Split raw answer text into (reasoning, answer-outside-think). Handles a
    dangling, not-yet-closed <think> mid-stream: everything after the open tag
    is still reasoning, so the answer stays empty until </think> arrives."""
    reasoning_parts = _THINK_FULL.findall(text)
    rest = _THINK_FULL.sub("", text)
    m = _THINK_OPEN.search(rest)
    if m:  # unterminated <think> — the answer hasn't started yet
        reasoning_parts.append(rest[m.end():])
        rest = rest[: m.start()]
    reasoning = "\n".join(p.strip() for p in reasoning_parts if p.strip())
    return reasoning, rest


def _strip_json_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        nl = text.find("\n")
        if nl != -1:
            text = text[nl + 1:]
        if text.endswith("```"):
            text = text[:-3]
    return text.strip()


# Pull reference titles (or raw_text as fallback) out of a — possibly still
# streaming, partial — extraction JSON array, so the live view can show a
# human-readable "detected references" list instead of raw JSON.
_TITLE_RE = re.compile(r'"title"\s*:\s*"((?:\\.|[^"\\])*)"')
_RAWTEXT_RE = re.compile(r'"raw_text"\s*:\s*"((?:\\.|[^"\\])*)"')


def _unescape_json_str(s: str) -> str:
    """Minimal unescape for displaying a value pulled out of raw JSON text."""
    return (s.replace('\\"', '"').replace("\\\\", "\\")
             .replace("\\n", " ").replace("\\t", " ").replace("\\/", "/").strip())


def _format_live_llm(job: dict) -> dict | None:
    """Turn the raw reasoning/answer buffers into a *human-readable* view of the
    live LLM stream, tailored to which call site is running (job['phase_node']):

    - extract_references → a growing list of detected reference titles;
    - classify_result    → a verdict card (status, confidence, justification)
                           once the JSON is complete, else just the reasoning;
    - anything else       → pretty, highlighted JSON as a fallback.

    Reasoning prose (separate reasoning_content *and* inline <think>…</think>)
    is always surfaced as readable text. Returns None when there's nothing to
    show (e.g. SHOW_LLM_OUTPUT off)."""
    reasoning = (job.get("llm_reasoning") or "").strip()
    answer_raw = job.get("llm_answer") or ""
    inline_reasoning, outside = _split_think(answer_raw)
    if inline_reasoning:
        reasoning = "\n".join(p for p in (reasoning, inline_reasoning) if p)
    answer = _strip_json_fences(outside)
    node = job.get("phase_node") or ""

    parsed: Any = None
    if answer[:1] in ("{", "["):
        try:
            parsed = json.loads(answer)
        except ValueError:
            parsed = None  # still streaming / not valid yet

    view: dict[str, Any] = {"reasoning": reasoning}

    if node == "extract_references":
        titles = [_unescape_json_str(t) for t in _TITLE_RE.findall(answer)]
        if not titles:
            titles = [_unescape_json_str(t) for t in _RAWTEXT_RE.findall(answer)]
        view["mode"] = "extract"
        # NB: key must not be "items" — Jinja's `live_llm.items` would resolve
        # to the dict.items method, not this value.
        view["refs"] = [t for t in titles if t]
    elif node == "classify_result" and isinstance(parsed, dict):
        conf = parsed.get("final_confidence", parsed.get("confidence"))
        view["mode"] = "classify"
        view["status"] = parsed.get("status")
        view["confidence"] = conf if isinstance(conf, (int, float)) else None
        view["verdict"] = str(parsed.get("reasoning") or "").strip()
        view["discrepancies"] = [str(d) for d in (parsed.get("discrepancies") or [])]
    elif isinstance(parsed, (dict, list)):
        view["mode"] = "json"
        view["pretty"] = json.dumps(parsed, indent=2, ensure_ascii=False)
    else:
        # Partial/streaming answer — don't dump half-formed JSON at the user;
        # show reasoning + a "forming" indicator instead.
        view["mode"] = "pending"

    # Show the box if there's reasoning, a parsed result, or work visibly
    # underway (extraction started / an answer forming).
    showable = bool(
        reasoning or view.get("refs") or view.get("status") or view.get("pretty")
    ) or (view["mode"] in ("extract", "pending") and bool(answer))
    return view if showable else None


# Exposed to templates so the status fragment can render the live LLM stream in
# a human-readable way regardless of which endpoint renders it.
templates.env.globals["format_live_llm"] = _format_live_llm


async def _run_graph_job(app: FastAPI, job_id: str, document_path: str) -> None:
    """Drive the graph and stream progress into app.state.jobs[job_id].

    `document_path` is a .docx or .pdf upload; the parse_docx node dispatches
    on extension. The graph state key stays `docx_path` for schema stability.
    """
    jobs = app.state.jobs
    graph = app.state.graph
    # Register the live-output sink for this task. Set inside the coroutine so
    # the ContextVar write lands in this task's isolated context; concurrent
    # jobs each get their own sink. No-op downstream unless SHOW_LLM_OUTPUT.
    #
    # The sink is a single per-job pair of buffers, and every fan-out worker in
    # this job inherits the same context copy → the same sink. Under concurrency
    # their token streams (and per-call resets) would interleave into one box and
    # render as garbled fragments. The live view exists to *watch one model work*,
    # so when it's on we verify references one at a time; throughput mode (the
    # default, sink off) keeps the full VERIFY_CONCURRENCY fan-out.
    if config.SHOW_LLM_OUTPUT:
        set_output_sink(_make_output_sink(jobs[job_id]))
        concurrency = 1
    else:
        concurrency = config.VERIFY_CONCURRENCY
    # Phase timings for this job. Same ContextVar reasoning as the sink above:
    # set inside the coroutine, so the fan-out workers reach this job's
    # collector and a concurrent job reaches its own. aggregate_results reads
    # the snapshot at the end of the run and puts it into the final state.
    set_timings(RunTimings())
    initial: dict[str, Any] = {
        "docx_path": document_path,
        "literature_text": "",
        "raw_references": [],
        "results": [],
        "errors": [],
        "current_index": 0,
    }
    # Topology is a map-reduce (parse → extract → fan out one verify_one per
    # reference → aggregate), so the whole run is only a handful of super-steps
    # regardless of bibliography size; the old per-ref loop's high limit is no
    # longer needed. max_concurrency caps how many verify_one workers (and thus
    # simultaneous LLM/API calls) run at once — 1 restores sequential behaviour.
    cfg = {
        "configurable": {"thread_id": job_id},
        "recursion_limit": 200,
        "max_concurrency": concurrency,
    }
    final_state: dict[str, Any] | None = None
    # verify_one completions arrive out of order and only in the "updates"
    # stream (the "values" snapshot for the fan-out super-step lands once, at the
    # end), so we drive live progress off those per-worker updates rather than a
    # cursor: count finished references and tally their verdicts as they stream.
    total_refs = 0
    completed = 0
    tally = {s: 0 for s in _LIVE_STATUSES}
    started = time.monotonic()
    log.info("job %s: starting graph run", job_id)
    try:
        # Dual stream: "values" gives full state snapshots (for total + the final
        # state); "updates" names the node that just ran (phase label) and, for
        # verify_one, carries that reference's result for the live counters.
        async for kind, payload in graph.astream(
            initial, config=cfg, stream_mode=["values", "updates"]
        ):
            if kind == "values":
                final_state = payload
                refs = payload.get("raw_references") or []
                if refs:
                    total_refs = len(refs)
                jobs[job_id]["progress"] = {"current": completed, "total": total_refs}
            else:  # "updates" → {node_name: state_diff}
                for node_name, diff in payload.items():
                    jobs[job_id]["phase_node"] = node_name
                    jobs[job_id]["phase"] = _NODE_PHASES.get(node_name, node_name)
                    jobs[job_id]["step"] = _NODE_STEPS.get(
                        node_name, jobs[job_id].get("step", 1)
                    )
                    if node_name != "verify_one":
                        continue
                    for r in (diff or {}).get("results") or []:
                        completed += 1
                        st = getattr(r, "status", None)
                        if st in tally:
                            tally[st] += 1
                        ref = getattr(r, "reference", None)
                        if ref is not None:
                            jobs[job_id]["current_ref"] = ref.title or ref.raw_text[:80]
                    jobs[job_id]["progress"] = {"current": completed, "total": total_refs}
                    jobs[job_id]["live_summary"] = dict(tally)
        jobs[job_id]["status"] = "done"
        jobs[job_id]["result"] = final_state
        summary = (final_state or {}).get("summary") or {}
        log.info(
            "job %s: done in %.1fs — total=%s verified=%s mismatch=%s "
            "not_found=%s skipped=%s",
            job_id,
            time.monotonic() - started,
            summary.get("total"),
            summary.get("verified"),
            summary.get("mismatch"),
            summary.get("not_found"),
            summary.get("skipped"),
        )
    except LiteratureSectionNotFound as e:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = str(e)
        log.warning("job %s: bibliography not found — %s", job_id, e)
    except Exception as e:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = f"Unerwarteter Fehler: {type(e).__name__}: {e}"
        log.exception("job %s: aborted with %s", job_id, type(e).__name__)
    finally:
        jobs[job_id]["finished_at"] = time.time()
        try:
            os.unlink(document_path)
        except OSError:
            pass
