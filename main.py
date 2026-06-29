"""FastAPI app: upload a .docx, run the verification graph, show the report."""
from __future__ import annotations

import asyncio
import logging
import os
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

import config
from graph.graph import build_graph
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
            request, "status_lost.html", {"job_id": job_id}
        )
    if job["status"] == "done":
        # HX-Redirect tells HTMX to navigate the browser to the report URL.
        return Response("", headers={"HX-Redirect": f"/report/{job_id}"})
    return templates.TemplateResponse(
        request,
        "status_fragment.html",
        {"job_id": job_id, "job": job},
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
    )
    filename = f"referenzbericht-{job_id[:8]}.md"
    return Response(
        content=body,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# German phase labels per graph node, surfaced in the status UI.
_NODE_PHASES: dict[str, str] = {
    "parse_docx": "Dokument wird gelesen…",
    "extract_references": "Referenzen werden mit LLM extrahiert…",
    "verification_router": "Nächste Referenz wird ausgewählt…",
    "workflow_doi": "DOI-Lookup bei CrossRef…",
    "workflow_url": "URL-Metadaten werden geladen…",
    "workflow_title": "Titelsuche (Semantic Scholar, OpenAlex, arXiv) + LLM-Auswahl…",
    "skip_node": "Referenz übersprungen (keine durchsuchbaren Felder)",
    "classify_result": "Klassifikation läuft (LLM)…",
    "aggregate_results": "Ergebnisse werden zusammengefasst…",
}


async def _run_graph_job(app: FastAPI, job_id: str, document_path: str) -> None:
    """Drive the graph and stream progress into app.state.jobs[job_id].

    `document_path` is a .docx or .pdf upload; the parse_docx node dispatches
    on extension. The graph state key stays `docx_path` for schema stability.
    """
    jobs = app.state.jobs
    graph = app.state.graph
    initial: dict[str, Any] = {
        "docx_path": document_path,
        "literature_text": "",
        "raw_references": [],
        "results": [],
        "errors": [],
        "current_index": 0,
        "pending": None,
    }
    # recursion_limit must accommodate the per-reference loop:
    # verification_router → workflow_doi → classify_result → verification_router
    # is ~4 super-steps per reference, plus prologue/epilogue.
    cfg = {
        "configurable": {"thread_id": job_id},
        "recursion_limit": 2000,
    }
    final_state: dict[str, Any] | None = None
    started = time.monotonic()
    log.info("job %s: starting graph run", job_id)
    try:
        # Dual stream: "values" gives full state snapshots (for progress/current_ref);
        # "updates" tells us which node just ran (for the phase label).
        async for kind, payload in graph.astream(
            initial, config=cfg, stream_mode=["values", "updates"]
        ):
            if kind == "values":
                final_state = payload
                refs = payload.get("raw_references") or []
                idx = payload.get("current_index", 0)
                jobs[job_id]["progress"] = {"current": idx, "total": len(refs)}
                if refs and idx < len(refs):
                    ref = refs[idx]
                    jobs[job_id]["current_ref"] = ref.title or ref.raw_text[:80]
                else:
                    jobs[job_id]["current_ref"] = None
            else:  # "updates" → {node_name: state_diff}
                for node_name in payload:
                    jobs[job_id]["phase_node"] = node_name
                    jobs[job_id]["phase"] = _NODE_PHASES.get(node_name, node_name)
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
