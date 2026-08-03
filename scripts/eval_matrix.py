"""End-to-end evaluation matrix: {PDF engine} x {LLM model} on one document.

Runs the FULL verification graph (live local LLM + live public metadata APIs,
exactly like the app) once per (PDF_PARSER, LLM_MODEL) combination against a
single .pdf/.docx, and prints a comparison table of the status breakdown plus
reference count and wall-clock per combination. The detailed per-combination
final state is written to --out so you can inspect *why* verdicts differ, not
just the counts.

For a .docx the PDF engine is irrelevant, so only one row ("n/a") runs.

Models not installed on the LLM endpoint are skipped with a clear note rather
than aborting the grid — so the same command works unchanged on the deployment
box where the real models (e.g. nemotron-cascade-2) actually live.

Each combination writes its result to disk immediately, so an interrupted grid
keeps finished combinations; a re-run reuses them and skips ahead unless
--fresh is given.

Usage (PowerShell), from the machine where the models are pulled:

    .venv\\Scripts\\python.exe scripts\\eval_matrix.py thesis.pdf `
        --models nemotron-cascade-2 gemma4:12b-it-qat `
        --parsers text md `
        --out eval_out
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

# Allow running from anywhere — make repo root importable.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Windows PowerShell defaults to cp1252; force UTF-8 so German + symbols print.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import aiosqlite
import httpx
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

import config
from graph import llm as llm_module
from graph.graph import build_graph
from services.timing import RunTimings, set_timings


SUPPORTED_EXTENSIONS = (".docx", ".pdf")


def _serialize(obj):
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    raise TypeError(f"not serializable: {type(obj).__name__}")


def _safe_name(model: str) -> str:
    """A model tag like 'ibm/granite:8b' -> filesystem-safe 'ibm_granite_8b'."""
    return "".join(c if c.isalnum() or c in "-." else "_" for c in model)


async def _installed_models() -> set[str] | None:
    """Best-effort: the model ids the endpoint reports. None if unreachable."""
    url = config.LLM_BASE_URL.rstrip("/") + "/models"
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            data = resp.json().get("data", [])
            return {m["id"] for m in data if "id" in m}
    except Exception:
        return None


async def _run_graph(input_path: str) -> dict:
    """Compile + run the full graph once against input_path. Returns the final
    state. Uses a throwaway checkpoint DB so combinations don't share state."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "eval_checkpoints.db"
        conn = await aiosqlite.connect(str(db_path))
        try:
            saver = AsyncSqliteSaver(conn)
            await saver.setup()
            graph = build_graph().compile(checkpointer=saver)

            initial = {
                "docx_path": input_path,  # graph accepts .docx or .pdf here
                "literature_text": "",
                "raw_references": [],
                "results": [],
                "errors": [],
                "current_index": 0,
            }
            cfg = {
                "configurable": {"thread_id": "eval-matrix"},
                "recursion_limit": 200,
                "max_concurrency": config.VERIFY_CONCURRENCY,
            }
            # Phase timings for this cell; aggregate_results puts the snapshot
            # into the final state, so every eval_out JSON carries the
            # breakdown next to the verdicts.
            set_timings(RunTimings())

            refs_total = 0
            done = 0
            final_state: dict | None = None
            # Fan-out: count verify_one completions from the "updates" stream
            # (references finish concurrently, out of order) for the progress
            # readout; "values" carries the total and the final state.
            async for kind, payload in graph.astream(
                initial, config=cfg, stream_mode=["values", "updates"]
            ):
                if kind == "values":
                    final_state = payload
                    refs_total = len(payload.get("raw_references") or []) or refs_total
                elif "verify_one" in payload:
                    done += len((payload["verify_one"] or {}).get("results") or [])
                    print(f"      ref {done}/{refs_total}", end="\r", flush=True)
            print(" " * 30, end="\r")  # clear the progress line
            return final_state or {}
        finally:
            await conn.close()


def _switch(parser: str, model: str) -> None:
    """Point the app config at this combination and drop the cached LLM client
    so graph.llm.get_llm() rebuilds against the new model."""
    if parser != "n/a":
        config.PDF_PARSER = parser
    config.LLM_MODEL = model
    llm_module._llm = None  # invalidate memoized ChatOpenAI


async def _run_combo(input_path: str, parser: str, model: str) -> dict:
    """Run one (parser, model) cell. Returns a plain-dict row (never raises)."""
    _switch(parser, model)
    started = time.monotonic()
    try:
        state = await _run_graph(input_path)
    except Exception as e:  # noqa: BLE001 - one bad cell must not kill the grid
        return {
            "parser": parser, "model": model, "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "elapsed": time.monotonic() - started,
        }
    summary = state.get("summary") or {}
    return {
        "parser": parser, "model": model, "ok": True, "error": None,
        "elapsed": time.monotonic() - started,
        "refs": len(state.get("raw_references") or []),
        "summary": summary,
        # Provenance: what the run actually used (cross-check vs requested).
        "run_config": state.get("run_config") or {},
        # Per-phase breakdown: which call sites the wall clock went into and
        # how many decisions the deterministic gates took without an LLM.
        "timings": state.get("timings") or {},
        # Full results for offline inspection of *why* verdicts differ.
        "results": [_serialize(r) for r in (state.get("results") or [])],
        "errors": state.get("errors") or [],
    }


def _fmt_row(row: dict) -> str:
    p = row["parser"]
    m = row["model"]
    t = f"{row.get('elapsed', 0.0):.0f}s"
    if row.get("note") == "not-installed":
        return f"  {p:<6} {m:<26} {'—':>4}   nicht auf dem Endpoint installiert"
    if not row["ok"]:
        return f"  {p:<6} {m:<26} {'ERR':>4}   {row['error']}  ({t})"
    s = row["summary"]
    cached = " (cache)" if row.get("note") == "cached" else ""
    return (
        f"  {p:<6} {m:<26} {row['refs']:>4}   "
        f"✓{s.get('verified', 0):<3} ⚠{s.get('mismatch', 0):<3} "
        f"✗{s.get('not_found', 0):<3} –{s.get('skipped', 0):<3}  {t}{cached}"
    )


def _write_summary_md(out_dir: Path, input_path: str, rows: list[dict]) -> Path:
    lines = [
        f"# Eval-Matrix: {Path(input_path).name}",
        "",
        "| Engine | Modell | Refs | ✓ verifiziert | ⚠ Abweichung | ✗ nicht gefunden | – übersprungen | Zeit | Hinweis |",
        "|---|---|--:|--:|--:|--:|--:|--:|---|",
    ]
    for row in rows:
        if row.get("note") == "not-installed":
            lines.append(f"| {row['parser']} | `{row['model']}` | — | — | — | — | — | — | nicht installiert |")
            continue
        if not row["ok"]:
            lines.append(f"| {row['parser']} | `{row['model']}` | — | — | — | — | — | {row['elapsed']:.0f}s | FEHLER: {row['error']} |")
            continue
        s = row["summary"]
        note = "cache" if row.get("note") == "cached" else ""
        lines.append(
            f"| {row['parser']} | `{row['model']}` | {row['refs']} | "
            f"{s.get('verified', 0)} | {s.get('mismatch', 0)} | "
            f"{s.get('not_found', 0)} | {s.get('skipped', 0)} | {row['elapsed']:.0f}s | {note} |"
        )
    path = out_dir / "SUMMARY.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


async def main() -> int:
    ap = argparse.ArgumentParser(description="End-to-end {PDF engine} x {model} eval matrix.")
    ap.add_argument("input", help="Pfad zur .pdf- oder .docx-Datei")
    ap.add_argument("--models", nargs="+", required=True, help="LLM_MODEL-Tags")
    ap.add_argument("--parsers", nargs="+", choices=["text", "md"], default=None,
                    help="PDF-Engines (Default: beide bei .pdf; bei .docx ignoriert)")
    ap.add_argument("--out", default="eval_out", help="Ausgabeverzeichnis")
    ap.add_argument("--fresh", action="store_true",
                    help="Bereits vorhandene Ergebnis-Dateien ignorieren und neu laufen")
    args = ap.parse_args()

    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"FEHLER: Datei nicht gefunden: {input_path}")
        return 1
    ext = input_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        print(f"FEHLER: nicht unterstütztes Format {ext!r}. Erlaubt: .docx, .pdf")
        return 1

    if ext == ".pdf":
        parsers = args.parsers or ["text", "md"]
    else:  # .docx — the PDF engine has no effect
        if args.parsers:
            print("Hinweis: --parsers wird bei .docx ignoriert (kein PDF-Schritt).")
        parsers = ["n/a"]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem

    installed = await _installed_models()
    if installed is None:
        print(f"WARNUNG: LLM-Endpoint {config.LLM_BASE_URL} nicht erreichbar — "
              "es wird trotzdem versucht (Modell-Prüfung übersprungen).")
    else:
        missing = [m for m in args.models if m not in installed]
        if missing:
            print(f"Nicht installiert (werden übersprungen): {', '.join(missing)}")

    combos = [(p, m) for p in parsers for m in args.models]
    print(f"\nDatei:  {input_path}   ({ext})")
    print(f"Grid:   {len(parsers)} Engine(s) x {len(args.models)} Modell(e) = {len(combos)} Läufe")
    print(f"Endpoint: {config.LLM_BASE_URL}")
    print("Jeder Lauf fährt den vollen Graphen (Live-LLM + Live-APIs) — bei einer "
          "kompletten Arbeit je Kombination mehrere Minuten.\n")

    rows: list[dict] = []
    for i, (parser, model) in enumerate(combos, 1):
        head = f"[{i}/{len(combos)}] Engine={parser}  Modell={model}"
        combo_file = out_dir / f"{stem}__{_safe_name(parser)}__{_safe_name(model)}.json"

        if installed is not None and model not in installed:
            print(f"{head} → übersprungen (nicht installiert)")
            rows.append({"parser": parser, "model": model, "ok": False,
                         "note": "not-installed", "error": "not installed"})
            continue

        if combo_file.exists() and not args.fresh:
            cached = json.loads(combo_file.read_text(encoding="utf-8"))
            cached["note"] = "cached"
            rows.append(cached)
            print(f"{head} → aus Cache ({combo_file.name})")
            continue

        print(f"{head} …", flush=True)
        row = await _run_combo(str(input_path), parser, model)
        combo_file.write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
        rows.append(row)
        print(f"    {_fmt_row(row).strip()}")

    # --- final table ---------------------------------------------------------
    print("\n" + "=" * 78)
    print(f"EVAL-MATRIX  {input_path.name}")
    print("=" * 78)
    print(f"  {'Engine':<6} {'Modell':<26} {'Refs':>4}   Status (✓/⚠/✗/–)          Zeit")
    print("-" * 78)
    for row in rows:
        print(_fmt_row(row))
    print("=" * 78)

    md_path = _write_summary_md(out_dir, str(input_path), rows)
    print(f"\nZusammenfassung: {md_path}")
    print(f"Details je Kombination: {out_dir}\\{stem}__<engine>__<modell>.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
