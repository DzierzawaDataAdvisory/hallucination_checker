"""Smoke test: run the full graph against a synthetic .docx and print the report.

Hits the live local LLM (LLM_BASE_URL / LLM_MODEL) and the live public
metadata APIs. Use as a sanity check after touching graph or workflow code.

Usage:
    .venv\\Scripts\\python.exe scripts\\smoke_test.py
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

# Allow running from anywhere — make repo root importable.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Windows PowerShell defaults to cp1252; force UTF-8 so the German + symbols
# in our output don't crash print().
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import aiosqlite
from docx import Document
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

import config
from graph.graph import build_graph


# A bibliography that exercises every routing path:
#   - DOI workflow: He et al., LeCun et al.
#   - URL workflow: Chen et al. (arXiv abstract page)
#   - title-search: Vaswani et al., Goodfellow, Mitchell
#   - DOI workflow → 404: Doe (deliberately fake)
SAMPLE_BIBLIOGRAPHY = [
    "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., "
    "Kaiser, L., & Polosukhin, I. (2017). Attention Is All You Need. "
    "Advances in Neural Information Processing Systems, 30.",

    "He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image "
    "Recognition. Proceedings of the IEEE Conference on Computer Vision and Pattern "
    "Recognition (CVPR), 770–778. doi:10.1109/CVPR.2016.90",

    "LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. Nature, 521(7553), "
    "436–444. https://doi.org/10.1038/nature14539",

    "Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A Simple Framework "
    "for Contrastive Learning of Visual Representations. "
    "https://arxiv.org/abs/2002.05709",

    "Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press.",

    "Mitchell, T. M. (1997). Machine Learning. McGraw-Hill.",

    "Doe, J. (2099). Eine vollständig erfundene Studie zur Halluzinationsprüfung. "
    "Journal of Imaginary Research, 1(1), 1–10. doi:10.99999/fake.invented.2099",
]


def make_sample_docx(path: Path) -> None:
    doc = Document()
    doc.add_heading("Einleitung", level=1)
    doc.add_paragraph(
        "Dies ist eine kurze Beispielarbeit, die als Smoke-Test für den "
        "Referenzprüfer dient. Sie enthält absichtlich Quellen mit DOI, "
        "URL, reinem Titel sowie eine erfundene DOI."
    )
    doc.add_heading("Hauptteil", level=1)
    doc.add_paragraph("Hier stünde der eigentliche Inhalt der Arbeit.")
    doc.add_heading("Literaturverzeichnis", level=1)
    for entry in SAMPLE_BIBLIOGRAPHY:
        doc.add_paragraph(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))


def _truncate(text: str | None, length: int = 70) -> str:
    if not text:
        return "—"
    return text if len(text) <= length else text[: length - 1] + "…"


async def run(docx_path: Path) -> dict:
    """Compile graph + run it. Returns the final state."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "smoke_checkpoints.db"
        conn = await aiosqlite.connect(str(db_path))
        try:
            saver = AsyncSqliteSaver(conn)
            await saver.setup()
            graph = build_graph().compile(checkpointer=saver)

            initial = {
                "docx_path": str(docx_path),
                "literature_text": "",
                "raw_references": [],
                "results": [],
                "errors": [],
                "current_index": 0,
            }
            cfg = {
                "configurable": {"thread_id": "smoke-test"},
                "recursion_limit": 200,
                "max_concurrency": config.VERIFY_CONCURRENCY,
            }

            total = 0
            done = 0
            final_state: dict | None = None
            # References fan out and finish concurrently, so print each
            # verify_one completion from the "updates" stream (a cursor no
            # longer advances). "values" gives us the total + final state.
            async for kind, payload in graph.astream(
                initial, config=cfg, stream_mode=["values", "updates"]
            ):
                if kind == "values":
                    final_state = payload
                    total = len(payload.get("raw_references") or []) or total
                elif "verify_one" in payload:
                    for r in (payload["verify_one"] or {}).get("results") or []:
                        done += 1
                        title = _truncate(r.reference.title or r.reference.raw_text, 60)
                        print(f"  [{done}/{total}] {title}", flush=True)
            return final_state or {}
        finally:
            await conn.close()


def print_report(state: dict) -> None:
    summary = state.get("summary") or {}
    results = state.get("results") or []
    errors = state.get("errors") or []

    print()
    print("=" * 78)
    print(f"GEPRÜFT: {summary.get('total', 0)} Quellen")
    print(f"  ✓ Verifiziert:    {summary.get('verified', 0)}")
    print(f"  ⚠ Abweichungen:   {summary.get('mismatch', 0)}")
    print(f"  ✗ Nicht gefunden: {summary.get('not_found', 0)}")
    print(f"  – Übersprungen:   {summary.get('skipped', 0)}")
    print("=" * 78)

    sym_for = {"verified": "✓", "mismatch": "⚠", "not_found": "✗", "skipped": "–"}
    for i, r in enumerate(results, 1):
        sym = sym_for.get(r.status, "?")
        title = _truncate(r.reference.title or r.reference.raw_text, 70)
        print(f"\n{sym}  [{i}] {title}")
        print(f"    Workflow:   {r.workflow_used}    Konfidenz: {r.confidence:.2f}")
        if r.reference.doi:
            print(f"    DOI:        {r.reference.doi}")
        if r.reference.url:
            print(f"    URL:        {r.reference.url}")
        if r.discrepancies:
            print(f"    Abweichungen:")
            for d in r.discrepancies:
                print(f"      - {d}")
        print(f"    Begründung: {_truncate(r.reasoning, 200)}")

    if errors:
        print()
        print(f"Warnungen während des Laufs ({len(errors)}):")
        for e in errors:
            print(f"  - {e}")


async def main() -> int:
    docx_path = REPO_ROOT / "tests" / "fixtures" / "sample_thesis.docx"
    if not docx_path.exists():
        print(f"Erzeuge Beispiel-Dokument: {docx_path}")
        make_sample_docx(docx_path)

    print(f"LLM:    {config.LLM_MODEL} @ {config.LLM_BASE_URL}")
    print(f"Datei:  {docx_path}")
    print(f"Refs:   {len(SAMPLE_BIBLIOGRAPHY)} (erwartet)")
    print()
    print("Lauf …")

    try:
        state = await run(docx_path)
    except Exception as e:
        print(f"\nFEHLER: Graph-Lauf abgebrochen: {type(e).__name__}: {e}")
        return 1

    # Persist state before printing so a crash in the formatter doesn't
    # discard ~5 min of LLM work.
    dump_path = REPO_ROOT / "tests" / "fixtures" / "smoke_state.json"
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    dump_path.write_text(
        json.dumps(state, default=_serialize, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nState gespeichert: {dump_path}")

    print_report(state)
    return 0


def _serialize(obj):
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    raise TypeError(f"not serializable: {type(obj).__name__}")


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
