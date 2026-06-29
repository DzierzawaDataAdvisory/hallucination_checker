"""Compare local LLMs at the three call sites the verification graph uses.

Runs each fixture against each model, hitting the *real* production prompts
imported from `graph.nodes` and `graph.workflows`. Reports JSON validity,
schema validity, attempts used, and wall-clock latency.

Usage (PowerShell):

    # Ollama (if the tag is available locally):
    $env:LLM_BASE_URL = "http://localhost:11434/v1"
    python -m tools.eval_models `
        --models qwen2.5:32b qwen3:30b-a3b qwen3:32b granite4.1:30b-instruct `
        --runs 2

    # vLLM with the HuggingFace ID for Granite 4.1 (drop-in OpenAI endpoint):
    #   vllm serve ibm-granite/granite-4.1-30b-instruct --quantization fp8
    # then point LLM_BASE_URL at vLLM and pass the HF id as the model name.

Candidate field for a 32 GB ADA5000:
  - granite-4.1-30b-instruct  (FP8) — quality candidate, strong instruction following
  - qwen3-30b-a3b             (MoE, ~3B active) — speed candidate
  - qwen3-32b                 (dense, Q4) — Qwen3 quality reference
  - granite-4.1-8b-instruct   — throughput-over-quality option
  - qwen2.5-32b               (spec baseline)

The script does not talk to any external API — only the local LLM endpoint.
The "pick" and "classify" fixtures use synthetic candidate/metadata blobs so
the eval is fully offline w.r.t. CrossRef/S2/OpenAlex/arXiv.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import statistics
import time
from typing import Any, Callable, Awaitable

import config
from graph import llm as llm_module
from graph.llm import LLMJSONError, llm_json_call
from graph.nodes import (
    CLASSIFY_SYSTEM_PROMPT,
    CLASSIFY_USER_TEMPLATE,
    EXTRACT_SYSTEM_PROMPT,
    EXTRACT_USER_TEMPLATE,
    _Classification,
    _REFERENCES_ADAPTER,
)
from graph.state import Reference
from graph.workflows import (
    _PICK_SYSTEM_PROMPT,
    _PICK_USER_TEMPLATE,
    _PickResult,
)


# ---------------------------------------------------------------------------
# Fixtures — small but representative; deliberately mixes clean and messy refs
# ---------------------------------------------------------------------------

EXTRACT_FIXTURE = """Müller, A. und Schmidt, B. (2021). Vergleich von Transformer-Architekturen für deutsche NLP-Aufgaben. Zeitschrift für Computerlinguistik, 45(3), 123–145. https://doi.org/10.1234/zfcl.2021.45.123

Vaswani, A., Shazeer, N., Parmar, N. et al. (2017). Attention Is All You Need. In: Advances in Neural Information Processing Systems 30. arXiv:1706.03762.

Goodfellow, I., Bengio, Y. und Courville, A. (2016). Deep Learning. MIT Press, Cambridge, MA. ISBN 978-0-262-03561-3.

Bundesministerium für Bildung und Forschung (2023). Strategie Künstliche Intelligenz der Bundesregierung — Fortschreibung 2023. Online verfügbar unter: https://www.bmbf.de/SharedDocs/Publikationen/de/bmbf/7/31562_KI-Strategie.html (Zugriff: 14.04.2024).
"""

PICK_REF = Reference(
    raw_text="Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS.",
    authors=["Vaswani, A.", "Shazeer, N.", "Parmar, N."],
    title="Attention Is All You Need",
    year=2017,
    ref_type="conference",
)

PICK_CANDIDATES = [
    {"_source": "s2", "title": "Attention Is All You Need", "authors": ["Ashish Vaswani", "Noam Shazeer", "Niki Parmar"], "year": 2017, "doi": "10.48550/arXiv.1706.03762"},
    {"_source": "openalex", "title": "Attention is all you need", "authors": ["Ashish Vaswani"], "year": 2017, "doi": None},
    {"_source": "arxiv", "title": "Attention Is All You Need", "authors": ["A Vaswani"], "year": 2017, "doi": "10.48550/arXiv.1706.03762"},
    {"_source": "s2", "title": "Self-Attention with Relative Position Representations", "authors": ["Peter Shaw", "Jakob Uszkoreit"], "year": 2018, "doi": "10.18653/v1/N18-2074"},
    {"_source": "openalex", "title": "Effective Approaches to Attention-based Neural Machine Translation", "authors": ["Minh-Thang Luong"], "year": 2015, "doi": None},
    {"_source": "s2", "title": "Attention Is Not All You Need", "authors": ["Yihe Dong"], "year": 2021, "doi": None},
    {"_source": "openalex", "title": "Transformer-XL: Attentive Language Models", "authors": ["Zihang Dai"], "year": 2019, "doi": None},
    {"_source": "arxiv", "title": "Reformer: The Efficient Transformer", "authors": ["Nikita Kitaev"], "year": 2020, "doi": None},
    {"_source": "s2", "title": "Longformer: The Long-Document Transformer", "authors": ["Iz Beltagy"], "year": 2020, "doi": None},
]

CLASSIFY_CASES = [
    # (label, reference, found_metadata, discrepancies, confidence, expected_status)
    (
        "exact_match",
        Reference(
            raw_text="Vaswani et al. 2017",
            authors=["Vaswani, A.", "Shazeer, N."],
            title="Attention Is All You Need",
            year=2017,
            ref_type="conference",
        ),
        {
            "title": "Attention Is All You Need",
            "authors": ["Ashish Vaswani", "Noam Shazeer", "Niki Parmar"],
            "year": 2017,
            "doi": "10.48550/arXiv.1706.03762",
            "container_title": "NeurIPS",
            "type": "conference-paper",
        },
        [],
        0.92,
        "verified",
    ),
    (
        "year_mismatch",
        Reference(
            raw_text="Vaswani et al. 2018",
            authors=["Vaswani, A."],
            title="Attention Is All You Need",
            year=2018,
            ref_type="conference",
        ),
        {
            "title": "Attention Is All You Need",
            "authors": ["Ashish Vaswani"],
            "year": 2017,
            "doi": "10.48550/arXiv.1706.03762",
        },
        ["Jahr unterschiedlich: 2018 vs. 2017"],
        0.85,
        "mismatch",
    ),
    (
        "completely_wrong_paper",
        Reference(
            raw_text="Smith, J. (2019). Studies of quantum cats.",
            authors=["Smith, J."],
            title="Studies of quantum cats",
            year=2019,
            ref_type="article",
        ),
        {
            "title": "Convolutional Networks for Image Classification",
            "authors": ["Alex Krizhevsky"],
            "year": 2012,
            "doi": None,
        },
        [],
        0.30,
        "mismatch",  # ideally; some models may say not_found
    ),
]


# ---------------------------------------------------------------------------
# Eval harness
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class CallResult:
    model: str
    call_site: str
    case: str
    ok: bool
    latency_s: float
    error: str | None = None
    extra: str = ""


async def _time_call(coro_fn: Callable[[], Awaitable[Any]]) -> tuple[Any, float, str | None]:
    started = time.monotonic()
    try:
        result = await coro_fn()
        return result, time.monotonic() - started, None
    except LLMJSONError as e:
        return None, time.monotonic() - started, f"LLMJSONError: {e}"
    except Exception as e:
        return None, time.monotonic() - started, f"{type(e).__name__}: {e}"


async def run_extract() -> tuple[bool, str]:
    refs, _, err = await _time_call(
        lambda: llm_json_call(
            EXTRACT_SYSTEM_PROMPT,
            EXTRACT_USER_TEMPLATE.format(literature_text=EXTRACT_FIXTURE),
            _REFERENCES_ADAPTER,
        )
    )
    if err:
        return False, err
    # Sanity: expect 4 entries; allow ±1 because some models split/merge edge entries.
    n = len(refs)
    titles = [r.title for r in refs if r.title]
    has_attention = any("Attention" in (t or "") for t in titles)
    has_doi = any(r.doi for r in refs)
    ok = 3 <= n <= 5 and has_attention and has_doi
    return ok, f"n={n}, has_attention={has_attention}, has_doi={has_doi}"


async def run_pick() -> tuple[bool, str]:
    block_lines = []
    for idx, c in enumerate(PICK_CANDIDATES):
        authors = "; ".join(c.get("authors") or []) or "—"
        block_lines.append(
            f"[{idx}] {c.get('_source', '?')} | "
            f"Titel: {c.get('title') or '—'} | "
            f"Autoren: {authors} | "
            f"Jahr: {c.get('year') or '—'} | "
            f"DOI: {c.get('doi') or '—'}"
        )
    pick, _, err = await _time_call(
        lambda: llm_json_call(
            _PICK_SYSTEM_PROMPT,
            _PICK_USER_TEMPLATE.format(
                reference_json=PICK_REF.model_dump_json(),
                candidates_block="\n".join(block_lines),
            ),
            _PickResult,
        )
    )
    if err:
        return False, err
    # Correct pick is index 0, 1, or 2 (the three Vaswani 2017 hits).
    ok = pick.best_match_index in {0, 1, 2} and pick.confidence >= 0.5
    return ok, f"idx={pick.best_match_index}, conf={pick.confidence:.2f}"


async def run_classify(case_label: str, ref: Reference, meta: dict, discr: list[str], conf: float, expected: str) -> tuple[bool, str]:
    result, _, err = await _time_call(
        lambda: llm_json_call(
            CLASSIFY_SYSTEM_PROMPT,
            CLASSIFY_USER_TEMPLATE.format(
                reference_json=ref.model_dump_json(),
                found_metadata_json=json.dumps(meta, ensure_ascii=False),
                discrepancies_list=json.dumps(discr, ensure_ascii=False),
                confidence=f"{conf:.2f}",
            ),
            _Classification,
        )
    )
    if err:
        return False, err
    ok = result.status == expected
    return ok, f"status={result.status} (want {expected}), conf={result.final_confidence:.2f}"


def _switch_model(model: str) -> None:
    """Force `graph.llm.get_llm()` to rebuild against the new model."""
    config.LLM_MODEL = model
    llm_module._llm = None  # invalidate the cached client


async def eval_one_model(model: str, runs: int, sites: set[str]) -> list[CallResult]:
    _switch_model(model)
    out: list[CallResult] = []

    async def _record(site: str, case: str, fn: Callable[[], Awaitable[tuple[bool, str]]]) -> None:
        for run_idx in range(runs):
            started = time.monotonic()
            ok = False
            extra = ""
            err: str | None = None
            try:
                ok, extra = await fn()
            except Exception as e:  # defensive — _time_call already catches
                err = f"{type(e).__name__}: {e}"
            latency = time.monotonic() - started
            out.append(CallResult(model, site, f"{case}#{run_idx + 1}", ok, latency, err, extra))

    if "extract" in sites:
        await _record("extract", "bibliography", run_extract)
    if "pick" in sites:
        await _record("pick", "vaswani_9cand", run_pick)
    if "classify" in sites:
        for label, ref, meta, discr, conf, expected in CLASSIFY_CASES:
            await _record("classify", label, lambda r=ref, m=meta, d=discr, c=conf, e=expected, l=label: run_classify(l, r, m, d, c, e))

    return out


def _summarize(rows: list[CallResult]) -> None:
    by_model: dict[str, list[CallResult]] = {}
    for r in rows:
        by_model.setdefault(r.model, []).append(r)

    print()
    print("## Per-model summary")
    print()
    print("| Model | n | ok | success rate | mean latency | p95 latency |")
    print("|---|---:|---:|---:|---:|---:|")
    for model, results in by_model.items():
        n = len(results)
        ok = sum(1 for r in results if r.ok)
        latencies = sorted(r.latency_s for r in results)
        mean = statistics.mean(latencies)
        p95 = latencies[max(0, int(0.95 * n) - 1)] if n else 0.0
        print(f"| `{model}` | {n} | {ok} | {ok / n:.0%} | {mean:.2f}s | {p95:.2f}s |")

    print()
    print("## Per-call-site breakdown")
    print()
    print("| Model | Site | Case | OK | Latency | Detail |")
    print("|---|---|---|:-:|---:|---|")
    for r in rows:
        mark = "✓" if r.ok else "✗"
        detail = r.error or r.extra
        # Markdown-safe single line
        detail = detail.replace("|", "\\|").replace("\n", " ⏎ ")
        if len(detail) > 80:
            detail = detail[:77] + "..."
        print(f"| `{r.model}` | {r.call_site} | {r.case} | {mark} | {r.latency_s:.2f}s | {detail} |")


async def main_async(models: list[str], runs: int, sites: set[str]) -> None:
    all_rows: list[CallResult] = []
    for model in models:
        print(f"\n=== {model} ===", flush=True)
        rows = await eval_one_model(model, runs, sites)
        for r in rows:
            mark = "OK " if r.ok else "ERR"
            detail = (r.error or r.extra)[:120]
            print(f"  [{mark}] {r.call_site}/{r.case}  {r.latency_s:5.2f}s  {detail}", flush=True)
        all_rows.extend(rows)
    _summarize(all_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="One or more model names as known to your local OpenAI-compatible endpoint (e.g. 'qwen3:30b-a3b').",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="How often to repeat each fixture per model (default 1). >=2 reveals variance even at temperature=0.",
    )
    parser.add_argument(
        "--sites",
        nargs="+",
        choices=["extract", "pick", "classify"],
        default=["extract", "pick", "classify"],
        help="Which call sites to evaluate (default: all three).",
    )
    args = parser.parse_args()
    asyncio.run(main_async(args.models, args.runs, set(args.sites)))


if __name__ == "__main__":
    main()
