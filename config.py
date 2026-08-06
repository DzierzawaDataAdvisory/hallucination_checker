"""Runtime configuration. Read from env so dev (small model, low VRAM) and
the deployment target share the same code.

LLM_MODEL defaults to nemotron-cascade-2 (30B MoE / 3B active, 256K context,
~24 GB — fits the ADA-class GPU on the deployment box). Low-VRAM dev machines
override it via the LLM_MODEL env var (e.g. gemma4:e2b); see
memory/dev_environment.md. The model may run in thinking or instruct mode —
graph.llm strips reasoning blocks so JSON parsing works either way, but
instruct mode is preferable for throughput.
"""
import os

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "nemotron-cascade-2")
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0.0"))
LLM_API_KEY = os.environ.get("LLM_API_KEY", "not-needed")

FUZZY_MATCH_THRESHOLD = float(os.environ.get("FUZZY_MATCH_THRESHOLD", "0.75"))
MAX_API_RETRIES = int(os.environ.get("MAX_API_RETRIES", "3"))
API_TIMEOUT_SECONDS = float(os.environ.get("API_TIMEOUT_SECONDS", "10"))
LLM_JSON_MAX_RETRIES = int(os.environ.get("LLM_JSON_MAX_RETRIES", "2"))

# How many references the graph verifies concurrently. Each reference runs an
# independent workflow (+ 1–2 LLM calls) via a LangGraph Send fan-out; this is
# the top-level `max_concurrency` passed to the graph run, so it caps how many
# per-reference workers (and thus simultaneous LLM/API calls) are in flight.
# 1 reproduces the old strictly-sequential behaviour. The sweet spot depends on
# whether the local LLM server batches requests (Ollama with OLLAMA_NUM_PARALLEL
# > 1, or vLLM): 4 gives a solid speedup while keeping outbound API load and the
# per-slot context window sane.
VERIFY_CONCURRENCY = max(1, int(os.environ.get("VERIFY_CONCURRENCY", "4")))

# Extraction is chunked: the bibliography is split at detected entry starts
# into chunks of at most this many characters, each parsed by its own LLM call
# (run concurrently, capped by VERIFY_CONCURRENCY). Smaller chunks → more
# parallelism and a smaller retry blast radius, but more prompt overhead.
# ~4000 chars ≈ 15–20 bibliography entries.
EXTRACT_CHUNK_CHARS = max(500, int(os.environ.get("EXTRACT_CHUNK_CHARS", "4000")))

# Skip the classify LLM call when the found metadata matches the reference
# deterministically (title fuzzy-equal AND year equal AND first-author surname
# present in the found author list). Saves one LLM call for every clean hit;
# ambiguous cases still go to the LLM. Set 0 to always classify via LLM.
DETERMINISTIC_VERIFY = os.environ.get("DETERMINISTIC_VERIFY", "1").lower() in ("1", "true", "yes", "on")

# Skip the title-search LLM picker when exactly one candidate's title matches
# unambiguously — the best similarity clears PICK_MATCH_RATIO *and* leads the
# runner-up by PICK_MATCH_MARGIN. Replayed against 126 real references
# (2026-08-03) this settled 67 of 113 picks and chose a different work than
# the LLM in none of them; raising the ratio to 0.95/0.98 only lowered
# coverage. Set 0 to always ask the model.
DETERMINISTIC_PICK = os.environ.get("DETERMINISTIC_PICK", "1").lower() in ("1", "true", "yes", "on")
PICK_MATCH_RATIO = float(os.environ.get("PICK_MATCH_RATIO", "0.92"))
PICK_MATCH_MARGIN = float(os.environ.get("PICK_MATCH_MARGIN", "0.05"))

# Parse the bibliography with the deterministic entry parser
# (services/entry_parser.py) instead of asking the LLM. Only entries the
# patterns cannot settle (`needs_llm`) still go to the model. Measured on two
# real theses (2026-08-06): 117 of 127 and 67 of 75 entries needed no call.
# Set 0 for the old behaviour — every entry through the LLM extractor.
DETERMINISTIC_EXTRACT = os.environ.get("DETERMINISTIC_EXTRACT", "1").lower() in ("1", "true", "yes", "on")

# Locate the bibliography of a .pdf via its table of contents (page range)
# instead of the heading/citation-pattern scan. Falls back to the scan when no
# usable table of contents is found. Ignored for .docx (no page numbers).
BIBLIOGRAPHY_VIA_TOC = os.environ.get("BIBLIOGRAPHY_VIA_TOC", "1").lower() in ("1", "true", "yes", "on")

# Retry a DOI or host name that the PDF's hyphenation broke
# ("10.1007/s12525021-00475-2", "dbs.unileipzig.de") with one hyphen inserted.
# Costs extra requests only on a failed lookup; set 0 to skip the probing.
REPAIR_IDENTIFIERS = os.environ.get("REPAIR_IDENTIFIERS", "1").lower() in ("1", "true", "yes", "on")

# Title similarity DETERMINISTIC_VERIFY demands before it will call a hit
# verified without asking the LLM. Same value as the pick gate, but a separate
# knob: the two decisions differ in what a wrong answer costs (a wrong pick is
# still checked by classify afterwards, a wrong verify is the final verdict).
VERIFY_MATCH_RATIO = float(os.environ.get("VERIFY_MATCH_RATIO", "0.92"))

USER_AGENT = "ReferenzPruefer/1.0 (lokale Abschlussarbeitspruefung)"

DOI_API_URL = "https://doi.org/{doi}"
CROSSREF_API_URL = "https://api.crossref.org/works/{doi}"
# Bibliographic search endpoint (query.bibliographic) — used by the title-search
# workflow. CrossRef is the authoritative index for publisher DOIs (ACM, IEEE,
# Springer, Elsevier), which Semantic Scholar / OpenAlex / arXiv often rank
# poorly or miss entirely.
CROSSREF_SEARCH_URL = "https://api.crossref.org/works"
SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
OPENALEX_URL = "https://api.openalex.org/works"
# https, not http: the http endpoint answers 301 and our clients don't follow
# redirects by default — every arXiv search silently returned nothing.
ARXIV_URL = "https://export.arxiv.org/api/query"

# Contact e-mail for the "polite pools" of OpenAlex and CrossRef. Both services
# prioritize requests that carry a mailto identifier; OpenAlex outright rejects
# anonymous search with HTTP 503 under load ("Anonymous search is temporarily
# rate-limited"). Empty → anonymous (OpenAlex then contributes nothing when
# their load shedding is active).
CONTACT_MAILTO = os.environ.get("CONTACT_MAILTO", "")
# Optional Semantic Scholar API key (free to request): a reliable 1 req/s
# instead of the shared anonymous pool, which 429s most requests under load.
S2_API_KEY = os.environ.get("S2_API_KEY", "")

CHECKPOINT_DB_PATH = os.environ.get("CHECKPOINT_DB_PATH", "checkpoints.db")
UPLOAD_DIR = os.environ.get("UPLOAD_DIR", "uploads")

# PDF text-extraction engine: "text" (PyMuPDF plain reading-order text layer,
# services/pdf_parser.py) or "md" (PyMuPDF4LLM structured Markdown,
# services/pdf_parser_md.py). Lets the two be A/B compared without code changes;
# recorded in run_config_snapshot so a report says which engine produced it.
PDF_PARSER = os.environ.get("PDF_PARSER", "text").lower()

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

# Live LLM output in the status UI. When on, llm_json_call streams (astream)
# instead of one-shot ainvoke and pushes each delta to a per-job sink so the
# browser can show the model's reasoning (thinking mode) or the answer forming
# (instruct mode) live. Default off: streaming forces the slower thinking mode
# on some models and the extra bookkeeping isn't free — keep the throughput
# path (ainvoke) untouched unless a reader actually wants to watch.
SHOW_LLM_OUTPUT = os.environ.get("SHOW_LLM_OUTPUT", "0").lower() in ("1", "true", "yes", "on")
# Rolling cap on the live-output buffer held per job (chars). The box shows the
# tail of the current LLM call; older text scrolls out so a long reasoning
# stream can't grow app.state.jobs unboundedly.
LLM_OUTPUT_BUFFER_CHARS = int(os.environ.get("LLM_OUTPUT_BUFFER_CHARS", "8000"))

# Hard caps on incoming/outgoing payloads so a single bad input can't OOM
# the process. 50 MB upload is generous for theses; 5 MB HTML covers all
# realistic academic landing pages with margin.
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(50 * 1024 * 1024)))
MAX_URL_RESPONSE_BYTES = int(os.environ.get("MAX_URL_RESPONSE_BYTES", str(5 * 1024 * 1024)))

# How long finished jobs are retained in the in-memory app.state.jobs dict
# before being evicted, plus an absolute LRU cap so a burst of uploads
# can't grow unboundedly.
JOB_RETENTION_HOURS = float(os.environ.get("JOB_RETENTION_HOURS", "24"))
MAX_JOBS_RETAINED = int(os.environ.get("MAX_JOBS_RETAINED", "50"))


def run_config_snapshot() -> dict:
    """Stable snapshot of the runtime knobs that affect a verification run.
    Persisted with each report so results stay reproducible even if env
    values change between runs."""
    return {
        "llm_model": LLM_MODEL,
        "llm_base_url": LLM_BASE_URL,
        "llm_temperature": LLM_TEMPERATURE,
        "fuzzy_match_threshold": FUZZY_MATCH_THRESHOLD,
        "max_api_retries": MAX_API_RETRIES,
        "llm_json_max_retries": LLM_JSON_MAX_RETRIES,
        "pdf_parser": PDF_PARSER,
        "verify_concurrency": VERIFY_CONCURRENCY,
        "extract_chunk_chars": EXTRACT_CHUNK_CHARS,
        "deterministic_verify": DETERMINISTIC_VERIFY,
        "deterministic_pick": DETERMINISTIC_PICK,
        "deterministic_extract": DETERMINISTIC_EXTRACT,
        "bibliography_via_toc": BIBLIOGRAPHY_VIA_TOC,
        "repair_identifiers": REPAIR_IDENTIFIERS,
        "pick_match_ratio": PICK_MATCH_RATIO,
        "pick_match_margin": PICK_MATCH_MARGIN,
        "verify_match_ratio": VERIFY_MATCH_RATIO,
    }
