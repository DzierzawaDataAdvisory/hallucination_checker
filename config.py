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

USER_AGENT = "ReferenzPruefer/1.0 (lokale Abschlussarbeitspruefung)"

DOI_API_URL = "https://doi.org/{doi}"
CROSSREF_API_URL = "https://api.crossref.org/works/{doi}"
SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
OPENALEX_URL = "https://api.openalex.org/works"
ARXIV_URL = "http://export.arxiv.org/api/query"

CHECKPOINT_DB_PATH = os.environ.get("CHECKPOINT_DB_PATH", "checkpoints.db")
UPLOAD_DIR = os.environ.get("UPLOAD_DIR", "uploads")

# PDF text-extraction engine: "text" (PyMuPDF plain reading-order text layer,
# services/pdf_parser.py) or "md" (PyMuPDF4LLM structured Markdown,
# services/pdf_parser_md.py). Lets the two be A/B compared without code changes;
# recorded in run_config_snapshot so a report says which engine produced it.
PDF_PARSER = os.environ.get("PDF_PARSER", "text").lower()

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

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
    }
