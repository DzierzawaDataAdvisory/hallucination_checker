"""Runtime configuration. Read from env so dev (small model, low VRAM) and
prod (qwen2.5:32b) share the same code.
"""
import os

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "gemma4:e4b")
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
