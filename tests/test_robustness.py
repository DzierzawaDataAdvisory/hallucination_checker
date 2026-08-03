"""Tests for the robustness layer added in iteration 2:
  - DOI normalization
  - URL fetcher response-size cap
  - Thin-metadata cap in classify_result
  - Job eviction in main._evict_old_jobs
"""
from __future__ import annotations

import time

import httpx
import pytest

import config
import graph.nodes as nodes
from graph.state import Pending, Reference, VerificationResult
from main import _evict_old_jobs
from services.external_apis import normalize_doi
from services.url_fetcher import URLFetchError, fetch_url_metadata


# ---------------------------------------------------------------------------
# normalize_doi
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("10.1038/nature14539", "10.1038/nature14539"),
    ("  10.1038/nature14539  ", "10.1038/nature14539"),
    ("doi:10.1038/nature14539", "10.1038/nature14539"),
    ("DOI:10.1038/nature14539", "10.1038/nature14539"),
    ("https://doi.org/10.1038/nature14539", "10.1038/nature14539"),
    ("http://dx.doi.org/10.1038/nature14539", "10.1038/nature14539"),
    ("doi.org/10.1038/nature14539", "10.1038/nature14539"),
    # Trailing punctuation often dragged in from citation strings.
    ("10.1038/nature14539.", "10.1038/nature14539"),
    ("10.1038/nature14539,", "10.1038/nature14539"),
])
def test_normalize_doi_strips_common_prefixes(raw, expected):
    assert normalize_doi(raw) == expected


def test_normalize_doi_returns_empty_for_empty():
    assert normalize_doi("") == ""
    assert normalize_doi("   ") == ""


def test_normalize_doi_leaves_garbage_alone():
    """Caller is responsible for the '10.…' check; normalize doesn't validate."""
    assert normalize_doi("not-a-doi") == "not-a-doi"


# ---------------------------------------------------------------------------
# URL fetcher size cap
# ---------------------------------------------------------------------------

def _install_mock_transport(monkeypatch, handler):
    """Inject an httpx.MockTransport into url_fetcher's AsyncClient construction."""
    import services.url_fetcher as uf

    real_async_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(uf.httpx, "AsyncClient", factory)


async def test_url_fetch_rejects_oversize_content_length(monkeypatch):
    """A response declaring Content-Length above the cap fails fast — no body read."""
    monkeypatch.setattr(config, "MAX_URL_RESPONSE_BYTES", 1024)

    def handler(request):
        return httpx.Response(
            200,
            headers={"content-length": "999999"},
            content=b"<html></html>",  # actual body small; we test the header path
        )

    _install_mock_transport(monkeypatch, handler)
    with pytest.raises(URLFetchError, match="Content-Length"):
        await fetch_url_metadata("https://example.com/huge")


async def test_url_fetch_aborts_oversize_streamed_body(monkeypatch):
    """Without a Content-Length header (chunked-style), the streaming loop
    must still cap once the accumulated bytes exceed the limit."""
    monkeypatch.setattr(config, "MAX_URL_RESPONSE_BYTES", 2048)

    class _NoCLStream(httpx.AsyncByteStream):
        """Async byte stream that yields fixed chunks. Constructing the
        Response with stream= (rather than content=) avoids httpx auto-
        setting a Content-Length header, so the streaming cap is the path
        actually exercised here."""
        async def __aiter__(self):
            # Yield 8 × 1 KB so accumulator passes the 2 KB cap mid-stream.
            for _ in range(8):
                yield b"x" * 1024

        async def aclose(self):
            return None

    def handler(request):
        return httpx.Response(200, stream=_NoCLStream())

    _install_mock_transport(monkeypatch, handler)
    with pytest.raises(URLFetchError, match="Abbruch"):
        await fetch_url_metadata("https://example.com/streamed")


async def test_url_fetch_under_cap_succeeds(monkeypatch):
    monkeypatch.setattr(config, "MAX_URL_RESPONSE_BYTES", 100_000)

    def handler(request):
        return httpx.Response(
            200,
            content=b"<html><head><title>Hello</title></head><body></body></html>",
        )

    _install_mock_transport(monkeypatch, handler)
    out = await fetch_url_metadata("https://example.com/small")
    assert out is not None
    assert out["title"] == "Hello"


# ---------------------------------------------------------------------------
# Thin-metadata cap in classify_result
# ---------------------------------------------------------------------------

async def test_classify_caps_verified_when_metadata_too_thin(monkeypatch):
    """LLM saying 'verified' on a single-signal metadata blob (e.g., just a
    title from a bare og:title page) must be downgraded to mismatch."""
    async def fake_llm(system, user, schema, max_retries=None, label="unlabelled"):
        return schema(status="verified", final_confidence=0.9, reasoning="passt")

    monkeypatch.setattr(nodes, "llm_json_call", fake_llm)

    ref = Reference(raw_text="...", url="https://example.com/", title="X")
    state = {
        "current_index": 0,
        "raw_references": [ref],
        "pending": Pending(
            workflow="url",
            found_metadata={"title": "X"},  # ONE signal only
            discrepancies=[],
            confidence=1.0,
        ),
    }
    out = await nodes.classify_result(state)
    result: VerificationResult = out["results"][0]
    assert result.status == "mismatch"
    assert any("Metadaten zu dünn" in d for d in result.discrepancies)
    assert any("dünn" in step for step in result.trace) or any(
        "gecappt" in step for step in result.trace
    )


async def test_classify_does_not_cap_when_metadata_is_rich(monkeypatch):
    """Two or more signals (title + year here) → no downgrade."""
    async def fake_llm(system, user, schema, max_retries=None, label="unlabelled"):
        return schema(status="verified", final_confidence=0.9, reasoning="passt")

    monkeypatch.setattr(nodes, "llm_json_call", fake_llm)

    ref = Reference(raw_text="...", doi="10.1/x", title="X", year=2020)
    state = {
        "current_index": 0,
        "raw_references": [ref],
        "pending": Pending(
            workflow="doi",
            found_metadata={"title": "X", "year": 2020},
            discrepancies=[],
            confidence=1.0,
        ),
    }
    out = await nodes.classify_result(state)
    assert out["results"][0].status == "verified"


async def test_classify_does_not_cap_mismatch(monkeypatch):
    """The cap only triggers on 'verified' — mismatch stays mismatch."""
    async def fake_llm(system, user, schema, max_retries=None, label="unlabelled"):
        return schema(status="mismatch", final_confidence=0.4, reasoning="weicht ab")

    monkeypatch.setattr(nodes, "llm_json_call", fake_llm)

    ref = Reference(raw_text="...", doi="10.1/x", title="X")
    state = {
        "current_index": 0,
        "raw_references": [ref],
        "pending": Pending(
            workflow="doi",
            found_metadata={"title": "X"},  # thin, but status is mismatch already
            discrepancies=[],
            confidence=1.0,
        ),
    }
    out = await nodes.classify_result(state)
    assert out["results"][0].status == "mismatch"


# ---------------------------------------------------------------------------
# _evict_old_jobs (LRU + TTL)
# ---------------------------------------------------------------------------

def _job(status: str, finished_at: float | None) -> dict:
    return {
        "status": status,
        "progress": {"current": 0, "total": None},
        "current_ref": None,
        "phase": "",
        "phase_node": None,
        "result": None,
        "error": None,
        "created_at": finished_at or time.time(),
        "finished_at": finished_at,
    }


def test_evict_drops_finished_jobs_past_ttl(monkeypatch):
    monkeypatch.setattr(config, "JOB_RETENTION_HOURS", 1.0)
    monkeypatch.setattr(config, "MAX_JOBS_RETAINED", 100)
    now = time.time()
    jobs = {
        "old": _job("done", finished_at=now - 3600 * 5),  # 5h old
        "fresh": _job("done", finished_at=now - 60),  # 1 min old
        "running": _job("running", finished_at=None),
    }
    _evict_old_jobs(jobs)
    assert "old" not in jobs
    assert "fresh" in jobs
    assert "running" in jobs


def test_evict_enforces_lru_cap(monkeypatch):
    monkeypatch.setattr(config, "JOB_RETENTION_HOURS", 1000.0)  # TTL doesn't apply
    monkeypatch.setattr(config, "MAX_JOBS_RETAINED", 3)
    now = time.time()
    jobs = {
        "j1": _job("done", finished_at=now - 100),
        "j2": _job("done", finished_at=now - 80),
        "j3": _job("done", finished_at=now - 60),
        "j4": _job("done", finished_at=now - 40),
        "j5": _job("done", finished_at=now - 20),
    }
    _evict_old_jobs(jobs)
    # Cap is 3 → drop the two oldest (j1, j2).
    assert "j1" not in jobs
    assert "j2" not in jobs
    assert {"j3", "j4", "j5"} <= jobs.keys()


def test_evict_never_drops_running_jobs(monkeypatch):
    monkeypatch.setattr(config, "JOB_RETENTION_HOURS", 0.0001)  # everything expired
    monkeypatch.setattr(config, "MAX_JOBS_RETAINED", 1)
    now = time.time()
    jobs = {
        "r1": _job("running", finished_at=None),
        "r2": _job("running", finished_at=None),
        "r3": _job("running", finished_at=None),
    }
    _evict_old_jobs(jobs)
    # Cap = 1 but all are running — they all survive.
    assert len(jobs) == 3
