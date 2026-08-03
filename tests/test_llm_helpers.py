"""Tests for the LLM JSON helper: fence stripping, payload extraction, retries."""
from __future__ import annotations

import pytest
from pydantic import BaseModel, TypeAdapter

import config
import services.timing as timing
from graph.llm import (
    LLMJSONError,
    _extract_json_payload,
    _strip_fences,
    _strip_reasoning,
    llm_json_call,
    set_output_sink,
)


# ---------------------------------------------------------------------------
# Fence stripping
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("{\"a\": 1}", "{\"a\": 1}"),
    ("```json\n{\"a\": 1}\n```", "{\"a\": 1}"),
    ("```\n{\"a\": 1}\n```", "{\"a\": 1}"),
    ("  ```json\n[1, 2, 3]\n```  ", "[1, 2, 3]"),
])
def test_strip_fences(text, expected):
    assert _strip_fences(text) == expected


# ---------------------------------------------------------------------------
# Reasoning-block stripping (thinking models: nemotron-cascade-2, qwen3, …)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ('{"a": 1}', '{"a": 1}'),                                  # no think block
    ('<think>reasoning</think>{"a": 1}', '{"a": 1}'),
    ('<think>\nmulti\nline\n</think>\n[1, 2]', '[1, 2]'),
    ('<think>weighing {fake: braces}</think>{"a": 1}', '{"a": 1}'),
    ('reasoning leaked</think>{"a": 1}', '{"a": 1}'),          # stray closing tag
])
def test_strip_reasoning(text, expected):
    assert _strip_reasoning(text) == expected


def test_extract_payload_ignores_braces_inside_think_block():
    """Braces inside the reasoning must not be mistaken for the JSON answer."""
    text = '<think>The object should be {status: ok}</think>{"a": 1}'
    assert _extract_json_payload(text) == '{"a": 1}'


async def test_llm_call_parses_after_thinking_block(fake_llm):
    fake = fake_llm(
        '<think>Compare the metadata. Looks like a match.</think>\n'
        '{"status": "verified", "confidence": 0.9}'
    )
    result = await llm_json_call("sys", "user", _Result)
    assert result.status == "verified"
    assert result.confidence == 0.9
    assert len(fake.calls) == 1


# ---------------------------------------------------------------------------
# Payload extraction
# ---------------------------------------------------------------------------

def test_extract_payload_array():
    text = "[{\"a\": 1}, {\"b\": 2}]"
    assert _extract_json_payload(text) == "[{\"a\": 1}, {\"b\": 2}]"


def test_extract_payload_object():
    text = "{\"a\": 1}"
    assert _extract_json_payload(text) == "{\"a\": 1}"


def test_extract_payload_with_prose_preamble():
    text = "Hier ist das JSON: {\"a\": 1}"
    assert _extract_json_payload(text) == "{\"a\": 1}"


def test_extract_payload_with_trailing_prose():
    text = "{\"a\": 1}\n\nHoffentlich passt das."
    assert _extract_json_payload(text) == "{\"a\": 1}"


def test_extract_payload_strips_fences_and_prose():
    text = "Sicher! ```json\n[1, 2, 3]\n``` Fertig."
    # Fence handling kicks in only when text *starts* with ```. The
    # outermost-bracket fallback should still extract the array.
    assert _extract_json_payload(text) == "[1, 2, 3]"


def test_extract_payload_object_before_array_picks_object():
    """When both `{` and `[` appear, take whichever comes first."""
    text = "{\"a\": [1, 2]}"
    assert _extract_json_payload(text) == "{\"a\": [1, 2]}"


# ---------------------------------------------------------------------------
# llm_json_call: end-to-end with a fake LLM
# ---------------------------------------------------------------------------

class _Result(BaseModel):
    status: str
    confidence: float


async def test_first_attempt_succeeds(fake_llm):
    fake = fake_llm('{"status": "verified", "confidence": 0.9}')
    result = await llm_json_call("sys", "user", _Result)
    assert isinstance(result, _Result)
    assert result.status == "verified"
    assert result.confidence == 0.9
    assert len(fake.calls) == 1


async def test_retries_on_invalid_json_then_succeeds(fake_llm):
    fake = fake_llm(
        "this is not json",
        '{"status": "verified", "confidence": 0.5}',
    )
    result = await llm_json_call("sys", "user", _Result)
    assert result.status == "verified"
    assert len(fake.calls) == 2
    # Retry message should reference the failure.
    assert any("JSON" in m for m in fake.calls[1])


async def test_recovers_from_fenced_response(fake_llm):
    fake = fake_llm("```json\n{\"status\": \"mismatch\", \"confidence\": 0.1}\n```")
    result = await llm_json_call("sys", "user", _Result)
    assert result.status == "mismatch"
    assert len(fake.calls) == 1


async def test_retries_on_schema_violation(fake_llm):
    """Valid JSON but wrong types must trigger a retry."""
    fake_llm(
        '{"status": "verified", "confidence": "high"}',  # confidence not float
        '{"status": "verified", "confidence": 0.8}',
    )
    result = await llm_json_call("sys", "user", _Result)
    assert result.confidence == 0.8


async def test_raises_after_exhausting_retries(fake_llm):
    fake_llm("nope", "still not json", "junk")
    with pytest.raises(LLMJSONError):
        # Default max_retries = 2 → 3 attempts total
        await llm_json_call("sys", "user", _Result, max_retries=2)


# ---------------------------------------------------------------------------
# Live-output streaming (SHOW_LLM_OUTPUT): reasoning + answer reach the sink
# ---------------------------------------------------------------------------

@pytest.fixture
def streaming_enabled(monkeypatch):
    """Turn on SHOW_LLM_OUTPUT and guarantee the ContextVar sink is cleared
    afterwards so it can't leak into other tests."""
    monkeypatch.setattr(config, "SHOW_LLM_OUTPUT", True)
    yield
    set_output_sink(None)


async def test_streaming_forwards_reasoning_and_answer_to_sink(fake_llm, streaming_enabled):
    fake = fake_llm(
        '<think>Compare the metadata, looks like a match.</think>'
        '{"status": "verified", "confidence": 0.9}'
    )
    events: list[tuple[str, str]] = []
    set_output_sink(lambda delta, kind: events.append((kind, delta)))

    result = await llm_json_call("sys", "user", _Result)

    assert result.status == "verified"
    assert len(fake.calls) == 1
    kinds = [k for k, _ in events]
    assert kinds[0] == "reset"                       # box cleared first
    assert "reasoning" in kinds                       # thinking prose forwarded
    assert "answer" in kinds                          # response tokens forwarded
    reasoning = "".join(d for k, d in events if k == "reasoning")
    answer = "".join(d for k, d in events if k == "answer")
    assert "looks like a match" in reasoning
    assert answer == '{"status": "verified", "confidence": 0.9}'


async def test_streaming_resets_box_on_each_retry(fake_llm, streaming_enabled):
    fake_llm("not json", '{"status": "verified", "confidence": 0.5}')
    resets = {"n": 0}

    def sink(delta: str, kind: str) -> None:
        if kind == "reset":
            resets["n"] += 1

    set_output_sink(sink)
    result = await llm_json_call("sys", "user", _Result)

    assert result.confidence == 0.5
    assert resets["n"] == 2  # one reset per attempt (initial + retry)


async def test_no_streaming_when_flag_off(fake_llm):
    """With SHOW_LLM_OUTPUT off, a registered sink is never invoked and the
    one-shot ainvoke path is used."""
    fake_llm('{"status": "verified", "confidence": 0.9}')
    events: list = []
    set_output_sink(lambda delta, kind: events.append((kind, delta)))
    try:
        result = await llm_json_call("sys", "user", _Result)
    finally:
        set_output_sink(None)
    assert result.status == "verified"
    assert events == []


async def test_supports_type_adapter_for_lists(fake_llm):
    """Bibliography extraction needs a list-of-objects schema via TypeAdapter."""
    adapter = TypeAdapter(list[_Result])
    fake_llm('[{"status": "a", "confidence": 0.1}, {"status": "b", "confidence": 0.2}]')
    result = await llm_json_call("sys", "user", adapter)
    assert len(result) == 2
    assert result[0].status == "a"
    assert result[1].confidence == 0.2


# ---------------------------------------------------------------------------
# Phase timing: attribute a call's cost to the site that made it
# ---------------------------------------------------------------------------

async def test_call_is_timed_under_its_label(fake_llm):
    """The three call sites cost very different amounts; a single total says
    nothing about which gate is worth building."""
    fake_llm('{"status": "verified", "confidence": 0.9}')
    run = timing.RunTimings()
    timing.set_timings(run)
    try:
        await llm_json_call("sys", "user", _Result, label="pick")
    finally:
        timing.set_timings(None)
    assert run.snapshot()["phases"]["llm:pick"]["count"] == 1


async def test_retries_count_as_one_call(fake_llm):
    """A retried call is one call site invocation, and its cost is the whole
    retry budget — that is what the caller waited for."""
    fake_llm("not json", '{"status": "verified", "confidence": 0.5}')
    run = timing.RunTimings()
    timing.set_timings(run)
    try:
        await llm_json_call("sys", "user", _Result, label="classify")
    finally:
        timing.set_timings(None)
    assert run.snapshot()["phases"]["llm:classify"]["count"] == 1


async def test_unlabelled_calls_are_still_recorded(fake_llm):
    fake_llm('{"status": "verified", "confidence": 0.9}')
    run = timing.RunTimings()
    timing.set_timings(run)
    try:
        await llm_json_call("sys", "user", _Result)
    finally:
        timing.set_timings(None)
    assert "llm:unlabelled" in run.snapshot()["phases"]
