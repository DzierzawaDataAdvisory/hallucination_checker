"""Tests for the per-run phase timing collector."""
from __future__ import annotations

import asyncio

import services.timing as timing


def test_add_accumulates_count_total_and_max():
    run = timing.RunTimings()
    run.add("llm:pick", 2.0)
    run.add("llm:pick", 5.0)
    phase = run.snapshot()["phases"]["llm:pick"]
    assert phase["count"] == 2
    assert phase["seconds"] == 5.0 + 2.0
    assert phase["max_seconds"] == 5.0


def test_snapshot_separates_wall_clock_from_cumulative():
    """Under the Send fan-out several references are verified at once, so the
    phase times add up to more than the run took. Reporting one number would
    misread as either idle time or double work."""
    run = timing.RunTimings()
    run.add("llm:classify", 20.0)
    run.add("llm:classify", 20.0)
    snap = run.snapshot()
    assert snap["cumulative_seconds"] == 40.0
    assert snap["wall_seconds"] < 40.0  # nothing actually slept


def test_timed_records_the_elapsed_time_under_its_label():
    run = timing.RunTimings()
    timing.set_timings(run)
    try:
        with timing.timed("http:candidates"):
            pass
    finally:
        timing.set_timings(None)
    assert run.snapshot()["phases"]["http:candidates"]["count"] == 1


def test_count_records_an_event_without_adding_time():
    """Gate hits are counted, not timed — the point is how many LLM calls
    were avoided."""
    run = timing.RunTimings()
    timing.set_timings(run)
    try:
        timing.count("gate:pick")
        timing.count("gate:pick")
    finally:
        timing.set_timings(None)
    phase = run.snapshot()["phases"]["gate:pick"]
    assert phase["count"] == 2
    assert phase["seconds"] == 0.0


def test_recording_without_a_collector_is_a_no_op():
    """Unit tests and scripts call the instrumented code without ever
    installing a collector; that must not raise."""
    timing.set_timings(None)
    with timing.timed("llm:pick"):
        pass
    timing.count("gate:pick")
    assert timing.snapshot() is None


async def test_collectors_stay_isolated_between_concurrent_jobs():
    """Two jobs in one process must not pool their timings — same reason
    graph.llm keeps its output sink in a ContextVar."""
    async def job(label: str) -> dict:
        timing.set_timings(timing.RunTimings())
        timing.count(label)
        await asyncio.sleep(0)
        return timing.snapshot()["phases"]

    first, second = await asyncio.gather(job("a"), job("b"))
    assert set(first) == {"a"}
    assert set(second) == {"b"}
