"""Per-run phase timings: where did a verification run actually spend itself?

The collector lives in a `ContextVar`, the same arrangement `graph.llm` uses
for its live-output sink and for the same reason: a job's parallel `verify_one`
workers inherit their context from the coroutine that started the graph run, so
they all reach the one collector belonging to *their* job, and a second job
running concurrently reaches a different one. asyncio is single-threaded, so
the accumulating writes need no lock.

When no collector is installed — every unit test, every script — `record`,
`count` and `timed` are no-ops. Instrumented code therefore never has to check.

**Wall clock and cumulative time are reported separately and must stay that
way.** References are verified concurrently, so the phase durations add up to
considerably more than the run took. Collapsing them into one figure would read
as either idle time or duplicated work, depending on which number you picked.
"""
from __future__ import annotations

import contextvars
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional


@dataclass
class _Phase:
    count: int = 0
    seconds: float = 0.0
    max_seconds: float = 0.0


class RunTimings:
    """Accumulator for one verification run. Construct it when the run starts —
    the wall clock is measured from here."""

    def __init__(self) -> None:
        self._started = time.monotonic()
        self._phases: dict[str, _Phase] = {}

    def add(self, label: str, seconds: float) -> None:
        phase = self._phases.setdefault(label, _Phase())
        phase.count += 1
        phase.seconds += seconds
        phase.max_seconds = max(phase.max_seconds, seconds)

    def snapshot(self) -> dict:
        phases = {
            label: {
                "count": phase.count,
                "seconds": round(phase.seconds, 3),
                "max_seconds": round(phase.max_seconds, 3),
            }
            for label, phase in sorted(self._phases.items())
        }
        return {
            "wall_seconds": round(time.monotonic() - self._started, 3),
            "cumulative_seconds": round(
                sum(p.seconds for p in self._phases.values()), 3
            ),
            "phases": phases,
        }


_timings: contextvars.ContextVar[Optional[RunTimings]] = contextvars.ContextVar(
    "run_timings", default=None
)


def set_timings(collector: Optional[RunTimings]) -> None:
    """Install (or clear) the collector for the current task. Must be called
    from inside the job's coroutine so the write lands in that task's own
    context copy rather than a shared one."""
    _timings.set(collector)


def record(label: str, seconds: float) -> None:
    collector = _timings.get()
    if collector is not None:
        collector.add(label, seconds)


def count(label: str) -> None:
    """Record an occurrence with no duration — used for the deterministic gate
    hits, where the interesting quantity is how many LLM calls were avoided."""
    record(label, 0.0)


@contextmanager
def timed(label: str) -> Iterator[None]:
    """Time the enclosed block under `label`. Usable around awaits: the block
    measures wall time, so `with timed(...): await ...` behaves as expected."""
    started = time.monotonic()
    try:
        yield
    finally:
        record(label, time.monotonic() - started)


def snapshot() -> Optional[dict]:
    """Current collector's figures, or None when nothing is being collected."""
    collector = _timings.get()
    return collector.snapshot() if collector is not None else None
