"""Markdown rendering for the verification report.

Kept as a pure function so tests can call it without spinning up FastAPI.
The route in main.py is a thin wrapper that adds the download headers.
"""
from __future__ import annotations

import os
from typing import Iterable, Optional

from jinja2 import Environment, FileSystemLoader


_TEMPLATES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "templates",
)

# Separate Jinja environment — autoescape OFF (this is Markdown, not HTML)
# and tighter whitespace control so the rendered text isn't littered with
# blank lines from template blocks.
_env = Environment(
    loader=FileSystemLoader(_TEMPLATES_DIR),
    autoescape=False,
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
)


def render_markdown_report(
    *,
    summary: Optional[dict] = None,
    results: Optional[Iterable] = None,
    errors: Optional[Iterable[str]] = None,
    run_config: Optional[dict] = None,
    timings: Optional[dict] = None,
) -> str:
    """Render the final state dict as a Markdown string.

    The argument shapes match what main.py passes to report.html so the
    HTML and Markdown reports stay in lock-step.
    """
    template = _env.get_template("report.md")
    return template.render(
        summary=summary or {},
        results=list(results or []),
        errors=list(errors or []),
        run_config=run_config or {},
        timings=timings or {},
    )
