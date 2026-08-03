"""LLM client + JSON-call helper with retry-on-parse-failure.

Small local models (e.g. gemma3:4b) sometimes wrap JSON in ```json fences
or emit a sentence of preamble despite the system prompt. The helper strips
fences, finds the outermost JSON payload, validates against a Pydantic
schema, and retries with a stricter follow-up message before giving up.

Reasoning models (e.g. nemotron-cascade-2, qwen3, deepseek-r1) emit a
``<think>…</think>`` block before the answer. When Ollama surfaces that block
inside ``message.content`` rather than a separate field, the braces inside the
reasoning would fool the outermost-JSON scan — so we strip think blocks first.
Instruct (non-thinking) mode is still preferable for throughput, but this keeps
parsing correct regardless of which mode the model runs in.
"""
from __future__ import annotations

import contextvars
import json
import logging
import re
import time
from typing import Callable, TypeVar

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import TypeAdapter, ValidationError

import config
from services.timing import timed


log = logging.getLogger("referenzpruefer.llm")
T = TypeVar("T")

# Sink for live LLM output, keyed to the running job via a ContextVar so
# concurrent jobs stay isolated (each asyncio task gets its own context copy).
# Note: within a single job the parallel verify_one workers inherit the SAME
# sink (one shared per-job box), so their streams would interleave — main.py
# therefore forces concurrency to 1 while SHOW_LLM_OUTPUT is on.
# The callback receives (delta, kind) where kind is "reasoning" (thinking-mode
# prose), "answer" (the response tokens forming), or "reset" (new LLM call —
# clear the box). None → discard, and llm_json_call stays on the ainvoke path.
OutputSink = Callable[[str, str], None]
_output_sink: contextvars.ContextVar[OutputSink | None] = contextvars.ContextVar(
    "llm_output_sink", default=None
)


def set_output_sink(sink: OutputSink | None) -> None:
    """Register (or clear) the live-output callback for the current task.
    Must be called from inside the job's coroutine so the ContextVar write
    lands in that task's isolated context."""
    _output_sink.set(sink)


class LLMJSONError(RuntimeError):
    """LLM failed to produce schema-valid JSON within the retry budget."""


_llm: ChatOpenAI | None = None


def get_llm() -> ChatOpenAI:
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(
            base_url=config.LLM_BASE_URL,
            api_key=config.LLM_API_KEY,
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
        )
    return _llm


# Well-formed reasoning block emitted before the answer by thinking models.
_THINK_BLOCK = re.compile(r"<think\b[^>]*>.*?</think>", re.IGNORECASE | re.DOTALL)


def _strip_reasoning(text: str) -> str:
    """Remove ``<think>…</think>`` reasoning emitted by thinking models. The
    JSON answer always follows the reasoning, never precedes it."""
    cleaned = _THINK_BLOCK.sub("", text)
    # Defensive: a stray closing tag with no matching open (truncated stream,
    # or an opening tag the template swallowed) — keep only what follows the
    # last </think>.
    close = cleaned.lower().rfind("</think>")
    if close != -1:
        cleaned = cleaned[close + len("</think>"):]
    return cleaned.strip()


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        nl = text.find("\n")
        if nl != -1:
            text = text[nl + 1 :]
        if text.endswith("```"):
            text = text[:-3]
    return text.strip()


def _extract_json_payload(text: str) -> str:
    """Best-effort: locate the outermost JSON object/array in the response."""
    text = _strip_reasoning(text)
    text = _strip_fences(text)
    first_obj = text.find("{")
    first_arr = text.find("[")
    if first_obj == -1 and first_arr == -1:
        return text
    if first_arr == -1 or (first_obj != -1 and first_obj < first_arr):
        start, closer = first_obj, "}"
    else:
        start, closer = first_arr, "]"
    end = text.rfind(closer)
    if end <= start:
        return text
    return text[start : end + 1]


async def _stream_call(llm: ChatOpenAI, messages: list, sink: OutputSink) -> str:
    """Stream one completion, forwarding each delta to `sink`, and return the
    full accumulated text (same value ainvoke would have produced).

    Reasoning surfaces one of two ways depending on the server: inline as a
    ``<think>…</think>`` span in ``content`` (Ollama's default for nemotron),
    or as a separate ``reasoning_content`` delta in ``additional_kwargs``
    (vLLM). We forward both — the live box shows whatever the model emits —
    while only ``content`` is accumulated for the downstream JSON parse."""
    parts: list[str] = []
    async for chunk in llm.astream(messages):
        extra = getattr(chunk, "additional_kwargs", None) or {}
        reasoning = extra.get("reasoning_content")
        if reasoning:
            sink(reasoning, "reasoning")
        delta = chunk.content if isinstance(chunk.content, str) else ""
        if delta:
            parts.append(delta)
            sink(delta, "answer")
    return "".join(parts)


async def llm_json_call(
    system_prompt: str,
    user_prompt: str,
    schema: type[T] | TypeAdapter[T],
    max_retries: int | None = None,
    label: str = "unlabelled",
) -> T:
    """`label` names the call site ("extract" / "pick" / "classify") for the
    phase timings. The three cost very different amounts, and a single LLM
    total would not say which deterministic gate is worth building. The whole
    call including retries is timed as one invocation — that is what the
    caller waited for."""
    with timed(f"llm:{label}"):
        return await _llm_json_call(system_prompt, user_prompt, schema, max_retries)


async def _llm_json_call(
    system_prompt: str,
    user_prompt: str,
    schema: type[T] | TypeAdapter[T],
    max_retries: int | None = None,
) -> T:
    if max_retries is None:
        max_retries = config.LLM_JSON_MAX_RETRIES
    adapter: TypeAdapter[T] = (
        schema if isinstance(schema, TypeAdapter) else TypeAdapter(schema)
    )

    llm = get_llm()
    sink = _output_sink.get() if config.SHOW_LLM_OUTPUT else None
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        started = time.monotonic()
        if sink is not None:
            sink("", "reset")  # clear the box for this (re)try
            text = await _stream_call(llm, messages, sink)
        else:
            response = await llm.ainvoke(messages)
            text = response.content if isinstance(response.content, str) else str(response.content)
        elapsed = time.monotonic() - started
        payload = _extract_json_payload(text)
        try:
            data = json.loads(payload)
            result = adapter.validate_python(data)
            log.info(
                "llm call ok (attempt=%d/%d, %.2fs, chars=%d)",
                attempt + 1, max_retries + 1, elapsed, len(text),
            )
            return result
        except (json.JSONDecodeError, ValidationError) as e:
            last_error = e
            log.warning(
                "llm call returned invalid JSON (attempt=%d/%d, %.2fs): %s",
                attempt + 1, max_retries + 1, elapsed, e,
            )
            if attempt == max_retries:
                break
            messages.append(AIMessage(content=text))
            messages.append(
                HumanMessage(
                    content=(
                        "Deine vorherige Antwort war kein gültiges JSON für das geforderte Schema.\n"
                        f"Fehler: {e}\n"
                        "Antworte AUSSCHLIESSLICH mit gültigem JSON. Kein Markdown, keine Erklärung, "
                        "keine Code-Fences. Nur das JSON selbst."
                    )
                )
            )

    raise LLMJSONError(
        f"LLM hat nach {max_retries + 1} Versuchen kein valides JSON geliefert: {last_error}"
    )
