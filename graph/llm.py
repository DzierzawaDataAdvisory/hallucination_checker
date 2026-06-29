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

import json
import logging
import re
import time
from typing import TypeVar

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import TypeAdapter, ValidationError

import config


log = logging.getLogger("referenzpruefer.llm")
T = TypeVar("T")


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


async def llm_json_call(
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
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        started = time.monotonic()
        response = await llm.ainvoke(messages)
        elapsed = time.monotonic() - started
        text = response.content if isinstance(response.content, str) else str(response.content)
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
