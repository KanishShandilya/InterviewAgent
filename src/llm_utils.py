"""Shared Gemini client initialization and streaming helpers."""

from __future__ import annotations

import asyncio
import contextvars
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

T = TypeVar("T")

RETRY_HOLD_MESSAGE = "I'm facing a brief technical issue — could you please give me just a moment?"
FATAL_TECH_DIFFICULTY_MESSAGE = (
    "I'm sorry, we're facing some technical difficulties right now, so we'll need to end this interview here. "
    "Our Talent Acquisition team will reach out to reschedule your interview for another time. Thank you for your patience!"
)

_retry_notice_cb: contextvars.ContextVar[Callable[[str], None] | None] = contextvars.ContextVar(
    "retry_notice_cb", default=None
)


def set_retry_notice_callback(cb: Callable[[str], None] | None) -> contextvars.Token[Callable[[str], None] | None]:
    """Register a per-turn callback invoked once when an LLM call enters exponential backoff."""
    return _retry_notice_cb.set(cb)


def reset_retry_notice_callback(token: contextvars.Token[Callable[[str], None] | None]) -> None:
    """Restore the previous retry notice callback."""
    _retry_notice_cb.reset(token)


class LLMUnavailableError(RuntimeError):
    """Raised when an LLM/network call fails fatally or exhausts exponential backoff retries."""


def _is_non_retryable_error(exc: Exception) -> bool:
    """Return True for auth/config errors (e.g. expired/invalid API key) that retrying will not fix."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (400, 401, 403, 404):
        return True
    msg = str(exc).upper()
    non_retryable_markers = (
        "API_KEY_INVALID",
        "API KEY EXPIRED",
        "API KEY NOT VALID",
        "UNAUTHENTICATED",
        "PERMISSION_DENIED",
        "INVALID_ARGUMENT",
        "NOT_FOUND",
    )
    return any(marker in msg for marker in non_retryable_markers)


def _notify_retry(on_retry: Callable[[str], None] | None, notified: list[bool]) -> None:
    if notified[0]:
        return
    notified[0] = True
    cb = on_retry or _retry_notice_cb.get()
    if cb is not None:
        try:
            cb(RETRY_HOLD_MESSAGE)
        except Exception:
            pass


def call_with_backoff(
    fn: Callable[[], T],
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    on_retry: Callable[[str], None] | None = None,
) -> T:
    """Execute `fn()` with exponential backoff; fail fast on non-retryable auth/config errors."""
    notified = [False]
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if _is_non_retryable_error(exc) or attempt >= max_retries:
                raise LLMUnavailableError(str(exc)) from exc
            _notify_retry(on_retry, notified)
            time.sleep(base_delay * (2 ** attempt))
    raise LLMUnavailableError(str(last_exc))


async def acall_with_backoff(
    fn: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    on_retry: Callable[[str], None] | None = None,
) -> T:
    """Async version of `call_with_backoff`."""
    notified = [False]
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return await fn()
        except Exception as exc:
            last_exc = exc
            if _is_non_retryable_error(exc) or attempt >= max_retries:
                raise LLMUnavailableError(str(exc)) from exc
            _notify_retry(on_retry, notified)
            await asyncio.sleep(base_delay * (2 ** attempt))
    raise LLMUnavailableError(str(last_exc))


def build_genai_client(
    api_key: str | None = None,
    env_var: str = "INTERVIEW_FLOW_API_KEY",
    **client_kwargs: Any,
) -> genai.Client:
    """Create a genai.Client using an explicit key, role-specific env var, or GEMINI_API_KEY."""
    resolved_key = (
        api_key
        or os.getenv(env_var)
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
    )
    kwargs = dict(client_kwargs)
    if resolved_key:
        kwargs["api_key"] = resolved_key
    return genai.Client(**kwargs)


def _with_minimal_thinking(config: types.GenerateContentConfig) -> types.GenerateContentConfig:
    """Default to MINIMAL thinking on Gemini 3.x models unless caller specified thinking_config."""
    if config.thinking_config is not None:
        return config
    return config.model_copy(
        update={"thinking_config": types.ThinkingConfig(thinking_level="MINIMAL")}
    )


def build_context_window(
    conversation: dict[str, Any] | list[dict[str, Any]],
    max_messages: int = 4,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Return a compact context window with the last `max_messages` turns + current_topic_answers[-2:] + topic summaries."""
    if isinstance(conversation, list):
        return conversation[-max_messages:]

    topics = conversation.get("topics", [])
    topic_idx = conversation.get("current_topic_index", 0)
    current_topic = topics[topic_idx]["topic"] if topic_idx < len(topics) else None

    all_messages = conversation.get("messages", [])
    recent_messages = all_messages[-max_messages:]

    return {
        "status": conversation.get("status"),
        "current_topic": current_topic,
        "current_question": conversation.get("current_question"),
        "current_topic_answers": conversation.get("current_topic_answers", [])[-2:],
        "previous_topic_summaries": conversation.get("topic_summaries", {}),
        "messages": recent_messages,
    }


def summarize_topic_from_evals(topic_name: str, evaluations: list[dict[str, Any]]) -> str:
    """Build a compact 1-2 sentence topic summary from existing evaluator outputs (zero LLM cost)."""
    summaries = [
        ev.get("evidence_summary", "").strip()
        for ev in evaluations
        if ev.get("topic") == topic_name and ev.get("evidence_summary")
    ]
    if not summaries:
        return "Completed."
    return " ".join(summaries[-2:])


def stream_text(
    client: genai.Client,
    model: str,
    contents: str,
    config: types.GenerateContentConfig,
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    on_retry: Callable[[str], None] | None = None,
) -> Iterator[str]:
    """Yield non-empty text chunks from Gemini streaming API with exponential backoff on failure."""
    notified = [False]
    resolved_config = _with_minimal_thinking(config)
    for attempt in range(max_retries + 1):
        yielded_any = False
        try:
            for chunk in client.models.generate_content_stream(
                model=model,
                contents=contents,
                config=resolved_config,
            ):
                text = getattr(chunk, "text", None)
                if text:
                    yielded_any = True
                    yield text
            return
        except Exception as exc:
            if yielded_any or _is_non_retryable_error(exc) or attempt >= max_retries:
                raise LLMUnavailableError(str(exc)) from exc
            _notify_retry(on_retry, notified)
            time.sleep(base_delay * (2 ** attempt))


async def astream_text(
    client: genai.Client,
    model: str,
    contents: str,
    config: types.GenerateContentConfig,
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    on_retry: Callable[[str], None] | None = None,
) -> AsyncIterator[str]:
    """Asynchronously yield non-empty text chunks from Gemini streaming API with exponential backoff."""
    notified = [False]
    resolved_config = _with_minimal_thinking(config)
    for attempt in range(max_retries + 1):
        yielded_any = False
        try:
            stream = await client.aio.models.generate_content_stream(
                model=model,
                contents=contents,
                config=resolved_config,
            )
            async for chunk in stream:
                text = getattr(chunk, "text", None)
                if text:
                    yielded_any = True
                    yield text
            return
        except Exception as exc:
            if yielded_any or _is_non_retryable_error(exc) or attempt >= max_retries:
                raise LLMUnavailableError(str(exc)) from exc
            _notify_retry(on_retry, notified)
            await asyncio.sleep(base_delay * (2 ** attempt))
