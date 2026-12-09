"""Request-hint-or-answer flow powered by Gemini 3.5 Flash-Lite."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.llm_utils import astream_text, build_genai_client, stream_text

load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_INTERVIEWER_MODEL", "gemini-3.5-flash-lite")
DEFAULT_PROMPT_PATH = Path(__file__).resolve().parent.parent.parent / "prompt" / "request_hint_prompt.txt"


def load_request_hint_prompt(prompt_path: Path | None = None) -> str:
    """Load the request-hint system prompt."""
    path = prompt_path or DEFAULT_PROMPT_PATH
    return path.read_text(encoding="utf-8").strip()


def _format_user_payload(conversation: dict[str, Any] | list[dict[str, Any]]) -> str:
    """Serialize the full conversation JSON object for the LLM."""
    return (
        "Here is the full interview conversation JSON:\n"
        f"{json.dumps(conversation, indent=2, ensure_ascii=False)}\n\n"
        "Nudge the candidate toward attempting the question themselves without giving hints or answers."
    )


class RequestHintHandler:
    """Nudges the candidate toward answering without giving hints or solutions."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        prompt_path: Path | None = None,
        client: genai.Client | None = None,
    ) -> None:
        self.model = model or DEFAULT_MODEL
        self.system_prompt = load_request_hint_prompt(prompt_path)

        if client is not None:
            self.client = client
        else:
            self.client = build_genai_client(api_key=api_key, env_var="INTERVIEW_FLOW_API_KEY")

    def _build_config(self) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=self.system_prompt,
            temperature=0.2,
        )

    def stream(self, conversation: dict[str, Any] | list[dict[str, Any]]) -> Iterator[str]:
        """Synchronously stream a gentle nudge without hints."""
        return stream_text(
            client=self.client,
            model=self.model,
            contents=_format_user_payload(conversation),
            config=self._build_config(),
        )

    async def astream(self, conversation: dict[str, Any] | list[dict[str, Any]]) -> AsyncIterator[str]:
        """Asynchronously stream a gentle nudge without hints."""
        async for chunk in astream_text(
            client=self.client,
            model=self.model,
            contents=_format_user_payload(conversation),
            config=self._build_config(),
        ):
            yield chunk

    def run(self, conversation: dict[str, Any] | list[dict[str, Any]]) -> str:
        """Synchronously generate a gentle nudge without hints."""
        return "".join(self.stream(conversation)).strip()

    async def arun(self, conversation: dict[str, Any] | list[dict[str, Any]]) -> str:
        """Asynchronously generate a gentle nudge without hints."""
        chunks: list[str] = []
        async for chunk in self.astream(conversation):
            chunks.append(chunk)
        return "".join(chunks).strip()


def handle_request_hint(
    conversation: dict[str, Any] | list[dict[str, Any]],
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    """Convenience helper for REQUEST_HINT_OR_ANSWER utterances."""
    return RequestHintHandler(api_key=api_key, model=model).run(conversation)
