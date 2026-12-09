"""Interview-process-question flow: answers candidate questions about the interview structure and timeline."""

from __future__ import annotations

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
DEFAULT_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent.parent / "prompt" / "interview_process_prompt.txt"
)


def load_interview_process_prompt(prompt_path: Path | None = None) -> str:
    path = prompt_path or DEFAULT_PROMPT_PATH
    return path.read_text(encoding="utf-8").strip()


class InterviewProcessQuestionHandler:
    """Answers candidate questions about the interview structure, timeline, and next steps."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        prompt_path: Path | None = None,
        client: genai.Client | None = None,
    ) -> None:
        self.model = model or DEFAULT_MODEL
        self.system_prompt = load_interview_process_prompt(prompt_path)
        if client is not None:
            self.client = client
        else:
            self.client = build_genai_client(api_key=api_key, env_var="INTERVIEW_FLOW_API_KEY")

    def _config(self) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=self.system_prompt,
            temperature=0.1,
        )

    def _payload(self, conversation: dict[str, Any] | list[dict[str, Any]]) -> str:
        messages = (conversation if isinstance(conversation, list) else conversation.get("messages", []))[-4:]
        last_candidate = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "candidate"), ""
        )
        return f"Candidate question: {last_candidate}"

    def stream(self, conversation: dict[str, Any] | list[dict[str, Any]]) -> Iterator[str]:
        return stream_text(
            client=self.client,
            model=self.model,
            contents=self._payload(conversation),
            config=self._config(),
        )

    async def astream(self, conversation: dict[str, Any] | list[dict[str, Any]]) -> AsyncIterator[str]:
        async for chunk in astream_text(
            client=self.client,
            model=self.model,
            contents=self._payload(conversation),
            config=self._config(),
        ):
            yield chunk

    def run(self, conversation: dict[str, Any] | list[dict[str, Any]]) -> str:
        return "".join(self.stream(conversation)).strip()

    async def arun(self, conversation: dict[str, Any] | list[dict[str, Any]]) -> str:
        chunks: list[str] = []
        async for chunk in self.astream(conversation):
            chunks.append(chunk)
        return "".join(chunks).strip()
