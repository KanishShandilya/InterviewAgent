"""Interviewer LLM flow powered by Gemini 3.5 Flash-Lite."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.interview_flow.evaluator import EvaluationStepResult
from src.llm_utils import astream_text, build_context_window, build_genai_client, stream_text

load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_INTERVIEWER_MODEL", "gemini-3.5-flash-lite")
DEFAULT_PROMPT_PATH = Path(__file__).resolve().parent.parent.parent / "prompt" / "interviewer_prompt.txt"


def load_interviewer_prompt(prompt_path: Path | None = None) -> str:
    """Load the interviewer system prompt."""
    path = prompt_path or DEFAULT_PROMPT_PATH
    return path.read_text(encoding="utf-8").strip()


def _build_interviewer_payload(
    eval_output: EvaluationStepResult | dict[str, Any],
    topic_info: dict[str, Any],
    conversation: dict[str, Any] | None = None,
    filler_used: bool = False,
) -> str:
    """Format Evaluator output, topic metadata, and topic-scoped context for the Interviewer LLM."""
    eval_dict = (
        eval_output.model_dump() if isinstance(eval_output, EvaluationStepResult) else eval_output
    )
    ctx = build_context_window(conversation) if conversation else {}
    topic_index = (conversation or {}).get("current_topic_index", 0)
    payload = {
        "topic": eval_dict.get("topic", topic_info.get("topic", "")),
        "topic_index": topic_index,
        "is_first_topic": topic_index == 0,
        "competency": topic_info.get("competency", ""),
        "is_logistics": topic_info.get("is_logistics", False),
        "num_questions": eval_dict.get("num_questions", 1),
        "gap_to_verify": eval_dict.get("gap", ""),
        "surface_level_focus": topic_info.get("surface_level_focus", []),
        "filler_used": filler_used,
        "current_question": ctx.get("current_question") if isinstance(ctx, dict) else None,
        "current_topic_answers": ctx.get("current_topic_answers", []) if isinstance(ctx, dict) else [],
        "previous_topic_summaries": ctx.get("previous_topic_summaries", {}) if isinstance(ctx, dict) else {},
        "recent_messages": ctx.get("messages", []) if isinstance(ctx, dict) else [],
    }
    return (
        "Generate the next spoken interview question based on this evaluator guidance:\n"
        f"{json.dumps(payload, indent=2, ensure_ascii=False)}"
    )


class InterviewerHandler:
    """Generates the next spoken interview question from Evaluator guidance."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        prompt_path: Path | None = None,
        client: genai.Client | None = None,
    ) -> None:
        self.model = model or DEFAULT_MODEL
        self.system_prompt = load_interviewer_prompt(prompt_path)

        if client is not None:
            self.client = client
        else:
            self.client = build_genai_client(api_key=api_key, env_var="INTERVIEW_FLOW_API_KEY")

    def _build_config(self) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=self.system_prompt,
            temperature=0.3,
        )

    def stream(
        self,
        eval_output: EvaluationStepResult | dict[str, Any],
        topic_info: dict[str, Any],
        conversation: dict[str, Any] | None = None,
        filler_used: bool = False,
    ) -> Iterator[str]:
        """Synchronously stream the next spoken question chunks."""
        return stream_text(
            client=self.client,
            model=self.model,
            contents=_build_interviewer_payload(eval_output, topic_info, conversation, filler_used=filler_used),
            config=self._build_config(),
        )

    async def astream(
        self,
        eval_output: EvaluationStepResult | dict[str, Any],
        topic_info: dict[str, Any],
        conversation: dict[str, Any] | None = None,
        filler_used: bool = False,
    ) -> AsyncIterator[str]:
        """Asynchronously stream the next spoken question chunks."""
        async for chunk in astream_text(
            client=self.client,
            model=self.model,
            contents=_build_interviewer_payload(eval_output, topic_info, conversation, filler_used=filler_used),
            config=self._build_config(),
        ):
            yield chunk

    def run(
        self,
        eval_output: EvaluationStepResult | dict[str, Any],
        topic_info: dict[str, Any],
        conversation: dict[str, Any] | None = None,
        filler_used: bool = False,
    ) -> str:
        """Synchronously generate the next spoken question."""
        return "".join(self.stream(eval_output, topic_info, conversation, filler_used=filler_used)).strip()

    async def arun(
        self,
        eval_output: EvaluationStepResult | dict[str, Any],
        topic_info: dict[str, Any],
        conversation: dict[str, Any] | None = None,
        filler_used: bool = False,
    ) -> str:
        """Asynchronously generate the next spoken question."""
        chunks: list[str] = []
        async for chunk in self.astream(eval_output, topic_info, conversation, filler_used=filler_used):
            chunks.append(chunk)
        return "".join(chunks).strip()
