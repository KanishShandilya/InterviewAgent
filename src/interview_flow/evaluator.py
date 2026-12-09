"""Evaluator LLM flow powered by Gemini 3.5 Flash-Lite."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.llm_utils import acall_with_backoff, build_genai_client, call_with_backoff

load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_EVALUATOR_MODEL", "gemini-3.5-flash-lite")
DEFAULT_PROMPT_PATH = Path(__file__).resolve().parent.parent.parent / "prompt" / "evaluator_prompt.txt"
MAX_QUESTIONS_PER_TOPIC = 3


class LiveEvaluatorLLMOutput(BaseModel):
    """Slim real-time output returned by the Evaluator LLM on live turns."""

    sufficient_evidence: bool = Field(
        description="True if enough screening evidence is gathered or candidate stated they don't know."
    )
    gap: str = Field(
        default="",
        description="Concise missing-evidence gap (12 words or fewer), or empty string if sufficient.",
    )


class EvaluatorLLMOutput(BaseModel):
    """Full topic-level evaluation/summary returned asynchronously at topic completion."""

    sufficient_evidence: bool = Field(
        default=True,
        description="True if enough screening evidence is gathered or candidate stated they don't know.",
    )
    evidence_summary: str = Field(
        default="",
        description="Concise summary of what the candidate demonstrated in this topic.",
    )
    gap: str = Field(
        default="",
        description="Remaining gap to verify against the topic goal, or empty if sufficient.",
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence score in [0.0, 1.0].")


class EvaluationStepResult(BaseModel):
    """Orchestrator-facing evaluation decision for the current topic."""

    next_topic: bool
    topic: str
    gap: str
    num_questions: int
    evidence_summary: str = ""
    confidence: float = 1.0


def load_evaluator_prompt(prompt_path: Path | None = None) -> str:
    """Load the evaluator system prompt."""
    path = prompt_path or DEFAULT_PROMPT_PATH
    return path.read_text(encoding="utf-8").strip()


def _build_eval_payload(
    topic_info: dict[str, Any],
    num_questions: int,
    candidate_answer: str,
    topic_history: list[dict[str, Any]] | None = None,
    current_question: str = "",
    previous_gap: str = "",
) -> str:
    """Format compact topic goal, prior topic answers, and latest answer for Evaluator."""
    payload = {
        "topic": topic_info.get("topic", ""),
        "competency": topic_info.get("competency", ""),
        "is_logistics": topic_info.get("is_logistics", False),
        "goal": topic_info.get("goal", ""),
        "surface_level_focus": topic_info.get("surface_level_focus", []),
        "question_number_answered": num_questions,
        "current_question": current_question,
        "previous_gap": previous_gap,
        "current_topic_answers": topic_history or [],
        "latest_candidate_answer": candidate_answer,
    }
    return (
        "Evaluate the candidate's latest answer against the topic goal:\n"
        f"{json.dumps(payload, separators=(',', ':'), ensure_ascii=False)}"
    )


class EvaluatorHandler:
    """Evaluates candidate answers and decides whether to probe further or advance topics."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        prompt_path: Path | None = None,
        client: genai.Client | None = None,
    ) -> None:
        self.model = model or DEFAULT_MODEL
        self.system_prompt = load_evaluator_prompt(prompt_path)

        if client is not None:
            self.client = client
        else:
            self.client = build_genai_client(
                api_key=api_key,
                env_var="INTERVIEW_FLOW_API_KEY",
            )

    def _build_config(self, schema: Any = LiveEvaluatorLLMOutput) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=self.system_prompt,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.1,
            thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
        )

    def _parse_response(self, response: Any) -> LiveEvaluatorLLMOutput | EvaluatorLLMOutput:
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, (LiveEvaluatorLLMOutput, EvaluatorLLMOutput)):
            return parsed
        if parsed is not None:
            return LiveEvaluatorLLMOutput.model_validate(parsed)
        return LiveEvaluatorLLMOutput.model_validate_json(response.text)

    def _finalize_decision(
        self,
        topic_name: str,
        num_questions: int,
        llm_out: LiveEvaluatorLLMOutput | EvaluatorLLMOutput,
        max_questions: int = MAX_QUESTIONS_PER_TOPIC,
    ) -> EvaluationStepResult:
        evidence_summary = getattr(llm_out, "evidence_summary", "")
        confidence = getattr(llm_out, "confidence", 1.0)
        if num_questions >= max_questions:
            return EvaluationStepResult(
                next_topic=True,
                topic=topic_name,
                gap=llm_out.gap,
                num_questions=num_questions,
                evidence_summary=evidence_summary,
                confidence=confidence,
            )

        move_next = llm_out.sufficient_evidence
        return EvaluationStepResult(
            next_topic=move_next,
            topic=topic_name,
            gap=llm_out.gap,
            num_questions=num_questions if move_next else num_questions + 1,
            evidence_summary=evidence_summary,
            confidence=confidence,
        )

    def summarize_topic(
        self,
        topic_info: dict[str, Any],
        qa_pairs: list[dict[str, Any]],
    ) -> EvaluatorLLMOutput:
        """Generate a concise topic-level summary & confidence asynchronously at topic end."""
        payload = {
            "topic": topic_info.get("topic", ""),
            "goal": topic_info.get("goal", ""),
            "qa_pairs": qa_pairs,
        }
        cfg = types.GenerateContentConfig(
            system_instruction=(
                "Summarize what the candidate demonstrated on this topic in 1-2 concise sentences "
                "for `evidence_summary`, note any remaining `gap`, and assign `confidence` in [0.0, 1.0]."
            ),
            response_mime_type="application/json",
            response_schema=EvaluatorLLMOutput,
            temperature=0.1,
            thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
        )
        response = call_with_backoff(
            lambda: self.client.models.generate_content(
                model=self.model,
                contents=json.dumps(payload, separators=(",", ":"), ensure_ascii=False),
                config=cfg,
            )
        )
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, EvaluatorLLMOutput):
            return parsed
        if parsed is not None:
            return EvaluatorLLMOutput.model_validate(parsed)
        return EvaluatorLLMOutput.model_validate_json(response.text)

    def evaluate(
        self,
        topic_info: dict[str, Any],
        num_questions: int,
        candidate_answer: str | None = None,
        topic_history: list[dict[str, Any]] | None = None,
        current_question: str = "",
        previous_gap: str = "",
    ) -> EvaluationStepResult:
        """Synchronously evaluate a turn and return next_topic, gap, and num_questions."""
        topic_name = topic_info.get("topic", "")
        max_questions: int = int(topic_info.get("max_questions") or MAX_QUESTIONS_PER_TOPIC)

        if num_questions == 0:
            return EvaluationStepResult(
                next_topic=False,
                topic=topic_name,
                gap=topic_info.get("goal", ""),
                num_questions=1,
            )

        payload = _build_eval_payload(
            topic_info=topic_info,
            num_questions=num_questions,
            candidate_answer=candidate_answer or "",
            topic_history=topic_history,
            current_question=current_question,
            previous_gap=previous_gap,
        )
        cfg = self._build_config()
        response = call_with_backoff(
            lambda: self.client.models.generate_content(
                model=self.model,
                contents=payload,
                config=cfg,
            )
        )
        llm_out = self._parse_response(response)
        return self._finalize_decision(topic_name, num_questions, llm_out, max_questions)

    async def aevaluate(
        self,
        topic_info: dict[str, Any],
        num_questions: int,
        candidate_answer: str | None = None,
        topic_history: list[dict[str, Any]] | None = None,
        current_question: str = "",
        previous_gap: str = "",
    ) -> EvaluationStepResult:
        """Asynchronously evaluate a turn and return next_topic, gap, and num_questions."""
        topic_name = topic_info.get("topic", "")
        max_questions: int = int(topic_info.get("max_questions") or MAX_QUESTIONS_PER_TOPIC)

        if num_questions == 0:
            return EvaluationStepResult(
                next_topic=False,
                topic=topic_name,
                gap=topic_info.get("goal", ""),
                num_questions=1,
            )

        payload = _build_eval_payload(
            topic_info=topic_info,
            num_questions=num_questions,
            candidate_answer=candidate_answer or "",
            topic_history=topic_history,
            current_question=current_question,
            previous_gap=previous_gap,
        )
        cfg = self._build_config()
        response = await acall_with_backoff(
            lambda: self.client.aio.models.generate_content(
                model=self.model,
                contents=payload,
                config=cfg,
            )
        )
        llm_out = self._parse_response(response)
        return self._finalize_decision(topic_name, num_questions, llm_out, max_questions)
