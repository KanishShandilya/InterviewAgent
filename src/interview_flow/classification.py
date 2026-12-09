"""Intent classification module powered by Gemini Decision 1 (Decisions API)."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

from src.llm_utils import acall_with_backoff, build_genai_client, call_with_backoff

load_dotenv()

DEFAULT_MODEL = "gemini-decision-1"
DEFAULT_PROMPT_PATH = Path(__file__).resolve().parent.parent.parent / "prompt" / "decision1_prompt.json"


class IntentLabel(str, Enum):
    """V1 intent taxonomy for candidate utterance routing."""

    ANSWER = "ANSWER"
    ACKNOWLEDGMENT = "ACKNOWLEDGMENT"
    REPEAT_QUESTION = "REPEAT_QUESTION"
    REPHRASE_QUESTION = "REPHRASE_QUESTION"
    CLARIFY_QUESTION = "CLARIFY_QUESTION"
    ORGANIZATION_QUESTION = "ORGANIZATION_QUESTION"
    INTERVIEW_PROCESS_QUESTION = "INTERVIEW_PROCESS_QUESTION"
    REQUEST_MORE_TIME = "REQUEST_MORE_TIME"
    END_INTERVIEW = "END_INTERVIEW"
    PAUSE_OR_RESUME = "PAUSE_OR_RESUME"
    AUDIO_OR_TECHNICAL_ISSUE = "AUDIO_OR_TECHNICAL_ISSUE"
    LANGUAGE_OR_SPEECH_PREFERENCE = "LANGUAGE_OR_SPEECH_PREFERENCE"
    REQUEST_HINT_OR_ANSWER = "REQUEST_HINT_OR_ANSWER"
    OFF_TOPIC = "OFF_TOPIC"
    UNSAFE_OR_ABUSIVE = "UNSAFE_OR_ABUSIVE"
    UNCLEAR = "UNCLEAR"


class ClassificationResult(BaseModel):
    """Structured intent classification output from Gemini Decision 1."""

    intent: IntentLabel
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float] = Field(default_factory=dict)

    def to_routing_dict(self) -> dict[str, Any]:
        """Return the compact routing payload expected by the orchestrator."""
        return {
            "intent": self.intent.value,
            "confidence": round(self.confidence, 4),
        }


def load_decision1_prompt(prompt_path: Path | None = None) -> dict[str, Any]:
    """Load Decision 1 instructions and criteria from JSON."""
    path = prompt_path or DEFAULT_PROMPT_PATH
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if "instructions" not in data or "criteria" not in data:
        raise ValueError(f"Prompt file {path} must define 'instructions' and 'criteria'.")

    missing = {label.value for label in IntentLabel} - set(data["criteria"].keys())
    if missing:
        raise ValueError(f"Prompt file {path} is missing criteria for intents: {sorted(missing)}")

    return data


def _build_decision_input(
    utterance: str,
    current_question: str | None = None,
    recent_messages: list[dict[str, Any]] | None = None,
) -> str:
    """Format recent conversation turns, current question, and candidate utterance for Decision 1."""
    parts: list[str] = []
    if recent_messages:
        history_lines: list[str] = []
        for msg in recent_messages[-4:]:
            role = msg.get("role", "unknown")
            content = (msg.get("content") or "").strip()
            tag = " [INTERRUPTED]" if msg.get("interrupted") else ""
            history_lines.append(f"{role}{tag}: {content}")
        parts.append("Recent conversation (last 4 turns):\n" + "\n".join(history_lines))

    if current_question and current_question.strip():
        parts.append(f"Current interview question: {current_question.strip()}")

    parts.append(f"Candidate utterance: {utterance.strip()}")
    return "\n\n".join(parts)


def _parse_decision_response(response: Any) -> ClassificationResult:
    """Extract ChoiceAnswer from CreateDecisionResponse into ClassificationResult."""
    answers = getattr(response, "answers", None)
    if not answers or "intent" not in answers:
        feedback = getattr(response, "prompt_feedback", None)
        raise RuntimeError(f"Decision API returned no 'intent' answer. Feedback: {feedback}")

    intent_answer = answers["intent"]
    return ClassificationResult(
        intent=IntentLabel(intent_answer.choice),
        confidence=float(intent_answer.confidence),
        probabilities={k: float(v) for k, v in intent_answer.probabilities.items()},
    )


class IntentClassifier:
    """Routes candidate utterances using Gemini Decision 1 (`client.decisions.create`)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        prompt_path: Path | None = None,
        client: genai.Client | None = None,
    ) -> None:
        prompt_config = load_decision1_prompt(prompt_path)
        self.model = model or prompt_config.get("model", DEFAULT_MODEL)
        self.instructions: str = prompt_config["instructions"]
        self.criteria: dict[str, str] = prompt_config["criteria"]

        if client is not None:
            self.client = client
        else:
            self.client = build_genai_client(
                api_key=api_key,
                env_var="DECISION_MODEL_API_KEY",
                http_options={"api_version": "v1beta"},
            )

    def _build_questions(self) -> dict[str, Any]:
        return {
            "intent": {
                "type": "choice",
                "instructions": self.instructions,
                "criteria": self.criteria,
            }
        }

    def classify(
        self,
        utterance: str,
        current_question: str | None = None,
        recent_messages: list[dict[str, Any]] | None = None,
    ) -> ClassificationResult:
        """Synchronously classify a candidate utterance into a V1 intent."""
        if not utterance or not utterance.strip():
            return ClassificationResult(intent=IntentLabel.UNCLEAR, confidence=1.0)

        response = call_with_backoff(
            lambda: self.client.decisions.create(
                model=self.model,
                input=_build_decision_input(utterance, current_question, recent_messages),
                questions=self._build_questions(),
            )
        )
        return _parse_decision_response(response)

    async def aclassify(
        self,
        utterance: str,
        current_question: str | None = None,
        recent_messages: list[dict[str, Any]] | None = None,
    ) -> ClassificationResult:
        """Asynchronously classify a candidate utterance into a V1 intent."""
        if not utterance or not utterance.strip():
            return ClassificationResult(intent=IntentLabel.UNCLEAR, confidence=1.0)

        response = await acall_with_backoff(
            lambda: self.client.aio.decisions.create(
                model=self.model,
                input=_build_decision_input(utterance, current_question, recent_messages),
                questions=self._build_questions(),
            )
        )
        return _parse_decision_response(response)


def classify_intent(
    utterance: str,
    current_question: str | None = None,
    api_key: str | None = None,
) -> ClassificationResult:
    """Convenience helper to classify a single candidate utterance."""
    classifier = IntentClassifier(api_key=api_key)
    return classifier.classify(utterance=utterance, current_question=current_question)


if __name__ == "__main__":
    import sys

    sample_utterance = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else "I'm not completely sure, but I think a hash map gives O(1) average lookup."
    )
    result = classify_intent(
        utterance=sample_utterance,
        current_question="What is the time complexity of looking up a key in a hash map?",
    )
    print(json.dumps(result.to_routing_dict(), indent=2))
