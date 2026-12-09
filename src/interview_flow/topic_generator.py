"""Topic generation module using Gemini Pro for initial candidate screening."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.llm_utils import build_genai_client

load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_TOPIC_MODEL", "gemini-3.5-flash")
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PROMPT_PATH = PROJECT_ROOT / "prompt" / "topic_generator_prompt.txt"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "candidate_topics.json"


class InterviewTopic(BaseModel):
    """A single interview screening topic with its goal and focus areas."""

    topic: str = Field(description="Concise title of the screening topic.")
    competency: str = Field(description="Primary technical or professional competency area.")
    goal: str = Field(
        description="What the interviewer aims to learn or verify at a surface screening level."
    )
    resume_jd_connection: str = Field(
        description="How this topic connects the JD requirements to the candidate's resume."
    )
    surface_level_focus: list[str] = Field(
        description="2 to 4 high-level talking points or surface-level checks for this topic."
    )


class GeneratedTopicsPlan(BaseModel):
    """Structured list of 6 to 7 screening topics generated from JD and resume."""

    topics: list[InterviewTopic] = Field(
        min_length=6,
        max_length=7,
        description="6 to 7 surface-level screening topics tailored to the JD and resume.",
    )


def load_topic_generator_prompt(prompt_path: Path | None = None) -> str:
    """Load the topic generator system prompt."""
    path = prompt_path or DEFAULT_PROMPT_PATH
    return path.read_text(encoding="utf-8").strip()


def _build_user_prompt(resume: str, jd: str) -> str:
    """Format the Job Description and Candidate Resume for Gemini Pro."""
    return (
        "Job Description:\n"
        f"{jd.strip()}\n\n"
        "Candidate Resume:\n"
        f"{resume.strip()}\n\n"
        "Generate 7 surface-level initial screening topics (or 6 if more appropriate) "
        "with clear goals explaining what we want to learn from the candidate."
    )


def _assemble_and_save_plan(
    generated: GeneratedTopicsPlan,
    model: str,
    output_path: Path,
) -> dict[str, Any]:
    """Persist the generated screening topics to candidate_topics.json."""
    payload: dict[str, Any] = {
        "model": model,
        "total_topics": len(generated.topics),
        "topics": [t.model_dump() for t in generated.topics],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


class TopicGenerator:
    """Generates initial screening topics from a resume and JD using Gemini Pro."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        prompt_path: Path | None = None,
        client: genai.Client | None = None,
    ) -> None:
        self.model = model or DEFAULT_MODEL
        self.system_prompt = load_topic_generator_prompt(prompt_path)

        if client is not None:
            self.client = client
        else:
            self.client = build_genai_client(
                api_key=api_key,
                env_var="GEMINI_TOPIC_GENERATION_API_KEY",
            )

    def _build_config(self) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=self.system_prompt,
            response_mime_type="application/json",
            response_schema=GeneratedTopicsPlan,
            temperature=0.3,
        )

    def _parse_response(self, response: Any) -> GeneratedTopicsPlan:
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, GeneratedTopicsPlan):
            return parsed
        if parsed is not None:
            return GeneratedTopicsPlan.model_validate(parsed)
        return GeneratedTopicsPlan.model_validate_json(response.text)

    def generate(
        self,
        resume: str,
        jd: str,
        output_path: Path | None = None,
    ) -> dict[str, Any]:
        """Synchronously generate screening topics and save to candidate_topics.json."""
        response = self.client.models.generate_content(
            model=self.model,
            contents=_build_user_prompt(resume=resume, jd=jd),
            config=self._build_config(),
        )
        plan = self._parse_response(response)
        return _assemble_and_save_plan(plan, self.model, output_path or DEFAULT_OUTPUT_PATH)

    async def agenerate(
        self,
        resume: str,
        jd: str,
        output_path: Path | None = None,
    ) -> dict[str, Any]:
        """Asynchronously generate screening topics and save to candidate_topics.json."""
        response = await self.client.aio.models.generate_content(
            model=self.model,
            contents=_build_user_prompt(resume=resume, jd=jd),
            config=self._build_config(),
        )
        plan = self._parse_response(response)
        return _assemble_and_save_plan(plan, self.model, output_path or DEFAULT_OUTPUT_PATH)


def generate_candidate_topics(
    resume: str,
    jd: str,
    output_path: Path | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Convenience helper to generate and save candidate_topics.json."""
    return TopicGenerator(api_key=api_key, model=model).generate(
        resume=resume,
        jd=jd,
        output_path=output_path,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate screening topics from resume and JD.")
    parser.add_argument("--resume-file", type=Path, help="Path to candidate resume text file.")
    parser.add_argument("--jd-file", type=Path, help="Path to job description text file.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output JSON path (default: candidate_topics.json).",
    )
    args = parser.parse_args()

    sample_jd = (
        args.jd_file.read_text(encoding="utf-8")
        if args.jd_file
        else "Backend Engineer (Python, FastAPI, PostgreSQL, Redis, Docker, REST APIs)."
    )
    sample_resume = (
        args.resume_file.read_text(encoding="utf-8")
        if args.resume_file
        else "3 years Python backend experience building FastAPI microservices, PostgreSQL schemas, and Celery workers."
    )

    result = generate_candidate_topics(resume=sample_resume, jd=sample_jd, output_path=args.output)
    print(f"Saved {result['total_topics']} topics to {args.output}")
