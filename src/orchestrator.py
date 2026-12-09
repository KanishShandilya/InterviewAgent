"""Master Orchestrator — unified phase controller for the full interview pipeline.

Owns conversation["phase"] and routes every candidate turn through a single unified
evaluator+interviewer flow. Logistics topics (intro, salary, location, relocation)
are the first topics in the topic list — there is no separate intro phase.

Phases:
  interview  → process_candidate_turn_stream() handles all topics (logistics first, then technical)
  completed  → no-op, interview is over

No LLM calls are made here. All intelligence lives in the individual handlers.
Decision 1 (IntentClassifier) always runs first.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.interview_flow.audio_issue import AudioIssueHandler
from src.interview_flow.clarify import ClarifyHandler
from src.interview_flow.classification import IntentClassifier, IntentLabel
from src.interview_flow.end_interview import EndInterviewHandler
from src.interview_flow.evaluator import EvaluatorHandler
from src.interview_flow.interview_process_question import InterviewProcessQuestionHandler
from src.interview_flow.interviewer import InterviewerHandler
from src.interview_flow.language_preference import LanguagePreferenceHandler
from src.interview_flow.main import (
    BackgroundEvalWorker,
    TopicPrefetcher,
    append_message,
    create_conversation,
    load_topics,
    process_candidate_turn,
    process_candidate_turn_stream,
    save_conversation,
)
from src.interview_flow.off_topic import OffTopicHandler
from src.interview_flow.organization_question import OrganizationQuestionHandler
from src.interview_flow.pause_or_resume import PauseOrResumeHandler
from src.interview_flow.repeat import RepeatHandler
from src.interview_flow.rephrase import RephraseHandler
from src.interview_flow.request_hint import RequestHintHandler
from src.interview_flow.request_more_time import RequestMoreTimeHandler
from src.interview_flow.unclear import UnclearHandler
from src.interview_flow.unsafe_or_abusive import UnsafeOrAbusiveHandler
from src.llm_utils import (
    FATAL_TECH_DIFFICULTY_MESSAGE,
    LLMUnavailableError,
    reset_retry_notice_callback,
    set_retry_notice_callback,
)

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STATE_PATH = PROJECT_ROOT / "conversation_state.json"


class MasterOrchestrator:
    """Pure Python controller owning conversation phase and routing all candidate turns."""

    def __init__(
        self,
        topics_path: Path | None = None,
        state_path: Path | None = None,
        on_retry: Callable[[str], None] | None = None,
    ) -> None:
        self.state_path = state_path or DEFAULT_STATE_PATH

        # --- Shared infrastructure ---
        self.classifier = IntentClassifier()
        topics = load_topics(topics_path)

        # --- Interview flow handlers ---
        self.evaluator = EvaluatorHandler()
        self.interviewer = InterviewerHandler()

        self.handlers: dict[str, Any] = {
            "repeat": RepeatHandler(),
            "rephrase": RephraseHandler(),
            "clarify": ClarifyHandler(),
            "more_time": RequestMoreTimeHandler(),
            "pause": PauseOrResumeHandler(),
            "language": LanguagePreferenceHandler(),
            "audio": AudioIssueHandler(),
            "hint": RequestHintHandler(),
            "off_topic": OffTopicHandler(),
            "unsafe": UnsafeOrAbusiveHandler(),
            "unclear": UnclearHandler(),
            "org": OrganizationQuestionHandler(),
            "process_q": InterviewProcessQuestionHandler(),
            "end": EndInterviewHandler(),
        }

        # --- Single unified conversation (logistics topics first, then technical) ---
        # Pre-generate Q1 of Topic 1 (the first logistics topic: "Candidate Introduction")
        self.prefetcher = TopicPrefetcher()
        self.bg_worker = BackgroundEvalWorker()
        retry_token = set_retry_notice_callback(on_retry)
        try:
            first_eval = self.evaluator.evaluate(topic_info=topics[0], num_questions=0)
            first_question = self.interviewer.run(first_eval, topics[0])
            self.conversation = create_conversation(first_question, topics=topics)
            self.conversation["phase"] = "interview"
            self.conversation["status"] = "active"
            if len(topics) > 1:
                self.prefetcher.schedule(1, topics[1], self.evaluator, self.interviewer)
        except (LLMUnavailableError, Exception):
            self.conversation = create_conversation(FATAL_TECH_DIFFICULTY_MESSAGE, topics=topics)
            self.conversation["phase"] = "completed"
            self.conversation["status"] = "ended"
            self.conversation["termination_reason"] = "TECHNICAL_FAILURE"
            self.conversation["end_event"] = {"event": "END_INTERVIEW", "reason": "TECHNICAL_FAILURE"}
        finally:
            reset_retry_notice_callback(retry_token)

    # ------------------------------------------------------------------
    def process_turn_stream(
        self,
        utterance: str,
        emit_filler: bool = True,
        on_retry: Callable[[str], None] | None = None,
        abort_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Process one candidate utterance, streaming tokens, then yield a final done event."""
        if self.conversation.get("phase") == "completed":
            yield {"type": "done", "phase": "completed", "routing": {}, "response": None, "event": None}
            return

        response_text: str | None = None
        event: str | None = None
        routing: dict[str, Any] = {}
        timings: dict[str, Any] = {}

        interrupted = False

        for item in process_candidate_turn_stream(
            utterance=utterance,
            conversation=self.conversation,
            classifier=self.classifier,
            repeat_handler=self.handlers["repeat"],
            rephrase_handler=self.handlers["rephrase"],
            unclear_handler=self.handlers["unclear"],
            clarify_handler=self.handlers["clarify"],
            more_time_handler=self.handlers["more_time"],
            unsafe_handler=self.handlers["unsafe"],
            off_topic_handler=self.handlers["off_topic"],
            pause_handler=self.handlers["pause"],
            language_handler=self.handlers["language"],
            audio_handler=self.handlers["audio"],
            hint_handler=self.handlers["hint"],
            evaluator_handler=self.evaluator,
            interviewer_handler=self.interviewer,
            org_question_handler=self.handlers["org"],
            process_question_handler=self.handlers["process_q"],
            end_interview_handler=self.handlers["end"],
            save_path=self.state_path,
            prefetcher=self.prefetcher,
            emit_filler=emit_filler,
            on_retry=on_retry,
            abort_event=abort_event,
            bg_worker=self.bg_worker,
        ):
            if item["type"] in ("filler", "token"):
                yield item
            elif item["type"] == "done":
                response_text = item["response"]
                event = item.get("event")
                routing = item.get("routing", {})
                timings = item.get("timings", {})
                interrupted = bool(item.get("interrupted", False))

        termination_reason: str | None = None
        if event == "END_INTERVIEW" or self.conversation.get("status") == "ended":
            self.conversation["phase"] = "completed"
            self.conversation["status"] = "ended"
            termination_reason = (
                self.conversation.get("end_event", {}).get("reason")
                or "COMPLETED"
            )
            self.conversation["termination_reason"] = termination_reason
            self.bg_worker.flush(timeout=10.0)

        save_conversation(self.conversation, self.state_path.parent / "master_state.json")

        yield {
            "type": "done",
            "phase": self.conversation["phase"],
            "routing": routing,
            "response": response_text,
            "event": event,
            "interrupted": interrupted,
            "termination_reason": termination_reason,
            "timings": timings,
        }

    def process_turn(self, utterance: str) -> dict[str, Any]:
        """Process one candidate utterance through Decision 1 and route to the active flow."""
        for item in self.process_turn_stream(utterance):
            if item["type"] == "done":
                return {k: v for k, v in item.items() if k != "type"}
        return {"phase": self.conversation.get("phase"), "routing": {}, "response": None, "event": None}

    def opening_message(self) -> str:
        """Return the first question the interviewer asks (Q1 of the first logistics topic)."""
        return self.conversation.get("current_question", "")


def main() -> None:
    """Run an end-to-end interactive CLI through the unified interview flow."""
    retry_printer = lambda msg: print(f"\nInterviewer: {msg}", flush=True)
    orchestrator = MasterOrchestrator(on_retry=retry_printer)

    print(f"Interviewer: {orchestrator.opening_message()}\n")
    if orchestrator.conversation.get("phase") == "completed":
        print("[Event] END_INTERVIEW triggered (TECHNICAL_FAILURE).")
        return
    print("Commands: 'quit' to exit | 'dump' to print state | 'topics' to list topics\n")

    while True:
        utterance = input("Candidate: ").strip()
        if not utterance:
            continue
        if utterance.lower() in {"quit", "exit"}:
            break
        if utterance.lower() == "dump":
            conv = dict(orchestrator.conversation)
            conv.pop("topics", None)  # keep dump readable
            print(json.dumps(conv, indent=2, ensure_ascii=False))
            continue
        if utterance.lower() == "topics":
            topics = orchestrator.conversation.get("topics", [])
            idx = orchestrator.conversation.get("current_topic_index", 0)
            for i, t in enumerate(topics):
                marker = "→" if i == idx else " "
                tag = "[logistics]" if t.get("is_logistics") else "[technical]"
                print(f"  {marker} {i+1}. {t['topic']} {tag}")
            continue

        result: dict[str, Any] = {}
        started_output = False
        for item in orchestrator.process_turn_stream(utterance, on_retry=retry_printer):
            if item["type"] == "filler":
                if not started_output:
                    print("Interviewer: ", end="", flush=True)
                    started_output = True
                print(f"{item['text']} ", end="", flush=True)
            elif item["type"] == "token":
                if not started_output:
                    print("Interviewer: ", end="", flush=True)
                    started_output = True
                print(item["text"], end="", flush=True)
            elif item["type"] == "done":
                result = item
        if started_output:
            print("\n")

        routing = result.get("routing", {})
        timings = result.get("timings", {})
        print(
            f"[Decision 1 | phase={result.get('phase')} | intent={routing.get('intent')} "
            f"| total={timings.get('total_turn_ms')}ms | d1={timings.get('decision_1_ms')}ms "
            f"| eval={timings.get('evaluator_ms')}ms | ttft={timings.get('handler_ttft_ms')}ms]"
        )

        if result.get("event") == "END_INTERVIEW":
            print("[Event] END_INTERVIEW triggered. Interview complete.")
            break
        if result.get("phase") == "completed":
            break


if __name__ == "__main__":
    main()
