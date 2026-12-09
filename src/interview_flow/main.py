"""Main interview orchestrator managing conversation state and intent routing."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.interview_flow.audio_issue import AudioIssueHandler
from src.interview_flow.clarify import ClarifyHandler
from src.interview_flow.classification import IntentClassifier, IntentLabel
from src.interview_flow.end_interview import EndInterviewHandler
from src.interview_flow.evaluator import EvaluatorHandler, EvaluationStepResult, MAX_QUESTIONS_PER_TOPIC
from src.interview_flow.interview_process_question import InterviewProcessQuestionHandler
from src.interview_flow.interviewer import InterviewerHandler
from src.interview_flow.language_preference import LanguagePreferenceHandler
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
    build_context_window,
    reset_retry_notice_callback,
    set_retry_notice_callback,
    summarize_topic_from_evals,
)

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_TOPICS_PATH = PROJECT_ROOT / "candidate_topics.json"
DEFAULT_CONVERSATION_PATH = PROJECT_ROOT / "conversation_state.json"

# Fixed logistics topics — always prepended before technical topics.
# max_questions=2 means evaluator will ask at most 2 questions per logistics topic.
LOGISTICS_TOPICS: list[dict[str, Any]] = [
    {
        "topic": "Candidate Introduction",
        "competency": "Logistics",
        "is_logistics": True,
        "max_questions": 2,
        "goal": "Extract the candidate's name, current role/company, and a brief overview of their professional background.",
        "surface_level_focus": ["Name", "Current role and company", "Years of experience", "Key domain/skills overview"],
    },
    {
        "topic": "Salary Expectations",
        "competency": "Logistics",
        "is_logistics": True,
        "max_questions": 2,
        "goal": "Extract the candidate's expected compensation range and whether they are open to negotiation.",
        "surface_level_focus": ["Expected CTC or range", "Open to negotiation"],
    },
    {
        "topic": "Location and Relocation",
        "competency": "Logistics",
        "is_logistics": True,
        "max_questions": 2,
        "goal": "Establish whether the candidate is based in the job location or willing to relocate if required.",
        "surface_level_focus": ["Current city/location", "Willingness to relocate"],
    },
    {
        "topic": "Relocation Assistance",
        "competency": "Logistics",
        "is_logistics": True,
        "max_questions": 2,
        "goal": "Understand whether the candidate would need relocation assistance or support from the company.",
        "surface_level_focus": ["Needs relocation support", "Type of support expected"],
    },
]

DEFAULT_FALLBACK_TOPICS: list[dict[str, Any]] = [
    {
        "topic": "Hash Maps & Lookup Complexity",
        "competency": "Data Structures",
        "goal": "Verify surface-level understanding of how hash maps achieve O(1) lookup and handle collisions.",
        "surface_level_focus": ["Hashing to buckets", "Collision handling"],
    }
]

CLOSING_QA_TOPIC: dict[str, Any] = {
    "topic": "Candidate Questions",
    "competency": "Closing Q&A",
    "is_logistics": True,
    "is_closing_qa": True,
    "max_questions": 3,
    "goal": "Ask if the candidate has any final questions about the role, team, Velora Technologies, or the interview process, and wrap up once they have no more questions.",
    "surface_level_focus": ["Candidate confirmed they have no more questions"],
}

# Maximum number of ORGANIZATION_QUESTION or INTERVIEW_PROCESS_QUESTION answers
# allowed during the interview before the interviewer redirects to the interview.
MAX_SIDE_QUESTIONS_PER_TYPE = 2

FILLER_PHRASES: tuple[str, ...] = (
    "Got it.",
    "Makes sense.",
    "Okay, I see.",
    "Alright, thank you.",
    "Understood.",
    "Right, noted.",
    "Thanks for sharing that.",
    "Okay, gotcha.",
    "Sure, that's clear.",
)


class TopicPrefetcher:
    """Background pre-generator for Q1 of the next topic so topic transitions are instant."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._pending: dict[int, Future[str]] = {}

    def schedule(
        self,
        topic_index: int,
        topic_info: dict[str, Any],
        evaluator: EvaluatorHandler,
        interviewer: InterviewerHandler,
    ) -> None:
        """Start generating Q1 for `topic_index` in the background if not already scheduled."""
        if topic_index in self._pending:
            return

        def _generate() -> str:
            token = set_retry_notice_callback(None)
            try:
                first_eval = evaluator.evaluate(topic_info=topic_info, num_questions=0)
                prefetch_ctx = {
                    "current_topic_index": topic_index,
                    "current_topic": topic_info.get("topic", ""),
                    "messages": [],
                    "topic_summaries": {},
                }
                return interviewer.run(first_eval, topic_info, conversation=prefetch_ctx)
            finally:
                reset_retry_notice_callback(token)

        self._pending[topic_index] = self._executor.submit(_generate)

    def consume(self, topic_index: int, timeout: float = 0.05) -> str | None:
        """Return pre-generated Q1 if ready within `timeout` seconds, else None."""
        fut = self._pending.pop(topic_index, None)
        if fut is None:
            return None
        if not fut.done():
            try:
                return fut.result(timeout=timeout)
            except Exception:
                return None
        try:
            return fut.result()
        except Exception:
            return None


class BackgroundEvalWorker:
    """Runs topic-end evidence summaries asynchronously without blocking live turns."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=2)
        self._lock = threading.Lock()
        self._futures: list[Future[None]] = []

    def submit_topic_summary(
        self,
        topic_info: dict[str, Any],
        qa_snapshot: list[dict[str, Any]],
        evaluator: EvaluatorHandler,
        conversation: dict[str, Any],
    ) -> None:
        """Capture an immutable snapshot and summarize the completed topic in the background."""
        topic_name = topic_info.get("topic", "")
        topic_copy = dict(topic_info)
        qa_copy = [dict(x) for x in qa_snapshot]

        def _run() -> None:
            token = set_retry_notice_callback(None)
            try:
                out = evaluator.summarize_topic(topic_copy, qa_copy)
                with self._lock:
                    conversation.setdefault("topic_summaries", {})[topic_name] = out.evidence_summary
                    for ev in reversed(conversation.get("evaluations", [])):
                        if ev.get("topic") == topic_name:
                            ev["evidence_summary"] = out.evidence_summary
                            ev["confidence"] = out.confidence
                            if out.gap:
                                ev["gap"] = out.gap
                            break
            except Exception:
                pass
            finally:
                reset_retry_notice_callback(token)

        self._futures.append(self._executor.submit(_run))

    def flush(self, timeout: float = 10.0) -> None:
        """Wait for all pending background topic summaries to finish."""
        pending = list(self._futures)
        self._futures.clear()
        deadline = time.perf_counter() + timeout
        for fut in pending:
            remaining = max(0.0, deadline - time.perf_counter())
            try:
                fut.result(timeout=remaining)
            except Exception:
                pass


def load_topics(topics_path: Path | None = None) -> list[dict[str, Any]]:
    """Load topics: logistics topics first, then technical topics, then closing Q&A."""
    path = topics_path or DEFAULT_TOPICS_PATH
    technical: list[dict[str, Any]] = []
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        technical = data.get("topics", [])
    if not technical:
        technical = [dict(t) for t in DEFAULT_FALLBACK_TOPICS]
    return [dict(t) for t in LOGISTICS_TOPICS] + technical + [dict(CLOSING_QA_TOPIC)]


def save_conversation(
    conversation: dict[str, Any],
    output_path: Path | None = None,
) -> None:
    """Persist conversation state and evaluations to JSON."""
    path = output_path or DEFAULT_CONVERSATION_PATH
    path.write_text(json.dumps(conversation, indent=2, ensure_ascii=False), encoding="utf-8")


def create_conversation(
    initial_question: str,
    topics: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Create the conversation JSON object with topics and the initial interviewer question."""
    topic_list = topics if topics is not None else load_topics()
    return {
        "status": "active",
        "topics": topic_list,
        "current_topic_index": 0,
        "num_questions": 1,
        "current_question": initial_question,
        "evaluations": [],
        "current_topic_answers": [],
        "topic_summaries": {},
        "side_question_counts": {
            "ORGANIZATION_QUESTION": 0,
            "INTERVIEW_PROCESS_QUESTION": 0,
        },
        "messages": [
            {
                "role": "interviewer",
                "content": initial_question,
                "topic": topic_list[0]["topic"] if topic_list else "",
                "question_number": 1,
            }
        ],
    }


def append_message(
    conversation: dict[str, Any],
    role: str,
    content: str,
    intent: str | None = None,
    topic: str | None = None,
    question_number: int | None = None,
) -> None:
    """Append a turn to the conversation JSON object."""
    entry: dict[str, Any] = {"role": role, "content": content}
    if intent is not None:
        entry["intent"] = intent
    if topic is not None:
        entry["topic"] = topic
    if question_number is not None:
        entry["question_number"] = question_number
    conversation["messages"].append(entry)


def _handle_answer_flow_stream(
    utterance: str,
    conversation: dict[str, Any],
    evaluator: EvaluatorHandler,
    interviewer: InterviewerHandler,
    filler_used: bool = False,
    prefetcher: TopicPrefetcher | None = None,
    abort_event: threading.Event | None = None,
    bg_worker: BackgroundEvalWorker | None = None,
) -> Iterator[dict[str, Any]]:
    """Evaluate the candidate answer and stream either a follow-up or the next topic's Q1."""
    topics = conversation.get("topics", [])
    topic_idx = conversation.get("current_topic_index", 0)
    num_questions = conversation.get("num_questions", 1)
    topic_info = topics[topic_idx]
    max_questions = int(topic_info.get("max_questions") or MAX_QUESTIONS_PER_TOPIC)
    current_question = conversation.get("current_question", "")

    prev_topic_answers = list(conversation.get("current_topic_answers", []))[-2:]
    qa_snapshot = prev_topic_answers + [{"question": current_question, "answer": utterance}]

    previous_gap = ""
    for ev in reversed(conversation.get("evaluations", [])):
        if ev.get("topic") == topic_info["topic"]:
            previous_gap = ev.get("gap", "")
            break

    if num_questions >= max_questions:
        # Hard-cap fast path: skip synchronous Evaluator (0 ms) and summarize asynchronously.
        evaluator_ms = 0.0
        eval_op = EvaluationStepResult(
            next_topic=True,
            topic=topic_info["topic"],
            gap="",
            num_questions=num_questions,
        )
    else:
        eval_t0 = time.perf_counter()
        eval_op = evaluator.evaluate(
            topic_info=topic_info,
            num_questions=num_questions,
            candidate_answer=utterance,
            topic_history=prev_topic_answers,
            current_question=current_question,
            previous_gap=previous_gap,
        )
        evaluator_ms = round((time.perf_counter() - eval_t0) * 1000, 1)

    conversation.setdefault("evaluations", []).append(eval_op.model_dump())

    if eval_op.next_topic:
        # Compute topic summary asynchronously if bg_worker is provided; otherwise fallback in Python.
        if bg_worker is not None:
            bg_worker.submit_topic_summary(topic_info, qa_snapshot, evaluator, conversation)
        else:
            conversation.setdefault("topic_summaries", {})[topic_info["topic"]] = summarize_topic_from_evals(
                topic_info["topic"], conversation.get("evaluations", [])
            )
        conversation["current_topic_answers"] = []

        next_idx = topic_idx + 1
        if next_idx >= len(topics):
            conversation["status"] = "ended"
            conversation["end_event"] = {"event": "END_INTERVIEW", "reason": "COMPLETED"}
            closing = "Thank you for your time today. That concludes all our screening topics, and our team will be in touch with next steps."
            append_message(conversation, role="interviewer", content=closing)
            yield {"type": "token", "text": closing}
            yield {
                "type": "done",
                "response": closing,
                "event": "END_INTERVIEW",
                "evaluator_ms": evaluator_ms,
                "handler_ttft_ms": 0.0,
                "handler_total_ms": 0.0,
            }
            return

        conversation["current_topic_index"] = next_idx
        next_topic_info = topics[next_idx]
        first_eval = evaluator.evaluate(topic_info=next_topic_info, num_questions=0)

        cached_q = prefetcher.consume(next_idx) if prefetcher is not None else None
        if cached_q:
            transition = "" if filler_used else "Okay, moving on — "
            next_question = f"{transition}{cached_q}".strip()
            handler_ttft_ms = 0.0
            handler_total_ms = 0.0
            yield {"type": "token", "text": next_question}
        else:
            chunks: list[str] = []
            handler_t0 = time.perf_counter()
            first_token_ms: float | None = None
            for chunk in interviewer.stream(first_eval, next_topic_info, conversation, filler_used=filler_used):
                if abort_event is not None and abort_event.is_set():
                    break
                if first_token_ms is None and chunk:
                    first_token_ms = round((time.perf_counter() - handler_t0) * 1000, 1)
                chunks.append(chunk)
                yield {"type": "token", "text": chunk}
            handler_total_ms = round((time.perf_counter() - handler_t0) * 1000, 1)
            handler_ttft_ms = first_token_ms if first_token_ms is not None else handler_total_ms
            next_question = "".join(chunks).strip()

        conversation["num_questions"] = first_eval.num_questions
        if next_question:
            conversation["current_question"] = next_question
            append_message(
                conversation,
                role="interviewer",
                content=next_question,
                topic=next_topic_info["topic"],
                question_number=first_eval.num_questions,
            )
        # Pre-generate Q1 for the topic after next in the background.
        if prefetcher is not None and next_idx + 1 < len(topics):
            prefetcher.schedule(next_idx + 1, topics[next_idx + 1], evaluator, interviewer)

        yield {
            "type": "done",
            "response": next_question,
            "event": None,
            "evaluator_ms": evaluator_ms,
            "handler_ttft_ms": handler_ttft_ms,
            "handler_total_ms": handler_total_ms,
        }
        return

    chunks = []
    handler_t0 = time.perf_counter()
    first_token_ms = None
    for chunk in interviewer.stream(eval_op, topic_info, conversation, filler_used=filler_used):
        if abort_event is not None and abort_event.is_set():
            break
        if first_token_ms is None and chunk:
            first_token_ms = round((time.perf_counter() - handler_t0) * 1000, 1)
        chunks.append(chunk)
        yield {"type": "token", "text": chunk}
    handler_total_ms = round((time.perf_counter() - handler_t0) * 1000, 1)
    next_question = "".join(chunks).strip()
    conversation["current_topic_answers"] = qa_snapshot[-2:]
    conversation["num_questions"] = eval_op.num_questions
    if next_question:
        conversation["current_question"] = next_question
        append_message(
            conversation,
            role="interviewer",
            content=next_question,
            topic=topic_info["topic"],
            question_number=eval_op.num_questions,
        )
    yield {
        "type": "done",
        "response": next_question,
        "event": None,
        "evaluator_ms": evaluator_ms,
        "handler_ttft_ms": first_token_ms if first_token_ms is not None else handler_total_ms,
        "handler_total_ms": handler_total_ms,
    }


def _handle_answer_flow(
    utterance: str,
    conversation: dict[str, Any],
    evaluator: EvaluatorHandler,
    interviewer: InterviewerHandler,
) -> tuple[str, str | None]:
    """Evaluate the candidate answer and ask either a follow-up or the next topic's Q1."""
    for event in _handle_answer_flow_stream(utterance, conversation, evaluator, interviewer):
        if event["type"] == "done":
            return event["response"], event["event"]
    return "", None


def process_candidate_turn_stream(
    utterance: str,
    conversation: dict[str, Any],
    classifier: IntentClassifier,
    repeat_handler: RepeatHandler,
    rephrase_handler: RephraseHandler,
    unclear_handler: UnclearHandler | None = None,
    clarify_handler: ClarifyHandler | None = None,
    more_time_handler: RequestMoreTimeHandler | None = None,
    unsafe_handler: UnsafeOrAbusiveHandler | None = None,
    off_topic_handler: OffTopicHandler | None = None,
    pause_handler: PauseOrResumeHandler | None = None,
    language_handler: LanguagePreferenceHandler | None = None,
    audio_handler: AudioIssueHandler | None = None,
    hint_handler: RequestHintHandler | None = None,
    evaluator_handler: EvaluatorHandler | None = None,
    interviewer_handler: InterviewerHandler | None = None,
    org_question_handler: OrganizationQuestionHandler | None = None,
    process_question_handler: InterviewProcessQuestionHandler | None = None,
    end_interview_handler: EndInterviewHandler | None = None,
    save_path: Path | None = None,
    prefetcher: TopicPrefetcher | None = None,
    emit_filler: bool = False,
    on_retry: Callable[[str], None] | None = None,
    abort_event: threading.Event | None = None,
    bg_worker: BackgroundEvalWorker | None = None,
) -> Iterator[dict[str, Any]]:
    """Classify the candidate utterance, stream the response tokens, and yield a final done event."""
    turn_t0 = time.perf_counter()
    retry_token = set_retry_notice_callback(on_retry)

    routing: dict[str, Any] = {}
    decision_1_ms: float | None = None
    response_text: str | None = None
    event: str | None = None
    evaluator_ms: float | None = None
    handler_ttft_ms: float | None = None
    handler_total_ms: float | None = None

    try:
        d1_t0 = time.perf_counter()
        classification = classifier.classify(
            utterance=utterance,
            current_question=conversation.get("current_question"),
            recent_messages=conversation.get("messages", [])[-4:],
        )
        decision_1_ms = round((time.perf_counter() - d1_t0) * 1000, 1)
        routing = classification.to_routing_dict()
        topics = conversation.get("topics", [])
        topic_idx = conversation.get("current_topic_index", 0)
        current_topic = topics[topic_idx]["topic"] if topic_idx < len(topics) else None

        append_message(
            conversation,
            role="candidate",
            content=utterance,
            intent=routing["intent"],
            topic=current_topic,
        )

        streaming_handlers: dict[IntentLabel, Any] = {
            IntentLabel.REPEAT_QUESTION: repeat_handler,
            IntentLabel.REPHRASE_QUESTION: rephrase_handler,
            IntentLabel.CLARIFY_QUESTION: clarify_handler or ClarifyHandler(),
            IntentLabel.OFF_TOPIC: off_topic_handler or OffTopicHandler(),
            IntentLabel.REQUEST_HINT_OR_ANSWER: hint_handler or RequestHintHandler(),
        }

        # Side-question intent types that have a usage counter.
        SIDE_Q_INTENTS: dict[IntentLabel, str] = {
            IntentLabel.ORGANIZATION_QUESTION: "ORGANIZATION_QUESTION",
            IntentLabel.INTERVIEW_PROCESS_QUESTION: "INTERVIEW_PROCESS_QUESTION",
        }

        if classification.intent == IntentLabel.ANSWER:
            filler_used = False
            if emit_filler:
                filler_idx = int(conversation.get("_filler_idx", 0))
                filler_text = FILLER_PHRASES[filler_idx % len(FILLER_PHRASES)]
                conversation["_filler_idx"] = filler_idx + 1
                filler_used = True
                yield {"type": "filler", "intent": "ANSWER", "text": filler_text}

            for item in _handle_answer_flow_stream(
                utterance=utterance,
                conversation=conversation,
                evaluator=evaluator_handler or EvaluatorHandler(),
                interviewer=interviewer_handler or InterviewerHandler(),
                filler_used=filler_used,
                prefetcher=prefetcher,
                abort_event=abort_event,
                bg_worker=bg_worker,
            ):
                if item["type"] == "token":
                    yield item
                elif item["type"] == "done":
                    response_text = item["response"]
                    event = item["event"]
                    evaluator_ms = item.get("evaluator_ms")
                    handler_ttft_ms = item.get("handler_ttft_ms")
                    handler_total_ms = item.get("handler_total_ms")

        elif classification.intent == IntentLabel.ACKNOWLEDGMENT:
            # Route straight to Interviewer using last eval_op — do NOT increment num_questions.
            topics_list = conversation.get("topics", [])
            topic_idx = conversation.get("current_topic_index", 0)
            topic_info = topics_list[topic_idx] if topic_idx < len(topics_list) else {}

            # If we are already on the closing Q&A topic and the candidate acknowledges ("I'm good, thanks"), wrap up cleanly.
            if topic_info.get("is_closing_qa"):
                conversation["status"] = "ended"
                conversation["end_event"] = {"event": "END_INTERVIEW", "reason": "COMPLETED"}
                response_text = "Thank you for your time today. That concludes all our screening topics, and our team will be in touch with next steps."
                event = "END_INTERVIEW"
                handler_ttft_ms = 0.0
                handler_total_ms = 0.0
                append_message(conversation, role="interviewer", content=response_text)
                yield {"type": "token", "text": response_text}
            else:
                evals = conversation.get("evaluations", [])
                last_eval: EvaluationStepResult | dict[str, Any] = (
                    EvaluationStepResult(**evals[-1]) if evals else {
                        "next_topic": False,
                        "topic": topic_info.get("topic", ""),
                        "gap": topic_info.get("goal", ""),
                        "num_questions": conversation.get("num_questions", 1),
                    }
                )
                interviewer = interviewer_handler or InterviewerHandler()
                chunks: list[str] = []
                h_t0 = time.perf_counter()
                for chunk in interviewer.stream(last_eval, topic_info, conversation):
                    if abort_event is not None and abort_event.is_set():
                        break
                    if handler_ttft_ms is None and chunk:
                        handler_ttft_ms = round((time.perf_counter() - h_t0) * 1000, 1)
                    chunks.append(chunk)
                    yield {"type": "token", "text": chunk}
                handler_total_ms = round((time.perf_counter() - h_t0) * 1000, 1)
                if handler_ttft_ms is None:
                    handler_ttft_ms = handler_total_ms
                response_text = "".join(chunks).strip()
                append_message(conversation, role="interviewer", content=response_text)

        elif classification.intent in SIDE_Q_INTENTS:
            topics_list = conversation.get("topics", [])
            topic_idx = conversation.get("current_topic_index", 0)
            topic_info = topics_list[topic_idx] if topic_idx < len(topics_list) else {}
            is_closing_qa = bool(topic_info.get("is_closing_qa"))

            counter_key = SIDE_Q_INTENTS[classification.intent]
            side_counts = conversation.setdefault("side_question_counts", {
                "ORGANIZATION_QUESTION": 0, "INTERVIEW_PROCESS_QUESTION": 0
            })
            current_count = side_counts.get(counter_key, 0)

            if not is_closing_qa and current_count >= MAX_SIDE_QUESTIONS_PER_TYPE:
                # Limit reached mid-interview — politely redirect and re-anchor to current question.
                current_q = conversation.get("current_question", "my previous question")
                response_text = (
                    "That's a great question! I want to make sure we get through all the screening topics first — "
                    "let's save that for a discussion at the end of the interview. "
                    f"Coming back to where we were: {current_q}"
                )
                handler_ttft_ms = 0.0
                handler_total_ms = 0.0
                append_message(conversation, role="interviewer", content=response_text)
                yield {"type": "token", "text": response_text}
            else:
                if not is_closing_qa:
                    side_counts[counter_key] = current_count + 1
                handler = (
                    (org_question_handler or OrganizationQuestionHandler())
                    if classification.intent == IntentLabel.ORGANIZATION_QUESTION
                    else (process_question_handler or InterviewProcessQuestionHandler())
                )
                chunks = []
                compact_ctx = build_context_window(conversation)
                h_t0 = time.perf_counter()
                for chunk in handler.stream(compact_ctx):
                    if abort_event is not None and abort_event.is_set():
                        break
                    if handler_ttft_ms is None and chunk:
                        handler_ttft_ms = round((time.perf_counter() - h_t0) * 1000, 1)
                    chunks.append(chunk)
                    yield {"type": "token", "text": chunk}
                handler_total_ms = round((time.perf_counter() - h_t0) * 1000, 1)
                if handler_ttft_ms is None:
                    handler_ttft_ms = handler_total_ms
                # After answering, either invite more closing questions or re-anchor to pending question.
                if is_closing_qa:
                    reanchor = " Is there anything else you'd like to ask before we wrap up?"
                else:
                    current_q = conversation.get("current_question")
                    reanchor = f" — Coming back to my earlier question: {current_q}" if current_q else ""
                reanchor_text = "".join(chunks).strip() + reanchor
                response_text = reanchor_text
                append_message(conversation, role="interviewer", content=response_text)

        elif classification.intent in streaming_handlers:
            handler = streaming_handlers[classification.intent]
            chunks: list[str] = []
            compact_ctx = build_context_window(conversation)
            h_t0 = time.perf_counter()
            for chunk in handler.stream(compact_ctx):
                if abort_event is not None and abort_event.is_set():
                    break
                if handler_ttft_ms is None and chunk:
                    handler_ttft_ms = round((time.perf_counter() - h_t0) * 1000, 1)
                chunks.append(chunk)
                yield {"type": "token", "text": chunk}
            handler_total_ms = round((time.perf_counter() - h_t0) * 1000, 1)
            if handler_ttft_ms is None:
                handler_ttft_ms = handler_total_ms
            response_text = "".join(chunks).strip()
            append_message(conversation, role="interviewer", content=response_text)
            if classification.intent == IntentLabel.CLARIFY_QUESTION and response_text:
                clarify_hist = list(conversation.get("current_topic_answers", []))
                clarify_hist.append({"clarification_question": utterance, "clarification_answer": response_text})
                conversation["current_topic_answers"] = clarify_hist[-2:]
        elif classification.intent == IntentLabel.REQUEST_MORE_TIME:
            handler = more_time_handler or RequestMoreTimeHandler()
            response_text = handler.run(conversation)
        elif classification.intent == IntentLabel.PAUSE_OR_RESUME:
            handler = pause_handler or PauseOrResumeHandler()
            response_text = handler.run(conversation)
        elif classification.intent == IntentLabel.LANGUAGE_OR_SPEECH_PREFERENCE:
            handler = language_handler or LanguagePreferenceHandler()
            response_text = handler.run(conversation)
        elif classification.intent == IntentLabel.AUDIO_OR_TECHNICAL_ISSUE:
            handler = audio_handler or AudioIssueHandler()
            response_text = handler.run(conversation)
        elif classification.intent == IntentLabel.END_INTERVIEW:
            handler = end_interview_handler or EndInterviewHandler()
            result = handler.run(conversation)
            response_text = result["response"]
            event = result["event"]
        elif classification.intent == IntentLabel.UNSAFE_OR_ABUSIVE:
            handler = unsafe_handler or UnsafeOrAbusiveHandler()
            result = handler.run(conversation)
            response_text = result["response"]
            event = result["event"]
        elif classification.intent == IntentLabel.UNCLEAR:
            handler = unclear_handler or UnclearHandler()
            response_text = handler.run(conversation)

        if classification.intent not in streaming_handlers and classification.intent not in (
            IntentLabel.ANSWER,
            IntentLabel.ACKNOWLEDGMENT,
            IntentLabel.ORGANIZATION_QUESTION,
            IntentLabel.INTERVIEW_PROCESS_QUESTION,
        ):
            if response_text:
                append_message(conversation, role="interviewer", content=response_text)
                yield {"type": "token", "text": response_text}
    except (LLMUnavailableError, Exception):
        conversation["status"] = "ended"
        conversation["end_event"] = {"event": "END_INTERVIEW", "reason": "TECHNICAL_FAILURE"}
        response_text = FATAL_TECH_DIFFICULTY_MESSAGE
        event = "END_INTERVIEW"
        append_message(conversation, role="interviewer", content=response_text)
        yield {"type": "token", "text": response_text}
    finally:
        reset_retry_notice_callback(retry_token)

    was_interrupted = bool(abort_event is not None and abort_event.is_set())
    if was_interrupted and conversation.get("messages") and conversation["messages"][-1].get("role") == "interviewer":
        conversation["messages"][-1]["interrupted"] = True

    if save_path is not None:
        save_conversation(conversation, save_path)

    total_turn_ms = round((time.perf_counter() - turn_t0) * 1000, 1)
    timings: dict[str, float | None] = {
        "decision_1_ms": decision_1_ms,
        "evaluator_ms": evaluator_ms,
        "handler_ttft_ms": handler_ttft_ms if handler_ttft_ms is not None else 0.0,
        "handler_total_ms": handler_total_ms if handler_total_ms is not None else 0.0,
        "total_turn_ms": total_turn_ms,
    }

    yield {
        "type": "done",
        "routing": routing,
        "response": response_text,
        "event": event,
        "interrupted": was_interrupted,
        "timings": timings,
    }


def process_candidate_turn(
    utterance: str,
    conversation: dict[str, Any],
    classifier: IntentClassifier,
    repeat_handler: RepeatHandler,
    rephrase_handler: RephraseHandler,
    unclear_handler: UnclearHandler | None = None,
    clarify_handler: ClarifyHandler | None = None,
    more_time_handler: RequestMoreTimeHandler | None = None,
    unsafe_handler: UnsafeOrAbusiveHandler | None = None,
    off_topic_handler: OffTopicHandler | None = None,
    pause_handler: PauseOrResumeHandler | None = None,
    language_handler: LanguagePreferenceHandler | None = None,
    audio_handler: AudioIssueHandler | None = None,
    hint_handler: RequestHintHandler | None = None,
    evaluator_handler: EvaluatorHandler | None = None,
    interviewer_handler: InterviewerHandler | None = None,
    org_question_handler: OrganizationQuestionHandler | None = None,
    process_question_handler: InterviewProcessQuestionHandler | None = None,
    end_interview_handler: EndInterviewHandler | None = None,
    save_path: Path | None = None,
) -> dict[str, Any]:
    """Classify the candidate utterance and route to the appropriate flow."""
    for item in process_candidate_turn_stream(
        utterance=utterance,
        conversation=conversation,
        classifier=classifier,
        repeat_handler=repeat_handler,
        rephrase_handler=rephrase_handler,
        unclear_handler=unclear_handler,
        clarify_handler=clarify_handler,
        more_time_handler=more_time_handler,
        unsafe_handler=unsafe_handler,
        off_topic_handler=off_topic_handler,
        pause_handler=pause_handler,
        language_handler=language_handler,
        audio_handler=audio_handler,
        hint_handler=hint_handler,
        evaluator_handler=evaluator_handler,
        interviewer_handler=interviewer_handler,
        org_question_handler=org_question_handler,
        process_question_handler=process_question_handler,
        end_interview_handler=end_interview_handler,
        save_path=save_path,
    ):
        if item["type"] == "done":
            return {"routing": item["routing"], "response": item["response"], "event": item["event"]}
    return {"routing": {}, "response": None, "event": None}


def main() -> None:
    """Run an interactive CLI loop demonstrating conversation JSON + intent routing."""
    topics = load_topics()
    evaluator_handler = EvaluatorHandler()
    interviewer_handler = InterviewerHandler()

    first_eval = evaluator_handler.evaluate(topic_info=topics[0], num_questions=0)
    initial_question = interviewer_handler.run(first_eval, topics[0])
    conversation = create_conversation(initial_question, topics=topics)

    classifier = IntentClassifier()
    repeat_handler = RepeatHandler()
    rephrase_handler = RephraseHandler()
    clarify_handler = ClarifyHandler()
    more_time_handler = RequestMoreTimeHandler()
    pause_handler = PauseOrResumeHandler()
    language_handler = LanguagePreferenceHandler()
    audio_handler = AudioIssueHandler()
    hint_handler = RequestHintHandler()
    off_topic_handler = OffTopicHandler()
    unsafe_handler = UnsafeOrAbusiveHandler()
    unclear_handler = UnclearHandler()
    org_handler = OrganizationQuestionHandler()
    process_handler = InterviewProcessQuestionHandler()
    end_handler = EndInterviewHandler()

    print(f"Interviewer: {initial_question}")
    print("Type candidate responses (or 'quit' to exit, 'dump' to print conversation JSON).\n")

    while True:
        utterance = input("Candidate: ").strip()
        if not utterance:
            continue
        if utterance.lower() in {"quit", "exit"}:
            break
        if utterance.lower() == "dump":
            print(json.dumps(conversation, indent=2, ensure_ascii=False))
            continue

        turn_result = process_candidate_turn(
            utterance=utterance,
            conversation=conversation,
            classifier=classifier,
            repeat_handler=repeat_handler,
            rephrase_handler=rephrase_handler,
            unclear_handler=unclear_handler,
            clarify_handler=clarify_handler,
            more_time_handler=more_time_handler,
            unsafe_handler=unsafe_handler,
            off_topic_handler=off_topic_handler,
            pause_handler=pause_handler,
            language_handler=language_handler,
            audio_handler=audio_handler,
            hint_handler=hint_handler,
            evaluator_handler=evaluator_handler,
            interviewer_handler=interviewer_handler,
            org_question_handler=org_handler,
            process_question_handler=process_handler,
            end_interview_handler=end_handler,
            save_path=DEFAULT_CONVERSATION_PATH,
        )
        print(f"[Decision 1] {json.dumps(turn_result['routing'])}")
        if turn_result["response"]:
            print(f"Interviewer: {turn_result['response']}\n")
        else:
            print(f"[Routed to {turn_result['routing']['intent']} flow — not yet wired]\n")

        if turn_result.get("event") == "END_INTERVIEW":
            print("[Event] END_INTERVIEW triggered.")
            break


if __name__ == "__main__":
    main()
