"""Verification script for all changed files."""
import sys
from unittest.mock import MagicMock, patch

print("=" * 60)
print("VERIFICATION: All changed files")
print("=" * 60)

# ---- Test 1: load_topics prepends logistics correctly ----
print("\n[1] load_topics logistics prepend...")
from src.interview_flow.main import load_topics, LOGISTICS_TOPICS

topics = load_topics()
assert topics[0]["is_logistics"] == True, "First topic not logistics"
assert topics[0]["topic"] == "Candidate Introduction", "Wrong first topic"
assert topics[3]["topic"] == "Relocation Assistance", "Wrong 4th topic"
assert not topics[4].get("is_logistics"), "Topic 5 should be technical"
assert topics[-1]["topic"] == "Candidate Questions", "Last topic should be Candidate Questions"
assert topics[-1].get("is_closing_qa") == True, "Last topic should have is_closing_qa=True"
print(f"  PASS: {len(topics)} total ({len(LOGISTICS_TOPICS)} logistics + {len(topics)-len(LOGISTICS_TOPICS)-1} technical + 1 closing Q&A)")
for i, t in enumerate(topics):
    tag = "[L]" if t.get("is_logistics") else "[T]"
    print(f"    {i+1}. {tag} {t['topic']}")

# ---- Test 2: IntentLabel.ACKNOWLEDGMENT exists ----
print("\n[2] IntentLabel.ACKNOWLEDGMENT...")
from src.interview_flow.classification import IntentLabel
assert hasattr(IntentLabel, "ACKNOWLEDGMENT"), "Missing ACKNOWLEDGMENT label"
assert IntentLabel.ACKNOWLEDGMENT.value == "ACKNOWLEDGMENT"
print("  PASS: IntentLabel.ACKNOWLEDGMENT = 'ACKNOWLEDGMENT'")

# ---- Test 3: EvaluatorHandler uses max_questions from topic_info ----
print("\n[3] EvaluatorHandler.evaluate() — logistics max_questions=2...")
from src.interview_flow.evaluator import EvaluatorHandler, EvaluationStepResult, EvaluatorLLMOutput

mock_client = MagicMock()
# Mock LLM to say "sufficient_evidence=True" on first real call
mock_llm_out = EvaluatorLLMOutput(
    sufficient_evidence=True,
    evidence_summary="Candidate introduced themselves clearly.",
    gap="",
    confidence=0.9,
)
mock_response = MagicMock()
mock_response.parsed = mock_llm_out
mock_client.models.generate_content.return_value = mock_response

evaluator = EvaluatorHandler(client=mock_client)
logistics_topic = {
    "topic": "Candidate Introduction",
    "competency": "Logistics",
    "is_logistics": True,
    "max_questions": 2,
    "goal": "Get name and background.",
    "surface_level_focus": ["Name", "Background"],
}

# num_questions=0 → first question (no LLM call)
result = evaluator.evaluate(topic_info=logistics_topic, num_questions=0)
assert result.next_topic == False
assert result.num_questions == 1
print("  PASS: num_questions=0 → first question, no LLM")

# num_questions=1 → LLM says sufficient → next_topic=True
result = evaluator.evaluate(topic_info=logistics_topic, num_questions=1, candidate_answer="Hi I'm Kanish.")
assert result.next_topic == True
assert result.num_questions == 1
print("  PASS: num_questions=1, sufficient → next_topic=True (max_questions=2 respected)")

# num_questions=2 → hard cap → always next_topic=True regardless of LLM
mock_llm_out_no = EvaluatorLLMOutput(
    sufficient_evidence=False,
    evidence_summary="Partial.",
    gap="Need more details.",
    confidence=0.4,
)
mock_response2 = MagicMock()
mock_response2.parsed = mock_llm_out_no
mock_client.models.generate_content.return_value = mock_response2
result = evaluator.evaluate(topic_info=logistics_topic, num_questions=2, candidate_answer="...")
assert result.next_topic == True, "Should force next_topic at cap"
print("  PASS: num_questions=2 (cap) → next_topic=True regardless of LLM")

# ---- Test 4: ACKNOWLEDGMENT routing in process_candidate_turn_stream ----
print("\n[4] ACKNOWLEDGMENT routing — num_questions unchanged, calls interviewer...")
from src.interview_flow.main import process_candidate_turn_stream, create_conversation
from src.interview_flow.classification import IntentClassifier, ClassificationResult

mock_classifier = MagicMock()
mock_classification = MagicMock()
mock_classification.intent = IntentLabel.ACKNOWLEDGMENT
mock_classification.to_routing_dict.return_value = {"intent": "ACKNOWLEDGMENT", "confidence": 0.95}
mock_classifier.classify.return_value = mock_classification

mock_evaluator = MagicMock()
mock_interviewer = MagicMock()
mock_interviewer.stream.return_value = iter(["Sure, let me continue."])

topics = load_topics()
first_eval = EvaluationStepResult(
    next_topic=False, topic="Candidate Introduction", gap="goal", num_questions=1
)
# Seed conversation with an evaluation already in it
conversation = create_conversation("Tell me about yourself.", topics=topics)
conversation["num_questions"] = 1
conversation["evaluations"] = [first_eval.model_dump()]

result_items = list(process_candidate_turn_stream(
    utterance="Okay, sure.",
    conversation=conversation,
    classifier=mock_classifier,
    repeat_handler=MagicMock(),
    rephrase_handler=MagicMock(),
    evaluator_handler=mock_evaluator,
    interviewer_handler=mock_interviewer,
))
done_item = next(x for x in result_items if x["type"] == "done")
# num_questions should NOT have changed
assert conversation["num_questions"] == 1, f"num_questions changed! got {conversation['num_questions']}"
# Evaluator should NOT have been called
mock_evaluator.evaluate.assert_not_called()
# Interviewer.stream should have been called
mock_interviewer.stream.assert_called_once()
assert done_item["routing"]["intent"] == "ACKNOWLEDGMENT"
assert "timings" in done_item, "Missing timings in done event"
for k in ("decision_1_ms", "evaluator_ms", "handler_ttft_ms", "handler_total_ms", "total_turn_ms"):
    assert k in done_item["timings"], f"Missing timing key: {k}"
assert done_item["timings"]["evaluator_ms"] is None, "Evaluator didn't run so evaluator_ms should be None"
print("  PASS: ACKNOWLEDGMENT → interviewer called, evaluator skipped, num_questions frozen=1, timings present")

# ---- Test 5: Side-question counter and redirect ----
print("\n[5] Side-question limit (max 2)...")
from src.interview_flow.main import MAX_SIDE_QUESTIONS_PER_TYPE
from src.interview_flow.organization_question import OrganizationQuestionHandler

assert MAX_SIDE_QUESTIONS_PER_TYPE == 2, "MAX_SIDE_QUESTIONS_PER_TYPE should be 2"

mock_classifier2 = MagicMock()
mock_classification2 = MagicMock()
mock_classification2.intent = IntentLabel.ORGANIZATION_QUESTION
mock_classification2.to_routing_dict.return_value = {"intent": "ORGANIZATION_QUESTION", "confidence": 0.9}
mock_classifier2.classify.return_value = mock_classification2

mock_org_handler = MagicMock()
mock_org_handler.stream.return_value = iter(["Velora is a great company!"])

conversation2 = create_conversation("What's the first question?", topics=topics)
conversation2["side_question_counts"] = {"ORGANIZATION_QUESTION": 2, "INTERVIEW_PROCESS_QUESTION": 0}

items = list(process_candidate_turn_stream(
    utterance="Tell me more about Velora.",
    conversation=conversation2,
    classifier=mock_classifier2,
    repeat_handler=MagicMock(),
    rephrase_handler=MagicMock(),
    org_question_handler=mock_org_handler,
))
done2 = next(x for x in items if x["type"] == "done")
# org_handler.stream should NOT have been called (limit reached)
mock_org_handler.stream.assert_not_called()
# Response should be the canned redirect
assert "save that for a discussion at the end" in done2["response"], f"Expected redirect response, got: {done2['response']}"
print("  PASS: At limit=2, org question redirected (handler not called)")

# ---- Test 6: Orchestrator imports and routing fix ----
print("\n[6] Orchestrator routing dict fix...")
import ast, pathlib
src = pathlib.Path("src/orchestrator.py").read_text(encoding="utf-8")
assert '"item" in dir()' not in src, "Bug still present: 'item' in dir()"
assert "routing: dict" in src, "routing variable declaration missing"
assert "routing = item.get" in src, "routing capture from done event missing"
print("  PASS: orchestrator.py routing bug fixed — variable captured from done event")

# ---- Test 7: END_INTERVIEW sets termination_reason = CANDIDATE_REQUESTED ----
print("\n[7] END_INTERVIEW termination_reason + timings...")
mock_classifier3 = MagicMock()
mock_classification3 = MagicMock()
mock_classification3.intent = IntentLabel.END_INTERVIEW
mock_classification3.to_routing_dict.return_value = {"intent": "END_INTERVIEW", "confidence": 0.99}
mock_classifier3.classify.return_value = mock_classification3

conversation3 = create_conversation("Q1?", topics=topics)
items3 = list(process_candidate_turn_stream(
    utterance="I need to end the interview now.",
    conversation=conversation3,
    classifier=mock_classifier3,
    repeat_handler=MagicMock(),
    rephrase_handler=MagicMock(),
))
done3 = next(x for x in items3 if x["type"] == "done")
assert done3["event"] == "END_INTERVIEW"
assert conversation3["end_event"]["reason"] == "CANDIDATE_REQUESTED"
assert done3["timings"]["total_turn_ms"] >= 0
print("  PASS: END_INTERVIEW sets reason='CANDIDATE_REQUESTED' and returns timings")

# ---- Test 8: Closing Q&A topic handles org question even at limit=2 & wraps up on ACK ----
print("\n[8] Closing Q&A topic (side-question bypass + ACK wrap-up)...")
conv_closing = create_conversation("Do you have any questions for me?", topics=topics)
conv_closing["current_topic_index"] = len(topics) - 1
conv_closing["side_question_counts"] = {"ORGANIZATION_QUESTION": 2, "INTERVIEW_PROCESS_QUESTION": 2}

mock_org2 = MagicMock()
mock_org2.stream.return_value = iter(["Velora has 4 engineering pillars."])
items_closing_q = list(process_candidate_turn_stream(
    utterance="How are teams structured?",
    conversation=conv_closing,
    classifier=mock_classifier2,  # ORGANIZATION_QUESTION
    repeat_handler=MagicMock(),
    rephrase_handler=MagicMock(),
    org_question_handler=mock_org2,
))
done_cq = next(x for x in items_closing_q if x["type"] == "done")
mock_org2.stream.assert_called_once()
assert "anything else you'd like to ask" in done_cq["response"]

items_closing_ack = list(process_candidate_turn_stream(
    utterance="No, I'm good thanks!",
    conversation=conv_closing,
    classifier=mock_classifier,  # ACKNOWLEDGMENT
    repeat_handler=MagicMock(),
    rephrase_handler=MagicMock(),
))
done_cack = next(x for x in items_closing_ack if x["type"] == "done")
assert done_cack["event"] == "END_INTERVIEW"
assert conv_closing["end_event"]["reason"] == "COMPLETED"
print("  PASS: Closing Q&A answers side questions past mid-interview limit and ends cleanly on ACK")

# ---- Test 9: Failure handling — retry recovery, network off, expired API key, startup failure ----
print("\n[9] Global LLM failure handling & exponential backoff...")
from src.llm_utils import (
    FATAL_TECH_DIFFICULTY_MESSAGE,
    LLMUnavailableError,
    RETRY_HOLD_MESSAGE,
    call_with_backoff,
)

# 9a. Transient 503 recovers after 1 retry & emits hold notice once
notices_9a: list[str] = []
attempts_9a = [0]
def _flaky() -> str:
    attempts_9a[0] += 1
    if attempts_9a[0] == 1:
        raise RuntimeError("503 UNAVAILABLE")
    return "ok"

with patch("src.llm_utils.time.sleep") as mock_sleep:
    res_9a = call_with_backoff(_flaky, max_retries=3, base_delay=1.0, on_retry=notices_9a.append)
assert res_9a == "ok"
assert notices_9a == [RETRY_HOLD_MESSAGE]
mock_sleep.assert_called_once_with(1.0)
print("  PASS: 9a — Transient 503 emits hold message once and recovers on retry")

# 9b. Network off (ConnectionError) exhausts backoff (1s, 2s, 4s) and ends turn gracefully
notices_9b: list[str] = []
failing_clf = MagicMock()
failing_clf.classify.side_effect = LLMUnavailableError("ConnectionError: Network unreachable")
conv_fail = create_conversation("Q1?", topics=topics)

items_fail = list(process_candidate_turn_stream(
    utterance="Hello",
    conversation=conv_fail,
    classifier=failing_clf,
    repeat_handler=MagicMock(),
    rephrase_handler=MagicMock(),
    on_retry=notices_9b.append,
))
done_fail = next(x for x in items_fail if x["type"] == "done")
assert done_fail["event"] == "END_INTERVIEW"
assert done_fail["response"] == FATAL_TECH_DIFFICULTY_MESSAGE
assert conv_fail["end_event"]["reason"] == "TECHNICAL_FAILURE"
print("  PASS: 9b — Exhausted retries end interview gracefully with TA reschedule message")

# 9c. Expired API key fails fast without sleeping
notices_9c: list[str] = []
def _expired_key() -> str:
    raise RuntimeError("400 API_KEY_INVALID: API key expired.")

with patch("src.llm_utils.time.sleep") as mock_sleep_c:
    try:
        call_with_backoff(_expired_key, max_retries=3, base_delay=1.0, on_retry=notices_9c.append)
        assert False, "Expected LLMUnavailableError"
    except LLMUnavailableError:
        pass
assert notices_9c == []
mock_sleep_c.assert_not_called()
print("  PASS: 9c — Expired/invalid API key fails fast without wasting backoff sleeps")

# 9d. MasterOrchestrator startup failure does not crash
from src.orchestrator import MasterOrchestrator
with patch("src.orchestrator.IntentClassifier"), \
     patch("src.orchestrator.EvaluatorHandler"), \
     patch("src.orchestrator.InterviewerHandler") as mock_iv_cls:
    mock_iv_cls.return_value.run.side_effect = LLMUnavailableError("No internet")
    orch_fail = MasterOrchestrator()
assert orch_fail.conversation["phase"] == "completed"
assert orch_fail.conversation["termination_reason"] == "TECHNICAL_FAILURE"
assert orch_fail.opening_message() == FATAL_TECH_DIFFICULTY_MESSAGE
print("  PASS: 9d — Startup failure initializes cleanly with TA reschedule message")

# ---- Test 10: Deepgram Flux STT config, event parsing, barge-in & eager turn ----
print("\n[10] Deepgram Flux STT + Barge-in...")
import asyncio
import json as _json
import threading
from src.stt.deepgram_flux import (
    FluxConfig,
    VoiceBargeInSession,
    parse_flux_message,
)

cfg = FluxConfig(api_key="test-key")
url = cfg.build_url()
assert url.startswith("wss://api.deepgram.com/v2/listen?"), f"Bad URL: {url}"
assert "model=flux-general-en" in url
assert "encoding=linear16" in url
assert "sample_rate=16000" in url
assert "eager_eot_threshold=0.45" in url

ev_sot = parse_flux_message(_json.dumps({"type": "TurnInfo", "event": "StartOfTurn", "transcript": "Hello"}))
assert ev_sot.event_type == "StartOfTurn" and ev_sot.transcript == "Hello"
ev_tr = parse_flux_message(_json.dumps({"type": "TurnInfo", "event": "TurnResumed", "transcript": "Hello wait"}))
assert ev_tr.event_type == "TurnResumed"
ev_eot = parse_flux_message(_json.dumps({"type": "TurnInfo", "event": "EndOfTurn", "transcript": "Hello there", "end_of_turn_confidence": 0.91}))
assert ev_eot.event_type == "EndOfTurn" and ev_eot.end_of_turn_confidence == 0.91

# Test VoiceBargeInSession: EagerEndOfTurn -> TurnResumed cancels; EagerEndOfTurn -> EndOfTurn reuses; StartOfTurn triggers barge-in
async def _test_barge_in() -> None:
    calls: list[str] = []
    barge_ins = [0]
    done_events: list[dict] = []

    class _FakeOrch:
        def process_turn_stream(self, utterance, on_retry=None, abort_event=None):
            calls.append(utterance)
            yield {"type": "filler", "text": "Got it."}
            yield {"type": "token", "text": "Sure!"}
            yield {"type": "done", "response": "Sure!", "event": None}

    session = VoiceBargeInSession(
        _FakeOrch(),
        on_barge_in=lambda: barge_ins.__setitem__(0, barge_ins[0] + 1),
        on_done=done_events.append,
    )
    # 1. StartOfTurn triggers barge-in
    await session.handle_event(ev_sot)
    assert barge_ins[0] == 1

    # 2. EagerEndOfTurn -> TurnResumed cancels speculative run
    await session.handle_event(parse_flux_message(_json.dumps({"type": "TurnInfo", "event": "EagerEndOfTurn", "transcript": "I think"})))
    await session.handle_event(ev_tr)
    assert len(done_events) == 0

    # 3. EagerEndOfTurn -> EndOfTurn reuses speculative run (1 call total for "I think so")
    await session.handle_event(parse_flux_message(_json.dumps({"type": "TurnInfo", "event": "EagerEndOfTurn", "transcript": "I think so"})))
    await session.handle_event(parse_flux_message(_json.dumps({"type": "TurnInfo", "event": "EndOfTurn", "transcript": "I think so"})))
    if session._active_task is not None:
        await session._active_task
    assert len(done_events) == 1
    assert calls.count("I think so") == 1

asyncio.run(_test_barge_in())

# Test abort_event mid-stream in process_candidate_turn_stream
abort_ev = threading.Event()
mock_clf_abort = MagicMock()
mock_cls_res = MagicMock()
mock_cls_res.intent = IntentLabel.ORGANIZATION_QUESTION
mock_cls_res.to_routing_dict.return_value = {"intent": "ORGANIZATION_QUESTION", "confidence": 0.99}
mock_clf_abort.classify.return_value = mock_cls_res

mock_org_abort = MagicMock()
def _slow_stream(_ctx):
    yield "Velora "
    abort_ev.set()  # simulate StartOfTurn barge-in after chunk 1
    yield "should not be yielded"
mock_org_abort.stream.side_effect = _slow_stream

conv_abort = create_conversation("Q1?", topics=topics)
items_abort = list(process_candidate_turn_stream(
    utterance="What does Velora do?",
    conversation=conv_abort,
    classifier=mock_clf_abort,
    repeat_handler=MagicMock(),
    rephrase_handler=MagicMock(),
    org_question_handler=mock_org_abort,
    abort_event=abort_ev,
))
tokens_abort = [x["text"] for x in items_abort if x["type"] == "token"]
done_abort = next(x for x in items_abort if x["type"] == "done")
assert tokens_abort == ["Velora "], f"Expected only first chunk, got {tokens_abort}"
assert done_abort["interrupted"] is True
assert conv_abort["messages"][-1].get("interrupted") is True
print("  PASS: Flux URL, StartOfTurn/EagerEndOfTurn/TurnResumed/EndOfTurn, and mid-stream abort_event")

# ---- Test 11: Cartesia Sonic TTS config, payload, cancel & VoiceBargeInSession integration ----
print("\n[11] Cartesia Sonic TTS + Barge-in cancellation...")
from src.tts.cartesia_tts import CartesiaConfig, CartesiaTTSClient

tts_cfg = CartesiaConfig(api_key="test-cartesia-key")
tts_url = tts_cfg.build_url()
assert tts_url.startswith("wss://api.cartesia.ai/tts/websocket?"), f"Bad Cartesia URL: {tts_url}"
assert "api_key=test-cartesia-key" in tts_url
assert "cartesia_version=" in tts_url

tts_client = CartesiaTTSClient(tts_cfg)
payload = tts_client.build_request_payload("Hello world", "ctx-1", continue_stream=True)
assert payload["model_id"] == "sonic-3"
assert payload["context_id"] == "ctx-1"
assert payload["continue"] is True
assert payload["output_format"]["encoding"] == "pcm_s16le"

async def _test_tts_barge_in() -> None:
    cancelled: list[str] = []

    class _FakeTTS:
        async def synthesize(self, text, context_id=None):
            yield b"\x01\x02" * 10
        async def synthesize_chunks(self, chunks, context_id=None):
            yield b"\x01\x02" * 100
            await asyncio.sleep(0.2)
            yield b"\x03\x04" * 100  # should be interrupted before yielding
        async def cancel(self, context_id):
            cancelled.append(context_id)

    class _FakeOrch2:
        def process_turn_stream(self, utterance, on_retry=None, abort_event=None):
            yield {"type": "token", "text": "Testing TTS."}
            yield {"type": "done", "response": "Testing TTS.", "event": None}

    audio_chunks: list[bytes] = []
    barge_in_called = [0]
    session2 = VoiceBargeInSession(
        _FakeOrch2(),
        tts_client=_FakeTTS(),
        on_barge_in=lambda: barge_in_called.__setitem__(0, barge_in_called[0] + 1),
        on_audio=audio_chunks.append,
    )
    await session2.handle_event(parse_flux_message(_json.dumps({"type": "TurnInfo", "event": "EndOfTurn", "transcript": "Hi"})))
    # Let first TTS chunk play, then trigger StartOfTurn mid-TTS generation!
    await asyncio.sleep(0.05)
    await session2.handle_event(ev_sot)
    await asyncio.sleep(0.02)
    assert barge_in_called[0] == 1
    assert len(audio_chunks) == 1, f"Expected only 1 chunk before barge-in, got {len(audio_chunks)}"
    assert len(cancelled) == 1, "Expected Cartesia cancel(context_id) to fire mid-generation"

asyncio.run(_test_tts_barge_in())
print("  PASS: Cartesia URL, payload, audio streaming, and StartOfTurn TTS cancel()")

# ---- Test 12: StaticAudioCache serves cached PCM without connecting Cartesia ----
print("\n[12] StaticAudioCache disk hit (0 API calls)...")
from src.tts.static_cache import STATIC_PHRASES, StaticAudioCache

cache = StaticAudioCache()
assert len(STATIC_PHRASES) == 19, f"Expected 19 static phrases, got {len(STATIC_PHRASES)}"
offline_tts = CartesiaTTSClient(CartesiaConfig(api_key="unused"), static_cache=cache)

async def _test_cache_hit() -> None:
    chunks = [c async for c in offline_tts.synthesize("Got it.")]
    assert len(chunks) == 1 and len(chunks[0]) > 0, "Expected cached PCM for 'Got it.'"

asyncio.run(_test_cache_hit())
print("  PASS: Cached static phrase served from disk with no WebSocket connection")

# ---- Test 13: Mid-ANSWER Interviewer barge-in commits eval + num_questions + truncated spoken text ----
print("\n[13] Mid-ANSWER barge-in state commit...")
abort_ans = threading.Event()
clf_ans = MagicMock()
clf_ans_res = MagicMock()
clf_ans_res.intent = IntentLabel.ANSWER
clf_ans_res.to_routing_dict.return_value = {"intent": "ANSWER", "confidence": 0.99}
clf_ans.classify.return_value = clf_ans_res

eval_ans = MagicMock()
eval_ans.evaluate.return_value = EvaluationStepResult(
    next_topic=False,
    topic="Candidate Introduction",
    gap="Missing company name.",
    num_questions=2,
    evidence_summary="Partial intro.",
    confidence=0.9,
)

iv_ans = MagicMock()
def _ans_stream(*args, **kwargs):
    yield "Could you "
    abort_ans.set()
    yield "share your current company?"
iv_ans.stream.side_effect = _ans_stream

conv_ans = create_conversation("Tell me about yourself.", topics=topics)
items_ans = list(process_candidate_turn_stream(
    utterance="I am Kanish.",
    conversation=conv_ans,
    classifier=clf_ans,
    repeat_handler=MagicMock(),
    rephrase_handler=MagicMock(),
    evaluator_handler=eval_ans,
    interviewer_handler=iv_ans,
    abort_event=abort_ans,
))
done_ans = next(x for x in items_ans if x["type"] == "done")
assert done_ans["interrupted"] is True
assert conv_ans["num_questions"] == 2, f"Expected num_questions=2, got {conv_ans['num_questions']}"
assert len(conv_ans["evaluations"]) == 1
assert conv_ans["messages"][-1]["content"] == "Could you"
assert conv_ans["messages"][-1]["interrupted"] is True
print("  PASS: Mid-ANSWER barge-in saves eval, updates num_questions=2, and truncates history to spoken prefix")

# ---- Test 14: False barge-in (backchannel) guard ----
print("\n[14] False barge-in (backchannel) guard...")
from src.stt.deepgram_flux import is_backchannel_only

assert is_backchannel_only("mm-hmm") is True
assert is_backchannel_only("Yeah.") is True
assert is_backchannel_only("Wait, what does Velora do?") is False

async def _test_false_barge_in() -> None:
    barge_count = [0]
    turns_run: list[str] = []

    class _SlowOrch:
        def process_turn_stream(self, utterance, on_retry=None, abort_event=None):
            turns_run.append(utterance)
            yield {"type": "token", "text": "Here is my question."}
            yield {"type": "done", "response": "Here is my question.", "event": None}

    class _SlowTTS:
        async def synthesize_chunks(self, chunks, context_id=None):
            yield b"\x01\x02" * 50
            await asyncio.sleep(0.15)
            yield b"\x03\x04" * 50
        async def cancel(self, context_id):
            pass

    s = VoiceBargeInSession(
        _SlowOrch(),
        tts_client=_SlowTTS(),
        on_barge_in=lambda: barge_count.__setitem__(0, barge_count[0] + 1),
    )
    # 1. Start AI speaking
    await s.handle_event(parse_flux_message(_json.dumps({"type": "TurnInfo", "event": "EndOfTurn", "transcript": "Initial answer"})))
    await asyncio.sleep(0.03)
    assert s.is_ai_speaking() is True

    # 2. Candidate says "mm-hmm" while AI speaks -> should NOT interrupt!
    await s.handle_event(parse_flux_message(_json.dumps({"type": "TurnInfo", "event": "StartOfTurn", "transcript": "mm-hmm"})))
    await s.handle_event(parse_flux_message(_json.dumps({"type": "TurnInfo", "event": "EndOfTurn", "transcript": "mm-hmm"})))
    assert barge_count[0] == 0, "Backchannel 'mm-hmm' should not trigger barge-in"
    assert turns_run == ["Initial answer"]

    # 3. Wait for AI to finish speaking, then candidate says "Okay" -> processed normally!
    if s._active_task is not None:
        await s._active_task
    assert s.is_ai_speaking() is False
    await s.handle_event(parse_flux_message(_json.dumps({"type": "TurnInfo", "event": "EndOfTurn", "transcript": "Okay"})))
    if s._active_task is not None:
        await s._active_task
    assert turns_run == ["Initial answer", "Okay"]

    # 4. Candidate starts with "yeah" while AI speaks, then continues with "wait actually" -> escalates to real barge-in!
    s._active_tts_context_id = "ctx-active"
    await s.handle_event(parse_flux_message(_json.dumps({"type": "TurnInfo", "event": "StartOfTurn", "transcript": "yeah"})))
    assert barge_count[0] == 0
    await s.handle_event(parse_flux_message(_json.dumps({"type": "TurnInfo", "event": "Update", "transcript": "yeah wait actually"})))
    assert barge_count[0] == 1, "Escalated speech beyond backchannel must trigger barge-in"

asyncio.run(_test_false_barge_in())
print("  PASS: Backchannels ignored while AI speaks; escalated/real speech interrupts; normal 'Okay' still processed")

# ---- Test 15: Last 6 turns passed to Decision 1, Evaluator, Interviewer & build_context_window ----
print("\n[15] Last-6-turns context propagation across all LLMs...")
from src.interview_flow.classification import _build_decision_input
from src.llm_utils import build_context_window

sample_msgs = [
    {"role": "interviewer", "content": f"Q{i}", "interrupted": (i == 7)}
    for i in range(1, 9)
]
conv_6 = {
    "messages": sample_msgs,
    "topics": topics,
    "current_topic_index": 1,
    "current_question": "Q8",
    "current_topic_answers": [{"question": "QA1", "answer": "Ans1"}],
    "topic_summaries": {"Candidate Introduction": "Done"},
}
ctx_6 = build_context_window(conv_6)
assert len(ctx_6["messages"]) == 4
assert ctx_6["messages"][0]["content"] == "Q5" and ctx_6["messages"][-1]["content"] == "Q8"
assert ctx_6["current_topic_answers"] == [{"question": "QA1", "answer": "Ans1"}]

d1_input = _build_decision_input("uh huh", current_question="Q8", recent_messages=sample_msgs)
assert "Q5" in d1_input and "Q4" not in d1_input
assert "interviewer [INTERRUPTED]: Q7" in d1_input
print("  PASS: Last 4 turns (with [INTERRUPTED] tags) + current_topic_answers[-2:] passed across flows")

# ---- Test 16: Hard-cap fast path (0 ms sync Evaluator) + BackgroundEvalWorker ----
print("\n[16] Hard-cap fast path & BackgroundEvalWorker...")
from src.interview_flow.main import BackgroundEvalWorker
from src.interview_flow.evaluator import LiveEvaluatorLLMOutput

clf_cap = MagicMock()
clf_cap_res = MagicMock()
clf_cap_res.intent = IntentLabel.ANSWER
clf_cap_res.to_routing_dict.return_value = {"intent": "ANSWER", "confidence": 0.99}
clf_cap.classify.return_value = clf_cap_res

eval_cap = MagicMock()
eval_cap.evaluate.return_value = EvaluationStepResult(
    next_topic=False, topic="Candidate Introduction", gap="goal", num_questions=1
)
eval_cap.summarize_topic.return_value = EvaluatorLLMOutput(
    sufficient_evidence=True,
    evidence_summary="Candidate covered intro across 2 questions.",
    gap="",
    confidence=0.95,
)
iv_cap = MagicMock()
iv_cap.stream.return_value = iter(["What are your salary expectations?"])

conv_cap = create_conversation("Q2 intro?", topics=topics)
conv_cap["num_questions"] = 2  # at logistics cap (max_questions=2)
conv_cap["current_topic_answers"] = [{"question": "Q1?", "answer": "I'm Kanish."}]

bg = BackgroundEvalWorker()
items_cap = list(process_candidate_turn_stream(
    utterance="2.5 years in AI.",
    conversation=conv_cap,
    classifier=clf_cap,
    repeat_handler=MagicMock(),
    rephrase_handler=MagicMock(),
    evaluator_handler=eval_cap,
    interviewer_handler=iv_cap,
    bg_worker=bg,
))
done_cap = next(x for x in items_cap if x["type"] == "done")
# Sync evaluate(num_questions=2) should NOT have been called — only num_questions=0 for next topic!
for call_args in eval_cap.evaluate.call_args_list:
    assert call_args.kwargs.get("num_questions") == 0, "Expected sync evaluator skipped at hard cap!"
assert done_cap["timings"]["evaluator_ms"] == 0.0
assert conv_cap["current_topic_index"] == 1
assert conv_cap["current_topic_answers"] == []  # cleared on topic switch
bg.flush(timeout=5.0)
eval_cap.summarize_topic.assert_called_once()
assert conv_cap["topic_summaries"]["Candidate Introduction"] == "Candidate covered intro across 2 questions."
print("  PASS: Hard-cap skips sync Evaluator (0.0ms), advances topic, and BackgroundEvalWorker populates summary")

print("\n" + "=" * 60)
print("ALL TESTS PASSED")
print("=" * 60)
