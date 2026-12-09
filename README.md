# Voice Candidate Screening & Interview Agent

An AI-powered real-time voice screening and technical interview engine built with **Google Gemini** (`gemini-decision-1`, `gemini-3.5-flash-lite`, `gemini-3.5-flash`), **Deepgram Flux** (`/v2/listen`, `flux-general-en`), and **Cartesia Sonic** (`sonic-3` WebSocket TTS).

---

## Key Capabilities

- **Unified Interview Pipeline:** Seamless progression from 4 logistics topics (`Candidate Introduction`, `Salary Expectations`, `Location and Relocation`, `Relocation Assistance`) → resume/JD-tailored technical topics → `Candidate Questions` closing Q&A.
- **16-Intent Decision Routing:** Classifies every candidate utterance *before* evaluation (`ANSWER`, `ACKNOWLEDGMENT`, `REPEAT_QUESTION`, `REPHRASE_QUESTION`, `CLARIFY_QUESTION`, `ORGANIZATION_QUESTION`, `INTERVIEW_PROCESS_QUESTION`, `REQUEST_MORE_TIME`, `PAUSE_OR_RESUME`, `LANGUAGE_OR_SPEECH_PREFERENCE`, `AUDIO_OR_TECHNICAL_ISSUE`, `REQUEST_HINT_OR_ANSWER`, `OFF_TOPIC`, `UNSAFE_OR_ABUSIVE`, `UNCLEAR`, `END_INTERVIEW`).
- **Real-Time Voice & Native Barge-In:**
  - Deepgram Flux `StartOfTurn`, `EagerEndOfTurn`, `TurnResumed`, and `EndOfTurn` turn detection.
  - Backchannel guard (`"mm-hmm"`, `"yeah"`, `"okay"`) prevents false cutoffs while allowing `0 ms` interruption on real speech.
  - Mid-stream interruption cancels Cartesia TTS (`context_id` cancel), drains speaker buffers, preserves Evaluator state, and truncates conversation history to only the spoken prefix (`interrupted: true`).
- **Low-Latency Optimizations:**
  - `thinking_level="MINIMAL"` on `gemini-3.5-flash-lite` handlers.
  - Background `TopicPrefetcher` pre-generates Q1 of Topic $N+1$ (`0 ms` TTFT on topic switches).
  - Hard-cap fast path (`num_questions >= max_questions`) skips synchronous Evaluator and runs `BackgroundEvalWorker` for async topic summaries.
  - `StaticAudioCache` (`assets/static_audio/`) serves 19 fillers and deterministic responses directly from disk (`0 ms`, `0` Cartesia credits).
- **Resilient Failure Handling:** Exponential backoff with a live hold message (`"I'm facing a brief technical issue — could you please give me just a moment?"`), fail-fast on invalid/expired API keys, and graceful `TECHNICAL_FAILURE` wrap-up.

---

## System Architecture

```mermaid
flowchart TD
    Mic["Microphone (16kHz PCM16)"] --> Flux["Deepgram Flux STT (/v2/listen, flux-general-en)"]
    Flux -->|"StartOfTurn (non-backchannel)"| BargeIn["Cancel Cartesia TTS + Drain Speaker + Set abort_event"]
    Flux -->|"EagerEndOfTurn / EndOfTurn"| D1["Decision 1 (gemini-decision-1) + messages[-4:]"]

    D1 -->|"ANSWER"| Filler["Play Cached Filler (0ms, StaticAudioCache)"]
    D1 -->|"Non-ANSWER (15 Intents)"| Handlers["Support / Side Handlers (messages[-4:] + topic_answers[-2:])"]

    Filler --> CapCheck{"num_questions >= max_questions?"}
    CapCheck -->|"Yes (Hard Cap)"| FastPath["Skip Sync Eval (0ms) + BackgroundEvalWorker"]
    CapCheck -->|"No"| Eval["Slim Evaluator (sufficient_evidence, gap <=12w)"]

    Eval -->|"sufficient=true"| Advance["Advance Topic + Async Topic Summary"]
    FastPath --> Advance
    Advance --> Prefetch{"Prefetched Q1 Ready?"}
    Prefetch -->|"Yes"| EmitQ1["Emit Cached Q1 (0ms)"]
    Prefetch -->|"No"| IV["Interviewer LLM (Streaming)"]

    Eval -->|"sufficient=false"| IV

    IV --> Cartesia["Cartesia Sonic TTS (sonic-3 WS, 24kHz PCM16)"]
    Handlers --> Cartesia
    EmitQ1 --> Cartesia
    Cartesia --> Speaker["Interruptible Speaker Output"]
```

---

## Project Structure

```text
├── assets/
│   └── static_audio/           # Pre-synthesized .pcm/.wav fillers & canned responses + manifest.json
├── prompt/                     # System prompts for Decision 1, Evaluator, Interviewer & handlers
│   ├── decision1_prompt.json
│   ├── evaluator_prompt.txt
│   ├── interviewer_prompt.txt
│   ├── topic_generator_prompt.txt
│   └── ...
├── src/
│   ├── llm_utils.py            # Gemini client builder, MINIMAL thinking, backoff, context window
│   ├── orchestrator.py         # MasterOrchestrator + interactive text CLI
│   ├── voice_cli.py            # Full live voice loop (Mic -> Flux -> Orchestrator -> Cartesia -> Speaker)
│   ├── interview_flow/
│   │   ├── classification.py   # Decision 1 (16-intent classifier)
│   │   ├── evaluator.py        # Slim live Evaluator + async topic summary
│   │   ├── interviewer.py      # Streaming Interviewer LLM
│   │   ├── topic_generator.py  # Resume + JD topic generator
│   │   ├── main.py             # Core turn pipeline, TopicPrefetcher, BackgroundEvalWorker
│   │   └── ...                 # Support, side-question, and deterministic handlers
│   ├── stt/
│   │   └── deepgram_flux.py    # Deepgram Flux v2 WebSocket client & VoiceBargeInSession
│   └── tts/
│       ├── cartesia_tts.py     # Cartesia Sonic v3 WebSocket client with cancel()
│       └── static_cache.py     # Disk-backed PCM/WAV cache
├── candidate_topics.json       # Sample generated technical topics
├── verify_all.py               # Automated verification suite (16 tests)
├── requirements.txt
└── .env.example
```

---

## Quickstart

### 1. Setup Environment
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Fill in your Gemini, Deepgram, and Cartesia API keys in .env
```

### 2. Run Automated Verification Suite
```powershell
.\venv\Scripts\python.exe verify_all.py
```

### 3. Run Interactive Text Interview CLI
```powershell
.\venv\Scripts\python.exe -m src.orchestrator
```

### 4. Run Full End-to-End Voice Interview (Mic + Speaker)
```powershell
.\venv\Scripts\python.exe -m src.voice_cli
```

### 5. (Optional) Generate Topics from Resume & JD
```powershell
.\venv\Scripts\python.exe -m src.interview_flow.topic_generator
```
