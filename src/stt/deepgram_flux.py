"""Deepgram Flux STT (/v2/listen, flux-general-en) with native turn-taking and barge-in."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlencode

import websockets
from dotenv import load_dotenv

from src.llm_utils import (
    FATAL_TECH_DIFFICULTY_MESSAGE,
    LLMUnavailableError,
    acall_with_backoff,
)

load_dotenv()

DEEPGRAM_FLUX_WS_BASE = "wss://api.deepgram.com/v2/listen"

BACKCHANNEL_PHRASES: frozenset[str] = frozenset({
    "yeah", "yes", "yep", "yup", "ok", "okay", "right", "sure",
    "uh-huh", "uh huh", "mm-hmm", "mm hmm", "mhm", "hmm", "hm",
    "got it", "i see", "makes sense", "alright",
})


def is_backchannel_only(transcript: str) -> bool:
    """Return True if `transcript` is purely a short listener backchannel (e.g. 'mm-hmm', 'yeah')."""
    cleaned = " ".join(transcript.lower().strip(".,!? ").split())
    return bool(cleaned) and cleaned in BACKCHANNEL_PHRASES


@dataclass(slots=True)
class FluxConfig:
    """Configuration for Deepgram Flux English-only STT (/v2/listen)."""

    model: str = "flux-general-en"
    encoding: str = "linear16"
    sample_rate: int = 16000
    eot_threshold: float = 0.7
    eager_eot_threshold: float | None = 0.45
    eot_timeout_ms: int = 5000
    api_key: str | None = None

    def resolve_api_key(self) -> str:
        key = self.api_key or os.getenv("DEEPGRAM_API_KEY", "").strip()
        if not key:
            raise LLMUnavailableError("API_KEY_INVALID: DEEPGRAM_API_KEY is missing or empty.")
        return key

    def build_url(self) -> str:
        params: dict[str, Any] = {
            "model": self.model,
            "encoding": self.encoding,
            "sample_rate": self.sample_rate,
            "eot_threshold": self.eot_threshold,
            "eot_timeout_ms": self.eot_timeout_ms,
        }
        if self.eager_eot_threshold is not None:
            params["eager_eot_threshold"] = self.eager_eot_threshold
        return f"{DEEPGRAM_FLUX_WS_BASE}?{urlencode(params)}"


@dataclass(slots=True)
class FluxTurnEvent:
    """Normalized Deepgram Flux WebSocket event."""

    event_type: str
    transcript: str = ""
    turn_index: int | None = None
    end_of_turn_confidence: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


def parse_flux_message(raw_msg: str | bytes) -> FluxTurnEvent:
    """Parse a JSON frame from Deepgram `/v2/listen` into a `FluxTurnEvent`."""
    if isinstance(raw_msg, bytes):
        raw_msg = raw_msg.decode("utf-8", errors="replace")
    data: dict[str, Any] = json.loads(raw_msg)
    msg_type = data.get("type", "")

    if msg_type == "TurnInfo":
        return FluxTurnEvent(
            event_type=data.get("event", "Update"),
            transcript=data.get("transcript", "") or "",
            turn_index=data.get("turn_index"),
            end_of_turn_confidence=data.get("end_of_turn_confidence"),
            raw=data,
        )

    return FluxTurnEvent(
        event_type=msg_type or "Unknown",
        transcript=data.get("transcript", "") or "",
        turn_index=data.get("turn_index"),
        raw=data,
    )


def _is_ws_auth_error(exc: Exception) -> bool:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (400, 401, 403, 404):
        return True
    msg = str(exc).upper()
    return any(code in msg for code in ("401", "403", "INVALID", "UNAUTHORIZED", "FORBIDDEN"))


class DeepgramFluxClient:
    """Async WebSocket client for Deepgram Flux (`flux-general-en`) turn-taking STT."""

    def __init__(self, config: FluxConfig | None = None) -> None:
        self.config = config or FluxConfig()
        self._ws: Any = None

    async def connect(
        self,
        *,
        max_retries: int = 3,
        base_delay: float = 1.0,
        on_retry: Callable[[str], None] | None = None,
    ) -> None:
        """Open the `/v2/listen` WebSocket with exponential backoff (fail-fast on auth errors)."""
        api_key = self.config.resolve_api_key()
        url = self.config.build_url()
        headers = {"Authorization": f"Token {api_key}"}

        async def _open() -> Any:
            try:
                return await websockets.connect(
                    url,
                    additional_headers=headers,
                    ping_interval=10,
                    ping_timeout=10,
                )
            except Exception as exc:
                if _is_ws_auth_error(exc):
                    raise LLMUnavailableError(f"API_KEY_INVALID: Deepgram auth failed: {exc}") from exc
                raise

        self._ws = await acall_with_backoff(
            _open,
            max_retries=max_retries,
            base_delay=base_delay,
            on_retry=on_retry,
        )

    async def send_audio(self, pcm_bytes: bytes) -> None:
        """Stream raw PCM audio bytes to Deepgram Flux."""
        if self._ws is None:
            raise RuntimeError("DeepgramFluxClient is not connected.")
        await self._ws.send(pcm_bytes)

    async def force_end_turn(self) -> None:
        """Manually force an EndOfTurn event over the Flux WebSocket."""
        if self._ws is None:
            raise RuntimeError("DeepgramFluxClient is not connected.")
        await self._ws.send(json.dumps({"type": "ForceEndTurn"}))

    async def close(self) -> None:
        """Close the WebSocket cleanly."""
        if self._ws is not None:
            try:
                await self._ws.send(json.dumps({"type": "CloseStream"}))
            except Exception:
                pass
            await self._ws.close()
            self._ws = None

    async def events(self) -> AsyncIterator[FluxTurnEvent]:
        """Yield parsed `FluxTurnEvent` messages until the stream closes."""
        if self._ws is None:
            raise RuntimeError("DeepgramFluxClient is not connected.")
        try:
            async for message in self._ws:
                yield parse_flux_message(message)
        except websockets.ConnectionClosed:
            return


class VoiceBargeInSession:
    """Connects Deepgram Flux turn events (`StartOfTurn`, `EagerEndOfTurn`, `TurnResumed`, `EndOfTurn`)
    to `MasterOrchestrator` with immediate barge-in cancellation.
    """

    def __init__(
        self,
        orchestrator: Any,
        *,
        tts_client: Any = None,
        on_barge_in: Callable[[], Awaitable[None] | None] | None = None,
        on_filler: Callable[[str], Awaitable[None] | None] | None = None,
        on_token: Callable[[str], Awaitable[None] | None] | None = None,
        on_audio: Callable[[bytes], Awaitable[None] | None] | None = None,
        on_done: Callable[[dict[str, Any]], Awaitable[None] | None] | None = None,
        on_retry: Callable[[str], None] | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.tts_client = tts_client
        self.on_barge_in = on_barge_in
        self.on_filler = on_filler
        self.on_token = on_token
        self.on_audio = on_audio
        self.on_done = on_done
        self.on_retry = on_retry

        self._active_abort: threading.Event | None = None
        self._active_tts_context_id: str | None = None
        self._active_task: asyncio.Task[Any] | None = None
        self._pending_barge_in: bool = False
        self._speculative_transcript: str | None = None
        self._speculative_abort: threading.Event | None = None
        self._speculative_task: asyncio.Task[list[dict[str, Any]]] | None = None

    def is_ai_speaking(self) -> bool:
        """Return True if an AI turn or Cartesia TTS stream is currently active."""
        return (
            (self._active_task is not None and not self._active_task.done())
            or self._active_tts_context_id is not None
        )

    async def _maybe_await(self, cb: Any, *args: Any) -> None:
        if cb is None:
            return
        res = cb(*args)
        if asyncio.iscoroutine(res):
            await res

    def _run_turn_sync(self, transcript: str, abort_event: threading.Event) -> list[dict[str, Any]]:
        """Collect/stream turn events synchronously in a worker thread."""
        return list(
            self.orchestrator.process_turn_stream(
                transcript,
                on_retry=self.on_retry,
                abort_event=abort_event,
            )
        )

    async def cancel_active_output(self) -> None:
        """Interrupt any active AI response, Cartesia TTS context, or speculative draft immediately."""
        if self._active_abort is not None:
            self._active_abort.set()
        if self.tts_client is not None and self._active_tts_context_id is not None:
            await self.tts_client.cancel(self._active_tts_context_id)
            self._active_tts_context_id = None
        if self._active_task is not None and not self._active_task.done():
            self._active_task.cancel()
        self._active_task = None
        if self._speculative_abort is not None:
            self._speculative_abort.set()
        if self._speculative_task is not None and not self._speculative_task.done():
            self._speculative_task.cancel()
        self._speculative_transcript = None
        self._speculative_task = None
        self._speculative_abort = None

    async def handle_event(self, event: FluxTurnEvent) -> None:
        """Process one `FluxTurnEvent` and drive barge-in / speculative / final turns."""
        etype = event.event_type

        if etype == "StartOfTurn":
            if self.is_ai_speaking() and is_backchannel_only(event.transcript):
                # Hold off on barge-in for short backchannels ('mm-hmm', 'yeah') until more words arrive.
                self._pending_barge_in = True
                return
            self._pending_barge_in = False
            await self.cancel_active_output()
            await self._maybe_await(self.on_barge_in)

        elif etype == "Update":
            if self._pending_barge_in and self.is_ai_speaking() and not is_backchannel_only(event.transcript):
                # Candidate kept speaking beyond a backchannel -> trigger real barge-in immediately.
                self._pending_barge_in = False
                await self.cancel_active_output()
                await self._maybe_await(self.on_barge_in)

        elif etype == "EagerEndOfTurn":
            transcript = event.transcript.strip()
            if not transcript:
                return
            # Speculatively start running the turn before final EndOfTurn arrives.
            await self.cancel_active_output()
            spec_abort = threading.Event()
            self._speculative_abort = spec_abort
            self._speculative_transcript = transcript
            self._speculative_task = asyncio.create_task(
                asyncio.to_thread(self._run_turn_sync, transcript, spec_abort)
            )

        elif etype == "TurnResumed":
            # Candidate kept speaking -> discard speculative response.
            if self._speculative_abort is not None:
                self._speculative_abort.set()
            if self._speculative_task is not None and not self._speculative_task.done():
                self._speculative_task.cancel()
            self._speculative_transcript = None
            self._speculative_task = None
            self._speculative_abort = None

        elif etype == "EndOfTurn":
            transcript = event.transcript.strip()
            if not transcript:
                return

            if self._pending_barge_in and self.is_ai_speaking() and is_backchannel_only(transcript):
                # False barge-in (pure backchannel while AI is speaking) -> ignore so AI finishes cleanly.
                self._pending_barge_in = False
                return
            self._pending_barge_in = False

            spec_task = None
            spec_abort = None
            if (
                self._speculative_task is not None
                and self._speculative_transcript == transcript
            ):
                spec_task = self._speculative_task
                spec_abort = self._speculative_abort or threading.Event()
                self._speculative_task = None
                self._speculative_transcript = None
                self._speculative_abort = None
            else:
                await self.cancel_active_output()

            abort_ev = spec_abort or threading.Event()
            self._active_abort = abort_ev
            self._active_task = asyncio.create_task(
                self._deliver_end_of_turn(transcript, abort_ev, spec_task=spec_task)
            )

        elif etype == "Error":
            await self._maybe_await(self.on_token, FATAL_TECH_DIFFICULTY_MESSAGE)
            await self._maybe_await(
                self.on_done,
                {
                    "type": "done",
                    "phase": "completed",
                    "response": FATAL_TECH_DIFFICULTY_MESSAGE,
                    "event": "END_INTERVIEW",
                    "termination_reason": "TECHNICAL_FAILURE",
                },
            )

    async def _deliver_end_of_turn(
        self,
        transcript: str,
        abort_ev: threading.Event,
        *,
        spec_task: asyncio.Task[list[dict[str, Any]]] | None = None,
    ) -> None:
        """Run or await the turn, stream Cartesia TTS, and stay cancellable on StartOfTurn."""
        try:
            if spec_task is not None:
                items = await spec_task
            else:
                items = await asyncio.to_thread(self._run_turn_sync, transcript, abort_ev)

            if abort_ev.is_set():
                return

            text_to_speak: list[str] = []
            for item in items:
                if abort_ev.is_set():
                    break
                itype = item.get("type")
                if itype == "filler":
                    await self._maybe_await(self.on_filler, item["text"])
                    if self.tts_client is not None and not abort_ev.is_set():
                        async for pcm in self.tts_client.synthesize(item["text"]):
                            if abort_ev.is_set():
                                break
                            await self._maybe_await(self.on_audio, pcm)
                elif itype == "token":
                    text_to_speak.append(item["text"])
                    await self._maybe_await(self.on_token, item["text"])
                elif itype == "done":
                    if self.tts_client is not None and text_to_speak and not abort_ev.is_set():
                        ctx_id = str(uuid.uuid4())
                        self._active_tts_context_id = ctx_id
                        try:
                            async for pcm in self.tts_client.synthesize_chunks(text_to_speak, context_id=ctx_id):
                                if abort_ev.is_set():
                                    break
                                await self._maybe_await(self.on_audio, pcm)
                        finally:
                            if self._active_tts_context_id == ctx_id:
                                self._active_tts_context_id = None
                    await self._maybe_await(self.on_done, item)
        except asyncio.CancelledError:
            if self.tts_client is not None and self._active_tts_context_id is not None:
                await self.tts_client.cancel(self._active_tts_context_id)
                self._active_tts_context_id = None
            return
