"""End-to-end local voice interview CLI: Mic -> Deepgram Flux STT -> Orchestrator -> Cartesia TTS -> Speaker.

Run with:
    .\\venv\\Scripts\\python.exe -m src.voice_cli
"""

from __future__ import annotations

import asyncio
import collections
import sys
import threading
from typing import Any

import sounddevice as sd

from src.llm_utils import FATAL_TECH_DIFFICULTY_MESSAGE, LLMUnavailableError
from src.orchestrator import MasterOrchestrator
from src.stt.deepgram_flux import DeepgramFluxClient, FluxConfig, VoiceBargeInSession
from src.tts.cartesia_tts import CartesiaConfig, CartesiaTTSClient


class InterruptibleAudioPlayer:
    """Thread-safe 24kHz PCM16 speaker player with instant barge-in buffer clear."""

    def __init__(self, sample_rate: int = 24000) -> None:
        self.sample_rate = sample_rate
        self._buf = bytearray()
        self._lock = threading.Lock()
        self._stream = sd.RawOutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            callback=self._callback,
            blocksize=1024,
        )

    def _callback(self, outdata: Any, frames: int, time_info: Any, status: Any) -> None:
        needed = frames * 2  # int16 = 2 bytes per sample
        with self._lock:
            if len(self._buf) >= needed:
                outdata[:] = self._buf[:needed]
                del self._buf[:needed]
            elif len(self._buf) > 0:
                have = len(self._buf)
                outdata[:have] = self._buf[:]
                outdata[have:] = b"\x00" * (needed - have)
                self._buf.clear()
            else:
                outdata[:] = b"\x00" * needed

    def start(self) -> None:
        self._stream.start()

    def enqueue(self, pcm_bytes: bytes) -> None:
        with self._lock:
            self._buf.extend(pcm_bytes)

    def clear(self) -> None:
        """Immediately silence and drop unplayed audio on barge-in."""
        with self._lock:
            self._buf.clear()

    async def wait_until_drained(self, timeout: float = 20.0) -> None:
        """Wait until all queued PCM audio has finished playing out."""
        elapsed = 0.0
        step = 0.05
        while elapsed < timeout:
            with self._lock:
                remaining = len(self._buf)
            if remaining == 0:
                await asyncio.sleep(0.15)  # allow PortAudio hardware buffer to flush
                return
            await asyncio.sleep(step)
            elapsed += step

    def close(self) -> None:
        self.clear()
        self._stream.stop()
        self._stream.close()


async def run_voice_interview() -> None:
    print("Initializing Interview Engine, Deepgram Flux STT, and Cartesia Sonic TTS...", flush=True)
    orch = MasterOrchestrator()

    player = InterruptibleAudioPlayer(sample_rate=24000)
    player.start()

    tts = CartesiaTTSClient(CartesiaConfig(sample_rate=24000))
    flux = DeepgramFluxClient(FluxConfig(sample_rate=16000))

    stop_event = asyncio.Event()
    started_line = [False]

    def on_barge_in() -> None:
        player.clear()
        if started_line[0]:
            print(" [INTERRUPTED]", flush=True)
            started_line[0] = False

    def on_filler(text: str) -> None:
        print(f"Interviewer: {text} ", end="", flush=True)
        started_line[0] = True

    def on_token(text: str) -> None:
        if not started_line[0]:
            print("Interviewer: ", end="", flush=True)
            started_line[0] = True
        print(text, end="", flush=True)

    def on_done(done_ev: dict[str, Any]) -> None:
        if started_line[0]:
            print("", flush=True)
            started_line[0] = False
        routing = done_ev.get("routing", {})
        timings = done_ev.get("timings", {})
        print(
            f"[Decision 1 | intent={routing.get('intent')} | total={timings.get('total_turn_ms')}ms "
            f"| d1={timings.get('decision_1_ms')}ms | eval={timings.get('evaluator_ms')}ms "
            f"| ttft={timings.get('handler_ttft_ms')}ms]",
            flush=True,
        )
        if done_ev.get("event") == "END_INTERVIEW" or done_ev.get("phase") == "completed":
            stop_event.set()

    def on_retry(msg: str) -> None:
        print(f"\nInterviewer: {msg}", flush=True)
        # Play cached hold notice if available without blocking.
        cached = tts.static_cache.get_pcm(msg) if tts.static_cache else None
        if cached:
            player.enqueue(cached)

    try:
        await tts.connect(on_retry=on_retry)
        await flux.connect(on_retry=on_retry)
    except LLMUnavailableError as exc:
        print(f"\n[Connection Error] {exc}")
        print(f"Interviewer: {FATAL_TECH_DIFFICULTY_MESSAGE}")
        cached = tts.static_cache.get_pcm(FATAL_TECH_DIFFICULTY_MESSAGE) if tts.static_cache else None
        if cached:
            player.enqueue(cached)
            await player.wait_until_drained()
        player.close()
        await tts.close()
        await flux.close()
        return

    session = VoiceBargeInSession(
        orch,
        tts_client=tts,
        on_barge_in=on_barge_in,
        on_filler=on_filler,
        on_token=on_token,
        on_audio=player.enqueue,
        on_done=on_done,
        on_retry=on_retry,
    )

    # Speak opening question
    opening = orch.opening_message()
    print(f"\nInterviewer: {opening}", flush=True)
    if orch.conversation.get("phase") == "completed":
        cached = tts.static_cache.get_pcm(opening) if tts.static_cache else None
        if cached:
            player.enqueue(cached)
            await player.wait_until_drained()
        player.close()
        await tts.close()
        await flux.close()
        return

    async for pcm in tts.synthesize(opening):
        player.enqueue(pcm)

    # Start mic capture -> asyncio queue
    loop = asyncio.get_running_loop()
    audio_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=100)

    def _mic_callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:
        if stop_event.is_set():
            return
        data = bytes(indata)
        try:
            loop.call_soon_threadsafe(audio_q.put_nowait, data)
        except Exception:
            pass

    mic_stream = sd.RawInputStream(
        samplerate=16000,
        channels=1,
        dtype="int16",
        blocksize=1600,  # 100ms chunks
        callback=_mic_callback,
    )
    mic_stream.start()
    print("\n[Mic live — speak whenever ready! Press Ctrl+C to quit.]\n", flush=True)

    async def _send_audio() -> None:
        while not stop_event.is_set():
            try:
                chunk = await asyncio.wait_for(audio_q.get(), timeout=0.2)
                await flux.send_audio(chunk)
            except asyncio.TimeoutError:
                continue
            except Exception:
                break

    async def _recv_events() -> None:
        async for ev in flux.events():
            if stop_event.is_set():
                break
            if ev.event_type == "EndOfTurn" and ev.transcript.strip():
                if not (session._pending_barge_in and session.is_ai_speaking()):
                    print(f"\nCandidate: {ev.transcript.strip()}", flush=True)
            await session.handle_event(ev)

    sender = asyncio.create_task(_send_audio())
    receiver = asyncio.create_task(_recv_events())

    try:
        await stop_event.wait()
        # Wait until the closing TTS audio finishes playing completely before exiting.
        await player.wait_until_drained()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        stop_event.set()
        sender.cancel()
        receiver.cancel()
        mic_stream.stop()
        mic_stream.close()
        await flux.close()
        await tts.close()
        player.close()
        print("\n[Voice interview session closed.]")


def main() -> None:
    try:
        asyncio.run(run_voice_interview())
    except KeyboardInterrupt:
        print("\n[Exited.]")


if __name__ == "__main__":
    main()
