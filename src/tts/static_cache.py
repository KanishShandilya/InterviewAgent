"""Static audio cache for deterministic/filler phrases (saves Cartesia TTS credits & latency)."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any

from src.interview_flow.audio_issue import DEFAULT_AUDIO_ISSUE_RESPONSE
from src.interview_flow.end_interview import DEFAULT_END_RESPONSE
from src.interview_flow.language_preference import DEFAULT_LANGUAGE_RESPONSE
from src.interview_flow.pause_or_resume import DEFAULT_PAUSE_RESPONSE
from src.interview_flow.request_more_time import DEFAULT_MORE_TIME_RESPONSE
from src.interview_flow.unclear import DEFAULT_UNCLEAR_RESPONSE
from src.interview_flow.unsafe_or_abusive import DEFAULT_UNSAFE_RESPONSE
from src.llm_utils import FATAL_TECH_DIFFICULTY_MESSAGE, RETRY_HOLD_MESSAGE

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_STATIC_AUDIO_DIR = PROJECT_ROOT / "assets" / "static_audio"

STATIC_PHRASES: dict[str, str] = {
    # Fillers
    "filler_got_it": "Got it.",
    "filler_makes_sense": "Makes sense.",
    "filler_okay_i_see": "Okay, I see.",
    "filler_alright_thank_you": "Alright, thank you.",
    "filler_understood": "Understood.",
    "filler_right_noted": "Right, noted.",
    "filler_thanks_for_sharing": "Thanks for sharing that.",
    "filler_okay_gotcha": "Okay, gotcha.",
    "filler_sure_thats_clear": "Sure, that's clear.",
    # Failure & backoff notices
    "retry_hold": RETRY_HOLD_MESSAGE,
    "fatal_tech_difficulty": FATAL_TECH_DIFFICULTY_MESSAGE,
    # Deterministic handler responses
    "end_interview": DEFAULT_END_RESPONSE,
    "unsafe_or_abusive": DEFAULT_UNSAFE_RESPONSE,
    "request_more_time": DEFAULT_MORE_TIME_RESPONSE,
    "pause_or_resume": DEFAULT_PAUSE_RESPONSE,
    "language_preference": DEFAULT_LANGUAGE_RESPONSE,
    "audio_issue": DEFAULT_AUDIO_ISSUE_RESPONSE,
    "unclear": DEFAULT_UNCLEAR_RESPONSE,
    "interview_completed": (
        "Thank you for your time today. That concludes all our screening topics, "
        "and our team will be in touch with next steps."
    ),
}


def _write_wav(wav_path: Path, pcm_bytes: bytes, sample_rate: int = 24000) -> None:
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM (pcm_s16le)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


class StaticAudioCache:
    """Disk-backed PCM/WAV cache for static interview phrases."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir or DEFAULT_STATIC_AUDIO_DIR
        self.manifest_path = self.cache_dir / "manifest.json"
        self._text_to_file: dict[str, str] = {}
        self._load_manifest()

    def _load_manifest(self) -> None:
        if not self.manifest_path.exists():
            return
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            self._text_to_file = {
                k.strip(): v for k, v in data.get("text_to_pcm", {}).items()
            }
        except Exception:
            self._text_to_file = {}

    def get_pcm(self, text: str) -> bytes | None:
        """Return cached raw PCM bytes for `text` if available, else None."""
        rel = self._text_to_file.get(text.strip())
        if not rel:
            return None
        pcm_path = self.cache_dir / rel
        if not pcm_path.exists():
            return None
        return pcm_path.read_bytes()

    async def generate_all(
        self,
        tts_client: Any,
        *,
        phrases: dict[str, str] | None = None,
        force: bool = False,
    ) -> dict[str, str]:
        """Generate `.pcm` and `.wav` files for all static phrases using `tts_client`."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        targets = phrases or STATIC_PHRASES
        sample_rate = getattr(getattr(tts_client, "config", None), "sample_rate", 24000)

        generated: dict[str, str] = {}
        for slug, text in targets.items():
            pcm_name = f"{slug}.pcm"
            wav_name = f"{slug}.wav"
            pcm_path = self.cache_dir / pcm_name
            wav_path = self.cache_dir / wav_name

            if not force and pcm_path.exists() and pcm_path.stat().st_size > 0:
                self._text_to_file[text.strip()] = pcm_name
                if not wav_path.exists():
                    _write_wav(wav_path, pcm_path.read_bytes(), sample_rate=sample_rate)
                continue

            chunks: list[bytes] = []
            # Bypass static cache during generation so we actually synthesize fresh audio.
            async for chunk in tts_client._synthesize_remote([text]):
                chunks.append(chunk)
            pcm_bytes = b"".join(chunks)
            if pcm_bytes:
                pcm_path.write_bytes(pcm_bytes)
                _write_wav(wav_path, pcm_bytes, sample_rate=sample_rate)
                self._text_to_file[text.strip()] = pcm_name
                generated[slug] = pcm_name

        manifest = {
            "sample_rate": sample_rate,
            "encoding": "pcm_s16le",
            "channels": 1,
            "text_to_pcm": self._text_to_file,
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return generated
