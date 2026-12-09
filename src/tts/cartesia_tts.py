"""Cartesia Sonic WebSocket TTS client with streaming synthesis and barge-in cancellation."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import uuid
from collections.abc import AsyncIterator, Callable, Iterable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import websockets
from dotenv import load_dotenv

from src.llm_utils import LLMUnavailableError, acall_with_backoff
from src.tts.static_cache import StaticAudioCache

load_dotenv()

CARTESIA_WS_BASE = "wss://api.cartesia.ai/tts/websocket"
DEFAULT_VOICE_ID = os.getenv("CARTESIA_VOICE_ID", "228fca29-3a0a-435c-8728-5cb483251068")


@dataclass(slots=True)
class CartesiaConfig:
    """Configuration for Cartesia Sonic WebSocket TTS."""

    model_id: str = "sonic-3"
    voice_id: str = DEFAULT_VOICE_ID
    encoding: str = "pcm_s16le"
    sample_rate: int = 24000
    cartesia_version: str = "2025-04-16"
    api_key: str | None = None

    def resolve_api_key(self) -> str:
        key = self.api_key or os.getenv("CARTESIA_API_KEY", "").strip()
        if not key:
            raise LLMUnavailableError("API_KEY_INVALID: CARTESIA_API_KEY is missing or empty.")
        return key

    def build_url(self) -> str:
        params = {
            "api_key": self.resolve_api_key(),
            "cartesia_version": self.cartesia_version,
        }
        return f"{CARTESIA_WS_BASE}?{urlencode(params)}"


def _is_ws_auth_error(exc: Exception) -> bool:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (400, 401, 403, 404):
        return True
    msg = str(exc).upper()
    return any(code in msg for code in ("401", "403", "INVALID", "UNAUTHORIZED", "FORBIDDEN"))


class CartesiaTTSClient:
    """Async WebSocket client for Cartesia Sonic streaming TTS with context cancellation."""

    def __init__(
        self,
        config: CartesiaConfig | None = None,
        static_cache: StaticAudioCache | None = None,
    ) -> None:
        self.config = config or CartesiaConfig()
        self.static_cache = static_cache if static_cache is not None else StaticAudioCache()
        self._ws: Any = None
        self._cancelled_contexts: set[str] = set()

    async def connect(
        self,
        *,
        max_retries: int = 3,
        base_delay: float = 1.0,
        on_retry: Callable[[str], None] | None = None,
    ) -> None:
        """Open the Cartesia TTS WebSocket with exponential backoff (fail-fast on auth errors)."""
        url = self.config.build_url()

        async def _open() -> Any:
            try:
                return await websockets.connect(url, ping_interval=10, ping_timeout=10)
            except Exception as exc:
                if _is_ws_auth_error(exc):
                    raise LLMUnavailableError(f"API_KEY_INVALID: Cartesia auth failed: {exc}") from exc
                raise

        self._ws = await acall_with_backoff(
            _open,
            max_retries=max_retries,
            base_delay=base_delay,
            on_retry=on_retry,
        )

    def build_request_payload(
        self,
        transcript: str,
        context_id: str,
        *,
        continue_stream: bool = False,
    ) -> dict[str, Any]:
        """Build a Cartesia Sonic WebSocket generation payload."""
        return {
            "model_id": self.config.model_id,
            "transcript": transcript,
            "voice": {
                "mode": "id",
                "id": self.config.voice_id,
            },
            "output_format": {
                "container": "raw",
                "encoding": self.config.encoding,
                "sample_rate": self.config.sample_rate,
            },
            "context_id": context_id,
            "continue": continue_stream,
        }

    async def cancel(self, context_id: str) -> None:
        """Cancel an active Cartesia synthesis context immediately on barge-in."""
        self._cancelled_contexts.add(context_id)
        if self._ws is not None:
            try:
                await self._ws.send(json.dumps({"context_id": context_id, "cancel": True}))
            except Exception:
                pass

    async def synthesize(
        self,
        text: str,
        *,
        context_id: str | None = None,
    ) -> AsyncIterator[bytes]:
        """Stream raw PCM audio bytes for a single utterance."""
        async for chunk in self.synthesize_chunks([text], context_id=context_id):
            yield chunk

    async def synthesize_chunks(
        self,
        text_chunks: Iterable[str],
        *,
        context_id: str | None = None,
    ) -> AsyncIterator[bytes]:
        """Serve from `StaticAudioCache` if exact match exists; otherwise stream from Cartesia."""
        chunks_list = [c for c in text_chunks if c]
        if not chunks_list:
            return

        full_text = "".join(chunks_list).strip()
        cached_pcm = self.static_cache.get_pcm(full_text) if self.static_cache is not None else None
        if cached_pcm is not None:
            yield cached_pcm
            return

        async for pcm in self._synthesize_remote(chunks_list, context_id=context_id):
            yield pcm

    async def _synthesize_remote(
        self,
        chunks_list: list[str],
        *,
        context_id: str | None = None,
    ) -> AsyncIterator[bytes]:
        """Send incremental text chunks over Cartesia WebSocket and yield raw PCM bytes."""
        if self._ws is None:
            raise RuntimeError("CartesiaTTSClient is not connected.")

        ctx_id = context_id or str(uuid.uuid4())

        for idx, text in enumerate(chunks_list):
            if ctx_id in self._cancelled_contexts:
                return
            is_last = idx == len(chunks_list) - 1
            payload = self.build_request_payload(
                transcript=text,
                context_id=ctx_id,
                continue_stream=not is_last,
            )
            await self._ws.send(json.dumps(payload))

        try:
            async for raw_frame in self._ws:
                if ctx_id in self._cancelled_contexts:
                    break
                if isinstance(raw_frame, bytes):
                    yield raw_frame
                    continue
                msg = json.loads(raw_frame)
                if msg.get("context_id") and msg.get("context_id") != ctx_id:
                    continue
                mtype = msg.get("type")
                if mtype == "chunk" and msg.get("data"):
                    yield base64.b64decode(msg["data"])
                elif mtype == "done":
                    break
                elif mtype == "error":
                    err_msg = msg.get("error", str(msg))
                    if _is_ws_auth_error(RuntimeError(err_msg)):
                        raise LLMUnavailableError(f"API_KEY_INVALID: Cartesia error: {err_msg}")
                    raise LLMUnavailableError(f"Cartesia TTS error: {err_msg}")
        except websockets.ConnectionClosed:
            return

    async def close(self) -> None:
        """Close the WebSocket cleanly."""
        if self._ws is not None:
            await self._ws.close()
            self._ws = None
