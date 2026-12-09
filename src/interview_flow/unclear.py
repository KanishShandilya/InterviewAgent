"""Unclear-utterance flow returning a deterministic clarification prompt."""

from __future__ import annotations

from typing import Any

DEFAULT_UNCLEAR_RESPONSE = "Your voice was a little unclear, could you please repeat that again?"


class UnclearHandler:
    """Returns a fixed polite prompt asking the candidate to repeat themselves."""

    def __init__(self, response_text: str = DEFAULT_UNCLEAR_RESPONSE) -> None:
        self.response_text = response_text

    def run(self, conversation: dict[str, Any] | list[dict[str, Any]] | None = None) -> str:
        """Synchronously return the unclear-utterance response."""
        return self.response_text

    async def arun(self, conversation: dict[str, Any] | list[dict[str, Any]] | None = None) -> str:
        """Asynchronously return the unclear-utterance response."""
        return self.response_text


def handle_unclear(
    conversation: dict[str, Any] | list[dict[str, Any]] | None = None,
    response_text: str = DEFAULT_UNCLEAR_RESPONSE,
) -> str:
    """Convenience helper for unclear candidate utterances."""
    return UnclearHandler(response_text=response_text).run(conversation)
