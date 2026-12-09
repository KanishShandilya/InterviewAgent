"""Unsafe-or-abusive flow that gracefully ends the interview."""

from __future__ import annotations

from typing import Any

DEFAULT_UNSAFE_RESPONSE = (
    "I noticed something inappropriate in what was said, so we will need to end the interview here. "
    "Our Talent Acquisition team will contact you regarding next steps."
)


class UnsafeOrAbusiveHandler:
    """Handles UNSAFE_OR_ABUSIVE utterances by emitting an end-interview event."""

    def __init__(self, response_text: str = DEFAULT_UNSAFE_RESPONSE) -> None:
        self.response_text = response_text

    def run(self, conversation: dict[str, Any] | None = None) -> dict[str, Any]:
        """Synchronously return the closing message and end-interview event."""
        if isinstance(conversation, dict):
            conversation["status"] = "ended"
            conversation["end_event"] = {
                "event": "END_INTERVIEW",
                "reason": "UNSAFE_OR_ABUSIVE",
            }
        return {
            "event": "END_INTERVIEW",
            "reason": "UNSAFE_OR_ABUSIVE",
            "response": self.response_text,
        }

    async def arun(self, conversation: dict[str, Any] | None = None) -> dict[str, Any]:
        """Asynchronously return the closing message and end-interview event."""
        return self.run(conversation)


def handle_unsafe_or_abusive(
    conversation: dict[str, Any] | None = None,
    response_text: str = DEFAULT_UNSAFE_RESPONSE,
) -> dict[str, Any]:
    """Convenience helper for UNSAFE_OR_ABUSIVE utterances."""
    return UnsafeOrAbusiveHandler(response_text=response_text).run(conversation)
