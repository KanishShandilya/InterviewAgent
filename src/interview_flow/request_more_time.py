"""Request-more-time flow returning a deterministic acknowledgment."""

from __future__ import annotations

from typing import Any

DEFAULT_MORE_TIME_RESPONSE = "Sure. Take your time."


class RequestMoreTimeHandler:
    """Returns a polite acknowledgment when the candidate asks for time to think."""

    def __init__(self, response_text: str = DEFAULT_MORE_TIME_RESPONSE) -> None:
        self.response_text = response_text

    def run(self, conversation: dict[str, Any] | list[dict[str, Any]] | None = None) -> str:
        """Synchronously return the more-time acknowledgment."""
        return self.response_text

    async def arun(self, conversation: dict[str, Any] | list[dict[str, Any]] | None = None) -> str:
        """Asynchronously return the more-time acknowledgment."""
        return self.response_text


def handle_request_more_time(
    conversation: dict[str, Any] | list[dict[str, Any]] | None = None,
    response_text: str = DEFAULT_MORE_TIME_RESPONSE,
) -> str:
    """Convenience helper for REQUEST_MORE_TIME utterances."""
    return RequestMoreTimeHandler(response_text=response_text).run(conversation)
