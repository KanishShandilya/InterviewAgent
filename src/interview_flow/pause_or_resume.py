"""Pause-or-resume flow returning a deterministic policy response."""

from __future__ import annotations

from typing import Any

DEFAULT_PAUSE_RESPONSE = (
    "Pausing or resuming the interview is not allowed, as this session needs to be completed in one sitting. "
    "If you'd like, we can end the interview now, and you can reach out to our Talent Acquisition team for any clarification."
)


class PauseOrResumeHandler:
    """Informs the candidate that pausing/resuming is not allowed."""

    def __init__(self, response_text: str = DEFAULT_PAUSE_RESPONSE) -> None:
        self.response_text = response_text

    def run(self, conversation: dict[str, Any] | list[dict[str, Any]] | None = None) -> str:
        """Synchronously return the pause/resume policy response."""
        return self.response_text

    async def arun(self, conversation: dict[str, Any] | list[dict[str, Any]] | None = None) -> str:
        """Asynchronously return the pause/resume policy response."""
        return self.response_text


def handle_pause_or_resume(
    conversation: dict[str, Any] | list[dict[str, Any]] | None = None,
    response_text: str = DEFAULT_PAUSE_RESPONSE,
) -> str:
    """Convenience helper for PAUSE_OR_RESUME utterances."""
    return PauseOrResumeHandler(response_text=response_text).run(conversation)
