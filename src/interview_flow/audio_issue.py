"""Audio-or-technical-issue flow returning a deterministic reschedule prompt."""

from __future__ import annotations

from typing import Any

DEFAULT_AUDIO_ISSUE_RESPONSE = (
    "It sounds like you're experiencing an audio or technical issue. "
    "Please let me know if you'd like to end the interview now so you can reschedule."
)


class AudioIssueHandler:
    """Suggests ending and rescheduling when audio or technical issues occur."""

    def __init__(self, response_text: str = DEFAULT_AUDIO_ISSUE_RESPONSE) -> None:
        self.response_text = response_text

    def run(self, conversation: dict[str, Any] | list[dict[str, Any]] | None = None) -> str:
        """Synchronously return the audio/technical issue response."""
        return self.response_text

    async def arun(self, conversation: dict[str, Any] | list[dict[str, Any]] | None = None) -> str:
        """Asynchronously return the audio/technical issue response."""
        return self.response_text


def handle_audio_issue(
    conversation: dict[str, Any] | list[dict[str, Any]] | None = None,
    response_text: str = DEFAULT_AUDIO_ISSUE_RESPONSE,
) -> str:
    """Convenience helper for AUDIO_OR_TECHNICAL_ISSUE utterances."""
    return AudioIssueHandler(response_text=response_text).run(conversation)
