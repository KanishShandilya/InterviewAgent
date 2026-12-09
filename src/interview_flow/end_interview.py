"""End-interview flow: gracefully closes the session when the candidate requests to end."""

from __future__ import annotations

from typing import Any

DEFAULT_END_RESPONSE = (
    "Of course. Thank you for your time today — we appreciate you speaking with us. "
    "Our Talent Acquisition team will reach out to you via email with the next steps. "
    "We wish you all the best, and have a great day!"
)


class EndInterviewHandler:
    """Gracefully ends the interview when the candidate requests to stop."""

    def __init__(self, response_text: str = DEFAULT_END_RESPONSE) -> None:
        self.response_text = response_text

    def run(self, conversation: dict[str, Any] | None = None) -> dict[str, Any]:
        """Emit a graceful closing message and END_INTERVIEW event."""
        if isinstance(conversation, dict):
            conversation["status"] = "ended"
            conversation["end_event"] = {
                "event": "END_INTERVIEW",
                "reason": "CANDIDATE_REQUESTED",
            }
        return {
            "event": "END_INTERVIEW",
            "reason": "CANDIDATE_REQUESTED",
            "response": self.response_text,
        }

    async def arun(self, conversation: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.run(conversation)


def handle_end_interview(
    conversation: dict[str, Any] | None = None,
    response_text: str = DEFAULT_END_RESPONSE,
) -> dict[str, Any]:
    return EndInterviewHandler(response_text=response_text).run(conversation)
