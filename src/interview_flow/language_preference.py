"""Language-or-speech-preference flow returning a deterministic policy response."""

from __future__ import annotations

from typing import Any

DEFAULT_LANGUAGE_RESPONSE = (
    "This interview can only be conducted in English, so other language or speech preference requests cannot be accommodated. "
    "If you'd like, we can end the interview now and you can speak with our Talent Acquisition team."
)


class LanguagePreferenceHandler:
    """Informs the candidate that the interview must remain in English."""

    def __init__(self, response_text: str = DEFAULT_LANGUAGE_RESPONSE) -> None:
        self.response_text = response_text

    def run(self, conversation: dict[str, Any] | list[dict[str, Any]] | None = None) -> str:
        """Synchronously return the language policy response."""
        return self.response_text

    async def arun(self, conversation: dict[str, Any] | list[dict[str, Any]] | None = None) -> str:
        """Asynchronously return the language policy response."""
        return self.response_text


def handle_language_preference(
    conversation: dict[str, Any] | list[dict[str, Any]] | None = None,
    response_text: str = DEFAULT_LANGUAGE_RESPONSE,
) -> str:
    """Convenience helper for LANGUAGE_OR_SPEECH_PREFERENCE utterances."""
    return LanguagePreferenceHandler(response_text=response_text).run(conversation)
