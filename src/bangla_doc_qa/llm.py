"""The LLM backend, behind a small interface so providers can be swapped.

Groq, Google Gemini, OpenRouter, Ollama (local) and OpenAI all accept the
OpenAI chat-completions format, so one client covers all of them. Switching
provider is a config change (base URL, model, key), not a code change.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any, Protocol

from openai import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

logger = logging.getLogger(__name__)


# Errors that mean "try again later or elsewhere", not "your request is wrong".
BUSY_ERRORS = (InternalServerError, RateLimitError, APITimeoutError, APIConnectionError)


class ChatModel(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...

    def stream(self, system: str, user: str) -> Iterator[str]:
        """Yield the reply in pieces as the model writes it."""
        ...


class OpenAICompatibleChat:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        timeout: float = 30.0,
        reasoning_effort: str | None = None,
        fallback_model: str | None = None,
    ) -> None:
        self.name = model
        self._model = model
        # Used when the main model is overloaded (503), rate-limited (429) or down.
        self._fallback_model = fallback_model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._reasoning_effort = reasoning_effort
        # Ollama ignores the key but the SDK requires a non-empty string.
        # The SDK retries 429/5xx/timeouts itself with a short backoff (~0.5s).
        # One retry keeps a failing request short; after that we switch to the
        # fallback model instead of waiting longer.
        self._client = OpenAI(
            base_url=base_url, api_key=api_key or "not-needed", timeout=timeout, max_retries=1
        )

    def _params(self, system: str, user: str, model: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": model or self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        if self._reasoning_effort:
            params["reasoning_effort"] = self._reasoning_effort
        return params

    def _create(self, system: str, user: str, *, stream: bool = False) -> Any:
        """Call the main model; if it is busy or down, try the fallback model once."""
        try:
            return self._create_once(system, user, stream=stream)
        except BUSY_ERRORS as exc:
            if not self._fallback_model:
                raise
            logger.warning(
                "%s unavailable (%s); trying fallback model %s",
                self._model,
                type(exc).__name__,
                self._fallback_model,
            )
            return self._client.chat.completions.create(
                **self._params(system, user, self._fallback_model), stream=stream
            )

    def _create_once(self, system: str, user: str, *, stream: bool = False) -> Any:
        """Call the API. If the provider rejects reasoning_effort, retry once without it.

        Providers and models differ in which reasoning levels they accept (and
        some accept none), and a 400 error is much worse than a slower answer.
        """
        try:
            return self._client.chat.completions.create(**self._params(system, user), stream=stream)
        except BadRequestError as exc:
            logger.error("LLM rejected the request (400): %s", _error_body(exc))
            if not self._reasoning_effort:
                raise
            logger.warning(
                "Retrying without reasoning_effort=%r; it stays off for this session.",
                self._reasoning_effort,
            )
            self._reasoning_effort = None
            return self._client.chat.completions.create(**self._params(system, user), stream=stream)

    def complete(self, system: str, user: str) -> str:
        response = self._create(system, user)
        choice = response.choices[0]
        text = (choice.message.content or "").strip()
        if not text:
            # Usually means the token limit was used up by "thinking".
            logger.warning("LLM returned no text (finish_reason=%s)", choice.finish_reason)
        return text

    def stream(self, system: str, user: str) -> Iterator[str]:
        finish_reason = None
        for chunk in self._create(system, user, stream=True):
            if not chunk.choices:
                continue
            finish_reason = chunk.choices[0].finish_reason or finish_reason
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
        logger.info("LLM stream finished (finish_reason=%s)", finish_reason)


def _error_body(exc: BadRequestError) -> str:
    """The provider's explanation of a 400 error (the SDK message is often just the code)."""
    try:
        return exc.response.text[:1000]
    except Exception:
        return str(exc)


def friendly_error(exc: Exception, language: str = "en") -> str:
    """A short message for the chat window instead of a raw API error."""
    if isinstance(exc, RateLimitError):
        bn = "এই মুহূর্তে অনেক বেশি অনুরোধ এসেছে। এক মিনিট পরে আবার চেষ্টা করুন।"
        en = "Too many requests to the AI service right now. Please try again in a minute."
    elif isinstance(exc, BUSY_ERRORS):
        bn = "AI সার্ভিস এখন ব্যস্ত বা পাওয়া যাচ্ছে না। কয়েক সেকেন্ড পরে আবার চেষ্টা করুন।"
        en = "The AI service is busy or unreachable. Please try again in a few seconds."
    else:
        bn = f"একটি সমস্যা হয়েছে: {exc}"
        en = f"Something went wrong: {exc}"
    return bn if language == "bn" else en
