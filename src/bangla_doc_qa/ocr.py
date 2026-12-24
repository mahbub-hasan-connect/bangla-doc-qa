"""Read text from images (photos, screenshots, scanned PDF pages) with a vision LLM.

A local OCR engine such as Tesseract needs a separate install and its Bangla
accuracy on phone photos is poor. A multimodal model like Gemini reads Bangla
and English in one pass and needs no RAM on this computer.
"""

from __future__ import annotations

import base64
import logging
from typing import Any, Protocol

from openai import OpenAI

from bangla_doc_qa.ratelimit import wait_out_rate_limit

logger = logging.getLogger(__name__)

OCR_PROMPT = """Transcribe all text in this image exactly as written.
Keep the original language and script: Bangla in Bangla script, English in English.
Keep numbers, dates and amounts exactly. Keep the reading order and paragraph breaks.
Do not translate, summarise or add anything. If there is no text, reply with nothing."""

IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


class OCR(Protocol):
    def image_to_text(self, data: bytes, mime_type: str) -> str: ...


class VisionLLMOCR:
    """OCR through an OpenAI-compatible chat API that accepts images (Gemini, GPT-4o, ...)."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None,
        reasoning_effort: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.name = model
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._client = OpenAI(
            base_url=base_url, api_key=api_key or "not-needed", timeout=timeout, max_retries=2
        )

    def image_to_text(self, data: bytes, mime_type: str) -> str:
        url = f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"
        params: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": OCR_PROMPT},
                        {"type": "image_url", "image_url": {"url": url}},
                    ],
                }
            ],
            "temperature": 0.0,
            "max_tokens": 4096,
        }
        if self._reasoning_effort:
            params["reasoning_effort"] = self._reasoning_effort
        response = wait_out_rate_limit(lambda: self._client.chat.completions.create(**params))
        return (response.choices[0].message.content or "").strip()
