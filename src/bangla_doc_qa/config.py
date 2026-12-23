"""App settings, read from environment variables or a `.env` file.

Every setting can be overridden with an environment variable that starts with
`BDQA_`, for example `BDQA_LLM_MODEL=openai/gpt-oss-120b`. Secrets such as the
API key are typed as `SecretStr`, so they are never printed in logs or reprs.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

GEMINI_HOST = "generativelanguage.googleapis.com"
GEMINI_BASE_URL = f"https://{GEMINI_HOST}/v1beta/openai/"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BDQA_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- Storage ---
    index_dir: Path = Path("storage/index")
    files_dir: Path = Field(
        default=Path("storage/files"), description="Copies of indexed PDFs, for download."
    )
    preload_dir: Path | None = Field(
        default=None, description="If the index is empty at startup, ingest the PDFs here."
    )

    # --- Chunking ---
    chunk_size: int = Field(default=800, gt=50, description="Max characters per chunk.")
    chunk_overlap: int = Field(default=150, ge=0, description="Characters shared by neighbours.")

    # --- Retrieval ---
    # "local": run a sentence-transformers model on this computer (needs ~1.5 GB RAM
    #          for PyTorch + model, no API calls).
    # "api":   ask the LLM provider for embeddings (needs almost no RAM, uses the API key).
    # Unset = "api" on Gemini, "local" otherwise.
    embedding_backend: Literal["local", "api"] | None = None
    embedding_model: str = "intfloat/multilingual-e5-small"
    api_embedding_model: str = "gemini-embedding-001"
    bm25_candidates: int = Field(default=20, gt=0)
    vector_candidates: int = Field(default=20, gt=0)
    rrf_k: int = Field(default=60, gt=0, description="Reciprocal Rank Fusion constant.")
    top_k: int = Field(default=5, gt=0, description="Chunks sent to the LLM.")
    use_reranker: bool = False
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    # --- LLM (any OpenAI-compatible API: Gemini, Groq, OpenRouter, Ollama, OpenAI) ---
    # Default: Google Gemini free tier, which handles Bangla well. See .env.example
    # for the Groq and Ollama settings.
    llm_base_url: str = GEMINI_BASE_URL
    llm_model: str = "gemini-3.8-flash"
    llm_api_key: SecretStr | None = None
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    # Thinking tokens count towards this limit on Gemini, so keep headroom.
    llm_max_tokens: int = Field(default=2048, gt=0)
    # Short on purpose: if the main model hangs, switching to the fallback model
    # sooner beats waiting. (Gemini sometimes stalls for 30s+ when overloaded.)
    llm_timeout_seconds: float = Field(default=15.0, gt=0)
    # How much the model "thinks" before answering: minimal/low/medium/high.
    # Unset = "low" on Gemini (fast; thinking can't be turned off on Gemini 3)
    # and not sent at all to other providers, some of which reject it.
    llm_reasoning_effort: str | None = None
    # Rewrite Banglish (Bangla typed in English letters) into Bangla script and
    # English before searching. Costs one extra, short LLM call for those questions.
    rewrite_banglish: bool = True
    # Smaller model used only for the Banglish rewrite. Unset = gemini-3.5-flash-lite
    # on Gemini, otherwise the main model. Set to the main model's name to disable.
    llm_fast_model: str | None = None
    # OCR for images and scanned PDF pages, done by the (vision-capable) LLM.
    ocr_enabled: bool = True
    ocr_model: str | None = Field(default=None, description="Defaults to llm_model.")
    cache_size: int = Field(default=256, ge=0, description="Answers kept for repeat questions.")

    # --- Google services (embeddings and OCR) when the LLM is another provider ---
    # Lets you answer with Groq (fastest) while Gemini still does embeddings and
    # OCR. Not needed when the LLM itself is Gemini: its key is used.
    google_api_key: SecretStr | None = None
    google_base_url: str = GEMINI_BASE_URL

    # --- Demo protection (keeps a public demo inside the free API quota) ---
    max_questions_per_minute: int = Field(default=10, gt=0, description="Per visitor (IP).")
    max_questions_per_day: int = Field(
        default=0, ge=0, description="For all visitors together. 0 means no limit."
    )
    max_upload_mb: int = Field(default=20, gt=0)
    max_documents: int = Field(default=0, ge=0, description="0 means no limit.")
    max_ocr_pages: int = Field(default=30, ge=0, description="Scanned pages read per PDF.")
    demo_mode: bool = Field(
        default=False, description="Show a 'public demo' notice in the web app."
    )

    @property
    def llm_is_gemini(self) -> bool:
        return GEMINI_HOST in self.llm_base_url

    @property
    def llm_is_groq(self) -> bool:
        return "api.groq.com" in self.llm_base_url

    @property
    def effective_google_key(self) -> str | None:
        """Key for Gemini embeddings and OCR: its own setting, or the LLM key on Gemini."""
        if self.google_api_key:
            return self.google_api_key.get_secret_value()
        if self.llm_is_gemini and self.llm_api_key:
            return self.llm_api_key.get_secret_value()
        return None

    @property
    def effective_embedding_backend(self) -> Literal["local", "api"]:
        if self.embedding_backend:
            return self.embedding_backend
        return "api" if self.effective_google_key or self.llm_is_gemini else "local"

    @property
    def effective_ocr_model(self) -> str:
        return self.ocr_model or (self.llm_model if self.llm_is_gemini else "gemini-3.8-flash")

    @property
    def effective_fast_model(self) -> str | None:
        if self.llm_fast_model:
            return None if self.llm_fast_model == self.llm_model else self.llm_fast_model
        if self.llm_is_gemini:
            return "gemini-3.5-flash-lite"
        if self.llm_is_groq:
            return "llama-3.1-8b-instant"
        return None

    @property
    def effective_reasoning_effort(self) -> str | None:
        if self.llm_reasoning_effort:
            return self.llm_reasoning_effort
        # gemini-3.8-flash rejects "minimal" ("Thinking level MINIMAL is not
        # supported for this model"), so "low" is its fastest accepted level.
        if self.llm_is_gemini:
            return "low"
        # gpt-oss models (e.g. on Groq) reason before answering; "low" keeps that short.
        if "gpt-oss" in self.llm_model:
            return "low"
        return None

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Let `.env` win over environment variables.

        The usual order is the reverse, but on a dev PC a forgotten variable
        (set once with `setx` or `$env:`) silently overrode the .env file and
        kept the app on the wrong provider. Servers such as Docker or Hugging
        Face Spaces have no .env file, so environment variables still apply there.
        """
        return init_settings, dotenv_settings, env_settings, file_secret_settings

    def describe(self) -> str:
        """One line about the active setup, with no secrets, for the startup log."""
        return (
            f"LLM={self.llm_model} at {self.llm_base_url} "
            f"(key {'set' if self.llm_api_key else 'MISSING'}), "
            f"fast model={self.effective_fast_model}, "
            f"reasoning={self.effective_reasoning_effort}, "
            f"embeddings={self.effective_embedding_backend}, "
            f"google key {'set' if self.effective_google_key else 'not set'}"
        )


def overridden_env_vars() -> list[str]:
    """Names of BDQA_* environment variables that are also set in .env (values not read)."""
    import os

    env_file = Path(".env")
    if not env_file.is_file():
        return []
    in_file = {
        line.split("=", 1)[0].strip().lstrip("\ufeff")
        for line in env_file.read_text(encoding="utf-8", errors="replace").splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    }
    return sorted(name for name in os.environ if name.startswith("BDQA_") and name in in_file)


@lru_cache
def get_settings() -> Settings:
    """Return one shared Settings object (read once, then cached)."""
    return Settings()
