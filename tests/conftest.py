"""Shared test fixtures.

Tests never download models or call an LLM. FakeEmbedder makes vectors from
hashed tokens, so similar texts get similar vectors, which is enough to test
the plumbing. FakeLLM returns whatever reply the test sets.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from bangla_doc_qa.config import Settings
from bangla_doc_qa.pipeline import RAGPipeline
from bangla_doc_qa.prompts import REWRITE_PROMPT
from bangla_doc_qa.text import tokenize

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"
EVAL_FILE = Path(__file__).resolve().parent.parent / "eval" / "questions.jsonl"


class FakeEmbedder:
    name = "fake-hash-embedder"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                out[row, h % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.clip(norms, 1e-12, None)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)


class FakeLLM:
    name = "fake-llm"

    def __init__(self, reply: str = "NOT_FOUND", rewrite_reply: str = "") -> None:
        self.reply = reply
        self.rewrite_reply = rewrite_reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.rewrite_reply if system == REWRITE_PROMPT else self.reply

    def stream(self, system: str, user: str) -> Iterator[str]:
        reply = self.complete(system, user)
        for i in range(0, len(reply), 4):
            yield reply[i : i + 4]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(  # type: ignore[call-arg]
        index_dir=tmp_path / "index", files_dir=tmp_path / "files", _env_file=None
    )


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def pipeline(settings: Settings, fake_llm: FakeLLM) -> RAGPipeline:
    return RAGPipeline(settings, FakeEmbedder(), fake_llm)


@pytest.fixture
def loaded_pipeline(pipeline: RAGPipeline) -> RAGPipeline:
    pipeline.add_pdfs(sorted(SAMPLES.glob("*.pdf")))
    return pipeline
