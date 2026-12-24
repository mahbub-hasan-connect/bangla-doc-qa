"""Turn text into vectors so we can search by meaning, across languages.

A multilingual model maps "পরীক্ষা কবে শুরু?" and "When does the exam start?"
to nearby vectors, which is what makes Bangla-English cross-lingual search work.
"""

from __future__ import annotations

import logging
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from openai import BadRequestError, OpenAI
from openai.types import CreateEmbeddingResponse

from bangla_doc_qa.ratelimit import UPLOAD_WAITS, wait_out_rate_limit

Vectors = NDArray[np.float32]

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    """Anything that can embed queries and passages. Tests use a fake one."""

    name: str

    def embed_queries(self, texts: list[str]) -> Vectors: ...

    def embed_passages(self, texts: list[str]) -> Vectors: ...


class SentenceTransformerEmbedder:
    """Wraps a Hugging Face sentence-transformers model.

    E5 models were trained with "query: " and "passage: " prefixes and score
    noticeably worse without them, so we add them for any model named *e5*.
    """

    def __init__(self, model_name: str, *, batch_size: int = 32) -> None:
        # Imported here so that importing this module (e.g. in tests) stays fast.
        # PyTorch is an optional extra: the default setup embeds through an API.
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Local embeddings need PyTorch. Run `uv sync --extra local`, "
                "or set BDQA_GOOGLE_API_KEY to embed with the Gemini API instead."
            ) from exc

        self.name = model_name
        self.batch_size = batch_size
        # Use the downloaded copy if there is one: checking the Hugging Face Hub
        # for updates on every start took over a minute on a slow connection.
        try:
            self._model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:  # not downloaded yet
            logger.info("Model not found locally; downloading %s", model_name)
            self._model = SentenceTransformer(model_name)
        uses_prefix = "e5" in model_name.lower()
        self._query_prefix = "query: " if uses_prefix else ""
        self._passage_prefix = "passage: " if uses_prefix else ""

    def embed_queries(self, texts: list[str]) -> Vectors:
        return self._encode([self._query_prefix + t for t in texts])

    def embed_passages(self, texts: list[str]) -> Vectors:
        return self._encode([self._passage_prefix + t for t in texts])

    def _encode(self, texts: list[str]) -> Vectors:
        # normalize_embeddings=True makes the inner product equal cosine similarity.
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class APIEmbedder:
    """Embeddings from an OpenAI-compatible API (e.g. Gemini's gemini-embedding-001).

    Nothing runs locally, so the app needs no PyTorch and starts in seconds with
    very little RAM: the right choice for a laptop with 8 GB or a free host.
    The trade-off is an API call per question and per upload.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None,
        batch_size: int = 50,
        timeout: float = 30.0,
    ) -> None:
        self.name = f"api:{model}"
        self._model = model
        self.batch_size = batch_size
        self._client = OpenAI(
            base_url=base_url, api_key=api_key or "not-needed", timeout=timeout, max_retries=3
        )
        # Repeated queries (the same question asked again, or the evaluation
        # running several retrievers) reuse the vector instead of a new API call.
        self._query_cache: dict[str, NDArray[np.float32]] = {}

    def embed_queries(self, texts: list[str]) -> Vectors:
        missing = [t for t in dict.fromkeys(texts) if t not in self._query_cache]
        if missing:
            if len(self._query_cache) > 1000:
                self._query_cache.clear()
            self._query_cache.update(zip(missing, self._encode(missing), strict=True))
        return np.stack([self._query_cache[t] for t in texts]).astype(np.float32)

    def embed_passages(self, texts: list[str]) -> Vectors:
        return self._encode(texts, waits=UPLOAD_WAITS)

    def _create(self, batch: list[str], waits: tuple[float, ...]) -> CreateEmbeddingResponse:
        return wait_out_rate_limit(
            lambda: self._client.embeddings.create(model=self._model, input=batch), waits
        )

    def _encode(self, texts: list[str], waits: tuple[float, ...] = ()) -> Vectors:
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            try:
                response = self._create(batch, waits)
                data = list(response.data)
                # OpenAI returns an index per item, possibly out of order; Gemini
                # returns them in order with index=None, so only sort when present.
                if all(d.index is not None for d in data):
                    data.sort(key=lambda d: d.index)
                rows.extend(item.embedding for item in data)
            except BadRequestError:
                if len(batch) == 1:
                    raise
                # Some providers reject batched input; fall back to one text per call.
                logger.warning("Batched embedding rejected; embedding one text at a time")
                for text in batch:
                    one = self._create([text], waits)
                    rows.append(one.data[0].embedding)
        vectors = np.asarray(rows, dtype=np.float32)
        # Normalise so the inner product in FAISS equals cosine similarity.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.clip(norms, 1e-12, None)
