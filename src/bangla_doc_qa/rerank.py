"""Cross-encoder re-ranking.

The first-stage retrievers embed the query and the chunk *separately*, which is
fast but loses detail. A cross-encoder reads the query and one chunk *together*
and outputs a relevance score. It is slower, so we only run it on the top
15 or so candidates from hybrid search. bge-reranker-v2-m3 is multilingual and
handles Bangla.
"""

from __future__ import annotations


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", max_length: int = 512) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("The re-ranker needs PyTorch: run `uv sync --extra local`.") from exc

        self.name = model_name
        self._model = CrossEncoder(model_name, max_length=max_length)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        scores = self._model.predict([(query, p) for p in passages], show_progress_bar=False)
        return [float(s) for s in scores]
