"""Hybrid retrieval: BM25 + vector search, merged with Reciprocal Rank Fusion, then re-ranked.

Reciprocal Rank Fusion (RRF)
----------------------------
BM25 scores (0 to ~20) and cosine scores (-1 to 1) are on different scales, so
we can't just add them. RRF ignores the raw scores and uses only the *rank*:

    rrf(chunk) = sum over retrievers of 1 / (k + rank_in_that_retriever)

A chunk ranked high by both retrievers wins. k (usually 60) damps the
difference between rank 1 and rank 2. It needs no tuning and no training data.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Protocol

from bangla_doc_qa.index import HybridIndex
from bangla_doc_qa.schemas import RetrievedChunk


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Merge several ranked lists of ids into one list of (id, fused score), best first."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class HybridRetriever:
    def __init__(
        self,
        index: HybridIndex,
        *,
        bm25_candidates: int = 20,
        vector_candidates: int = 20,
        rrf_k: int = 60,
        reranker: Reranker | None = None,
        rerank_candidates: int = 15,
    ) -> None:
        self.index = index
        self.bm25_candidates = bm25_candidates
        self.vector_candidates = vector_candidates
        self.rrf_k = rrf_k
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates

    def retrieve(self, query: str, top_k: int = 5, *, mode: str = "hybrid") -> list[RetrievedChunk]:
        """Find the chunks most likely to answer `query`.

        mode is "hybrid" (default), "bm25" or "vector". The single-retriever
        modes exist so the evaluation can compare them.
        """
        bm25 = self.index.search_bm25(query, self.bm25_candidates) if mode != "vector" else []
        dense = self.index.search_vector(query, self.vector_candidates) if mode != "bm25" else []

        rankings = [[i for i, _ in r] for r in (bm25, dense) if r]
        fused = reciprocal_rank_fusion(rankings, k=self.rrf_k)
        label = {"hybrid": "rrf", "bm25": "bm25", "vector": "vector"}[mode]

        if self.reranker is not None and fused:
            candidates = [i for i, _ in fused[: self.rerank_candidates]]
            texts = [self.index.chunks[i].text for i in candidates]
            rerank_scores = self.reranker.score(query, texts)
            fused = sorted(
                zip(candidates, rerank_scores, strict=True), key=lambda kv: kv[1], reverse=True
            )
            label = "reranker"

        return [
            RetrievedChunk(chunk=self.index.chunks[i], score=float(s), retriever=label)
            for i, s in fused[:top_k]
        ]
