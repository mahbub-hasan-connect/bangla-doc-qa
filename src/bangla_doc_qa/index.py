"""The searchable store: a FAISS vector index and a BM25 keyword index over the same chunks.

Why two indexes?
* Vectors (dense search) find chunks with the same *meaning*, even in the other
  language or with different words.
* BM25 (sparse search) finds chunks with the same *words*. It is much better at
  exact terms such as dates, fees, course codes and names, where embeddings are weak.
"""

from __future__ import annotations

import json
from pathlib import Path

import bm25s
import faiss

from bangla_doc_qa.embeddings import Embedder, Vectors
from bangla_doc_qa.schemas import Chunk
from bangla_doc_qa.text import tokenize

CHUNKS_FILE = "chunks.jsonl"
VECTORS_FILE = "vectors.faiss"
META_FILE = "meta.json"


class HybridIndex:
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self._faiss: faiss.Index | None = None
        self._bm25: bm25s.BM25 | None = None

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    # ---------- building ----------

    def add(self, chunks: list[Chunk]) -> int:
        """Add chunks, skipping ids already in the index. Returns how many were added."""
        known = {c.id for c in self.chunks}
        new = [c for c in chunks if c.id not in known]
        if not new:
            return 0
        vectors = self.embedder.embed_passages([c.text for c in new])
        self._append(new, vectors)
        return len(new)

    def replace_source(self, source: str, chunks: list[Chunk]) -> int:
        """Swap one file's chunks for new ones. Returns how many were added.

        The new chunks are embedded before anything is removed, so if embedding fails
        (e.g. a rate limit) the index is left exactly as it was.
        """
        new = list({c.id: c for c in chunks}.values())
        vectors = self.embedder.embed_passages([c.text for c in new]) if new else None
        self.remove_source(source)
        if vectors is not None:
            self._append(new, vectors)
        return len(new)

    def remove_source(self, source: str) -> int:
        """Drop every chunk of one file. The other files keep their stored vectors."""
        keep = [i for i, c in enumerate(self.chunks) if c.source != source]
        removed = len(self.chunks) - len(keep)
        if removed == 0 or self._faiss is None:
            return 0
        # Reuse the stored vectors: embedding again would cost API calls and could fail.
        vectors = self._faiss.reconstruct_n(0, self._faiss.ntotal)[keep]
        chunks = [self.chunks[i] for i in keep]
        self.chunks, self._faiss, self._bm25 = [], None, None
        if chunks:
            self._append(chunks, vectors)
        return removed

    def _append(self, chunks: list[Chunk], vectors: Vectors) -> None:
        if self._faiss is None:
            # IndexFlatIP = exact search by inner product. Exact search is fast
            # enough for tens of thousands of chunks; switch to HNSW beyond that.
            self._faiss = faiss.IndexFlatIP(vectors.shape[1])
        self._faiss.add(vectors)
        self.chunks.extend(chunks)
        self._rebuild_bm25()

    def _rebuild_bm25(self) -> None:
        # BM25 statistics depend on the whole corpus, so it is rebuilt on change.
        # That takes milliseconds for thousands of chunks.
        corpus_tokens = [tokenize(c.text) or ["<empty>"] for c in self.chunks]
        self._bm25 = bm25s.BM25()
        self._bm25.index(corpus_tokens, show_progress=False)

    # ---------- searching ----------

    def search_vector(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return (chunk position, cosine similarity) pairs, best first."""
        if self._faiss is None or not self.chunks:
            return []
        q = self.embedder.embed_queries([query])
        scores, ids = self._faiss.search(q, min(k, len(self.chunks)))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i >= 0]

    def search_bm25(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return (chunk position, BM25 score) pairs, best first. Zero scores are dropped."""
        tokens = tokenize(query)
        if self._bm25 is None or not tokens or not self.chunks:
            return []
        ids, scores = self._bm25.retrieve([tokens], k=min(k, len(self.chunks)), show_progress=False)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=True) if s > 0]

    # ---------- persistence ----------

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / CHUNKS_FILE).open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(c.model_dump_json() + "\n")
        if self._faiss is not None:
            faiss.write_index(self._faiss, str(directory / VECTORS_FILE))
        meta = {"embedding_model": self.embedder.name, "chunks": len(self.chunks)}
        (directory / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path, embedder: Embedder) -> HybridIndex:
        directory = Path(directory)
        meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
        if meta["embedding_model"] != embedder.name:
            raise ValueError(
                f"Index was built with {meta['embedding_model']!r} but the app is using "
                f"{embedder.name!r}. Re-run ingestion, or change BDQA_EMBEDDING_MODEL back."
            )
        index = cls(embedder)
        lines = (directory / CHUNKS_FILE).read_text(encoding="utf-8").splitlines()
        index.chunks = [Chunk.model_validate_json(line) for line in lines if line]
        if index.chunks:
            index._faiss = faiss.read_index(str(directory / VECTORS_FILE))
            index._rebuild_bm25()
        return index
