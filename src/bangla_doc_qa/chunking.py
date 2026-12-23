"""Split pages into overlapping chunks along sentence boundaries.

Chunks never cross a page boundary, so every chunk can cite exactly one page.
Overlap repeats the end of one chunk at the start of the next, so an answer
that straddles two chunks is still found whole in at least one of them.
"""

from __future__ import annotations

import hashlib

from bangla_doc_qa.schemas import Chunk, Page
from bangla_doc_qa.text import split_sentences


def chunk_page(page: Page, *, chunk_size: int = 800, overlap: int = 150) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    pieces: list[str] = []
    for sentence in split_sentences(page.text):
        # A single sentence longer than the limit is cut into fixed windows.
        if len(sentence) > chunk_size:
            step = chunk_size - overlap
            pieces.extend(sentence[i : i + chunk_size] for i in range(0, len(sentence), step))
        else:
            pieces.append(sentence)

    texts: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}".strip()
        if len(candidate) <= chunk_size or not current:
            current = candidate
            continue
        texts.append(current)
        tail = current[-overlap:] if overlap else ""
        # Start the overlap at a word boundary so we don't begin mid-word.
        if " " in tail:
            tail = tail[tail.index(" ") + 1 :]
        with_tail = f"{tail} {piece}".strip()
        current = with_tail if len(with_tail) <= chunk_size else piece
    if current:
        texts.append(current)

    return [
        Chunk(id=_chunk_id(page, i, t), source=page.source, page=page.page, text=t)
        for i, t in enumerate(texts)
    ]


def chunk_pages(pages: list[Page], *, chunk_size: int = 800, overlap: int = 150) -> list[Chunk]:
    return [c for p in pages for c in chunk_page(p, chunk_size=chunk_size, overlap=overlap)]


def _chunk_id(page: Page, index: int, text: str) -> str:
    """A stable id: the same file and text always give the same id."""
    digest = hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()[:10]
    return f"{page.source}:p{page.page}:{index}:{digest}"
