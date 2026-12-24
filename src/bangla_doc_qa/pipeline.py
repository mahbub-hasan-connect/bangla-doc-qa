"""The end-to-end RAG pipeline: ingest PDFs, then answer questions with citations.

PDF -> pages -> chunks -> (BM25 + vectors) index
question -> hybrid retrieve -> (re-rank) -> prompt LLM -> parse [n] citations -> Answer
"""

from __future__ import annotations

import logging
import re
import time
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from pathlib import Path
from threading import Lock

from bangla_doc_qa.chunking import chunk_pages
from bangla_doc_qa.config import Settings
from bangla_doc_qa.embeddings import Embedder
from bangla_doc_qa.index import META_FILE, HybridIndex
from bangla_doc_qa.ingest import load_file_bytes
from bangla_doc_qa.llm import ChatModel
from bangla_doc_qa.ocr import OCR
from bangla_doc_qa.prompts import (
    EMPTY_REPLY_MESSAGES,
    NOT_FOUND,
    NOT_FOUND_MESSAGES,
    REWRITE_PROMPT,
    SYSTEM_PROMPT,
    build_user_prompt,
)
from bangla_doc_qa.retrieval import HybridRetriever, Reranker
from bangla_doc_qa.schemas import Answer, Citation, RetrievedChunk
from bangla_doc_qa.text import detect_language, looks_like_banglish

logger = logging.getLogger(__name__)

_CITATION_RE = re.compile(r"\[(\d+)\]")


_REWRITE_LINE_RE = re.compile(r"^\W*(BN|EN)\W*[:：]\s*(.+)$", re.IGNORECASE)


def parse_rewrite(reply: str) -> tuple[str, str]:
    """Read the "BN: ... / EN: ..." lines of a rewrite reply.

    Models often decorate the labels ("**BN:**", "- EN :"), so we match loosely.
    If no labels are found, fall back to the first line in Bangla script and the
    first line in Latin script.
    """
    found = {"BN": "", "EN": ""}
    lines = [line.strip() for line in reply.splitlines() if line.strip()]
    for line in lines:
        match = _REWRITE_LINE_RE.match(line)
        if match:
            found[match.group(1).upper()] = match.group(2).strip(" *`\"'")
    if not found["BN"] and not found["EN"]:
        for line in lines:
            key = "BN" if detect_language(line) == "bn" else "EN"
            found[key] = found[key] or line
    return found["BN"], found["EN"]


def _letters(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


class LRUCache[K, V]:
    """A small least-recently-used cache: keeps the newest `size` items."""

    def __init__(self, size: int) -> None:
        self.size = size
        self._items: OrderedDict[K, V] = OrderedDict()

    def get(self, key: K) -> V | None:
        if key not in self._items:
            return None
        self._items.move_to_end(key)
        return self._items[key]

    def put(self, key: K, value: V) -> None:
        if self.size <= 0:
            return
        self._items[key] = value
        self._items.move_to_end(key)
        while len(self._items) > self.size:
            self._items.popitem(last=False)


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        llm: ChatModel | None,
        reranker: Reranker | None = None,
        index: HybridIndex | None = None,
        fast_llm: ChatModel | None = None,
        ocr: OCR | None = None,
    ) -> None:
        self.settings = settings
        # Reads images and scanned PDF pages; None means those are skipped.
        self.ocr = ocr
        self.llm = llm
        # A smaller, quicker model for the Banglish rewrite (falls back to llm).
        self.fast_llm = fast_llm
        # Repeated questions are answered from memory. Keys include the index
        # version, so adding or replacing a PDF makes old answers stale.
        self._answer_cache: LRUCache[tuple[int, str], Answer] = LRUCache(settings.cache_size)
        self._rewrite_cache: LRUCache[str, tuple[str, str]] = LRUCache(settings.cache_size)
        self._index_version = 0
        # One upload changes the index at a time; questions do not wait for it.
        self._write_lock = Lock()
        self.index = index or HybridIndex(embedder)
        self.retriever = HybridRetriever(
            self.index,
            bm25_candidates=settings.bm25_candidates,
            vector_candidates=settings.vector_candidates,
            rrf_k=settings.rrf_k,
            reranker=reranker,
        )

    # ---------- ingestion ----------

    def upload_problem(self, source_name: str, size_bytes: int) -> str | None:
        """Why an upload must be refused (too big, too many documents), or None if it's fine."""
        limit_mb = self.settings.max_upload_mb
        if size_bytes > limit_mb * 1024 * 1024:
            return f"File is larger than {limit_mb} MB."
        limit = self.settings.max_documents
        replacing = source_name in self.index.sources
        if limit and not replacing and len(self.index.sources) >= limit:
            return f"This demo holds at most {limit} documents. Ask about the ones already here."
        return None

    def add_file(self, path: str | Path, *, source_name: str | None = None) -> int:
        """Index one PDF or image file. Re-adding a file with the same name replaces it."""
        path = Path(path)
        return self.add_file_bytes(path.read_bytes(), source_name=source_name or path.name)

    def add_file_bytes(self, data: bytes, *, source_name: str) -> int:
        """Index a PDF or image held in memory (e.g. an upload). Same-name files are replaced."""
        pages = load_file_bytes(
            data,
            source_name=source_name,
            ocr=self.ocr,
            max_ocr_pages=self.settings.max_ocr_pages,
        )
        name = source_name
        if not pages:
            logger.warning("%s: no text found (scanned without OCR, or blank). Skipped.", name)
            return 0
        chunks = chunk_pages(
            pages, chunk_size=self.settings.chunk_size, overlap=self.settings.chunk_overlap
        )
        with self._write_lock:
            added = self.index.replace_source(name, chunks)
        self._index_version += 1
        # Keep the original so the UI can offer it for download and open cited pages.
        path = self.document_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        logger.info("Indexed %s: %d pages, %d chunks", name, len(pages), added)
        return added

    def document_path(self, source: str) -> Path:
        """Where the original PDF of an indexed source is kept."""
        # Path(...).name drops any folders, so a crafted name can't escape files_dir.
        return self.settings.files_dir / Path(source).name

    def stored_documents(self) -> list[Path]:
        """Originals of indexed sources that are available for download."""
        paths = [self.document_path(s) for s in self.index.sources]
        return [p for p in paths if p.is_file()]

    def backfill_documents(self, search_dirs: Iterable[Path]) -> None:
        """Copy originals for sources indexed before files were kept (e.g. via the CLI)."""
        for source in self.index.sources:
            target = self.document_path(source)
            if target.exists():
                continue
            for folder in search_dirs:
                candidate = folder / source
                if candidate.is_file():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(candidate.read_bytes())
                    break

    def add_files(self, paths: Iterable[str | Path]) -> int:
        return sum(self.add_file(p) for p in paths)

    # Older names, kept so existing callers and tests keep working.
    add_pdf = add_file
    add_pdf_bytes = add_file_bytes
    add_pdfs = add_files

    def save(self) -> None:
        with self._write_lock:
            self.index.save(self.settings.index_dir)

    def load_if_exists(self) -> bool:
        if (self.settings.index_dir / META_FILE).exists():
            self.index = HybridIndex.load(self.settings.index_dir, self.index.embedder)
            self.retriever.index = self.index
            self._index_version += 1
            return True
        return False

    # ---------- question answering ----------

    def retrieve(self, question: str, *, mode: str = "hybrid") -> list[RetrievedChunk]:
        return self.retriever.retrieve(question, top_k=self.settings.top_k, mode=mode)

    def ask(self, question: str) -> Answer:
        """Answer in one go (used by the API, the CLI and the evaluation)."""
        cached = self._cached_answer(question)
        if cached is not None:
            return cached
        prepared = self._prepare(question)
        if isinstance(prepared, Answer):
            return prepared
        llm, prompt, contexts, language = prepared
        started = time.perf_counter()
        raw = llm.complete(SYSTEM_PROMPT, prompt)
        logger.info("LLM answered in %.1fs: %r", time.perf_counter() - started, raw[:300])
        return self._remember(
            question, self.parse_answer(question.strip(), raw, contexts, language)
        )

    def ask_stream(self, question: str) -> Iterator[str | Answer]:
        """Yield the answer text piece by piece as the LLM writes it, then the final Answer.

        Streaming doesn't make the model faster, but the first words appear in
        about a second instead of after the whole answer is written.
        """
        cached = self._cached_answer(question)
        if cached is not None:
            yield cached
            return
        prepared = self._prepare(question)
        if isinstance(prepared, Answer):
            yield prepared
            return
        llm, prompt, contexts, language = prepared
        started = time.perf_counter()
        parts: list[str] = []
        for piece in llm.stream(SYSTEM_PROMPT, prompt):
            if not parts:
                logger.info("First words after %.1fs", time.perf_counter() - started)
            parts.append(piece)
            yield piece
        raw = "".join(parts).strip()
        logger.info(
            "LLM streamed its answer in %.1fs: %r", time.perf_counter() - started, raw[:300]
        )
        yield self._remember(question, self.parse_answer(question.strip(), raw, contexts, language))

    def _cache_key(self, question: str) -> tuple[int, str]:
        return self._index_version, " ".join(question.lower().split())

    def _cached_answer(self, question: str) -> Answer | None:
        answer = self._answer_cache.get(self._cache_key(question))
        if answer is not None:
            logger.info("Answered from cache: %r", question[:100])
        return answer

    def _remember(self, question: str, answer: Answer) -> Answer:
        # Only real answers are cached; an empty reply should be retried.
        if answer.found or answer.answer in NOT_FOUND_MESSAGES.values():
            self._answer_cache.put(self._cache_key(question), answer)
        return answer

    def _prepare(self, question: str) -> Answer | tuple[ChatModel, str, list[RetrievedChunk], str]:
        """Shared first half of ask/ask_stream: language, query rewriting, retrieval."""
        question = question.strip()
        language = detect_language(question)
        if not question or len(self.index) == 0:
            return self._not_found(question, language)
        if self.llm is None:
            raise RuntimeError("No LLM configured. Set BDQA_LLM_API_KEY (see .env.example).")

        search_query, llm_question, language = self.prepare_query(question, language)
        started = time.perf_counter()
        contexts = self.retrieve(search_query)
        logger.info(
            "Retrieved %d chunks in %.2fs for %r: %s",
            len(contexts),
            time.perf_counter() - started,
            search_query[:200],
            [f"{c.chunk.source} p{c.chunk.page}" for c in contexts],
        )
        return self.llm, build_user_prompt(llm_question, contexts, language), contexts, language

    def prepare_query(
        self, question: str, language: str, *, rewrite: bool | None = None
    ) -> tuple[str, str, str]:
        """Return (search query, question for the LLM, answer language).

        Banglish questions are rewritten into Bangla script and English first;
        other questions pass through unchanged, with no API call. `rewrite`
        overrides the setting (the evaluation uses it to compare on and off).
        """
        rewrite = self.settings.rewrite_banglish if rewrite is None else rewrite
        if not (rewrite and looks_like_banglish(question)):
            return question, question, language
        bangla, english = self.rewrite_banglish(question)
        # The heuristic can misfire on short English ("Exam fee?"). If the
        # English rewrite is the question itself, it was English all along.
        if english and _letters(english) != _letters(question):
            language = "bn"
        if not (bangla or english):
            return question, question, language
        search_query = " ".join(p for p in (bangla, english, question) if p)
        llm_question = f"{question}\n(In Bangla: {bangla}. In English: {english}.)"
        return search_query, llm_question, language

    def rewrite_banglish(self, question: str) -> tuple[str, str]:
        """Ask the LLM for the question in Bangla script and in English.

        Banglish has no fixed spelling ("basa", "bashA", "baasa"), so neither
        keyword search nor the embedding model handles it well. Returns empty
        strings if the reply can't be parsed, and we fall back to the original.
        """
        key = " ".join(question.lower().split())
        cached = self._rewrite_cache.get(key)
        if cached is not None:
            return cached
        models = [m for m in (self.fast_llm, self.llm) if m is not None]
        started = time.perf_counter()
        reply = ""
        for model in models:
            try:
                reply = model.complete(REWRITE_PROMPT, question)
                break
            except Exception:  # try the next model; a failed rewrite must not stop the answer
                logger.exception("Banglish rewrite with %s failed", model.name)
        if not reply:
            return "", ""
        bangla, english = parse_rewrite(reply)
        if bangla or english:
            self._rewrite_cache.put(key, (bangla, english))
        logger.info(
            "Rewrote Banglish in %.1fs. Raw reply: %r -> BN=%r EN=%r",
            time.perf_counter() - started,
            reply[:300],
            bangla,
            english,
        )
        return bangla, english

    def parse_answer(
        self, question: str, raw: str, contexts: list[RetrievedChunk], language: str
    ) -> Answer:
        """Turn the model's text into an Answer, mapping [n] markers to file and page."""
        if not raw:
            # Not the same as "not found": the model sent nothing back at all.
            return Answer(
                question=question,
                answer=EMPTY_REPLY_MESSAGES[language],
                found=False,
                citations=[],
                language=language,
            )
        if NOT_FOUND in raw:
            return self._not_found(question, language)

        cited: list[int] = []
        for match in _CITATION_RE.finditer(raw):
            n = int(match.group(1))
            if 1 <= n <= len(contexts) and n not in cited:
                cited.append(n)
        # Renumber the markers to match the source list below the answer, and drop markers
        # that point to passages that don't exist (hallucinated citations).
        position = {n: i for i, n in enumerate(cited, start=1)}
        text = _CITATION_RE.sub(
            lambda m: f"[{position[int(m.group(1))]}]" if int(m.group(1)) in position else "", raw
        ).strip()

        citations = [
            Citation(
                source=contexts[n - 1].chunk.source,
                page=contexts[n - 1].chunk.page,
                snippet=contexts[n - 1].chunk.text[:300],
            )
            for n in cited
        ]
        return Answer(
            question=question, answer=text, found=True, citations=citations, language=language
        )

    @staticmethod
    def _not_found(question: str, language: str) -> Answer:
        return Answer(
            question=question,
            answer=NOT_FOUND_MESSAGES[language],
            found=False,
            citations=[],
            language=language,
        )
