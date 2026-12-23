"""Build a ready-to-use pipeline from Settings (the one place that loads real models)."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from bangla_doc_qa.config import Settings, get_settings, overridden_env_vars
from bangla_doc_qa.embeddings import APIEmbedder, Embedder, SentenceTransformerEmbedder
from bangla_doc_qa.ingest import is_supported
from bangla_doc_qa.llm import OpenAICompatibleChat
from bangla_doc_qa.ocr import VisionLLMOCR
from bangla_doc_qa.pipeline import RAGPipeline
from bangla_doc_qa.rerank import CrossEncoderReranker

logger = logging.getLogger(__name__)


def supported_files(folder: Path) -> list[Path]:
    """PDFs and images directly inside `folder`, sorted by name."""
    return sorted(p for p in folder.glob("*") if p.is_file() and is_supported(p.name))


def build_pipeline(settings: Settings | None = None, *, need_llm: bool = True) -> RAGPipeline:
    settings = settings or get_settings()
    logger.info("Settings: %s", settings.describe())
    for name in overridden_env_vars():
        logger.warning("Environment variable %s is ignored because .env sets it too.", name)
    key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
    embedder: Embedder
    if settings.effective_embedding_backend == "api":
        embedder = APIEmbedder(
            base_url=settings.google_base_url,
            model=settings.api_embedding_model,
            api_key=settings.effective_google_key,
        )
        logger.info("Using API embeddings (%s); no local model loaded", embedder.name)
    else:
        started = time.perf_counter()
        logger.info("Loading embedding model %s ...", settings.embedding_model)
        embedder = SentenceTransformerEmbedder(settings.embedding_model)
        # Warm-up: the first encode call is slow (graph setup), so pay it at
        # startup, not on the user's first question.
        embedder.embed_queries(["warm up"])
        logger.info("Embedding model ready in %.1fs", time.perf_counter() - started)
    reranker = CrossEncoderReranker(settings.reranker_model) if settings.use_reranker else None

    llm = fast_llm = None
    if need_llm:
        if key is None and "localhost" not in settings.llm_base_url:
            logger.warning("BDQA_LLM_API_KEY is not set; questions will fail until it is.")
        llm = OpenAICompatibleChat(
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            api_key=key,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
            reasoning_effort=settings.effective_reasoning_effort,
            fallback_model=settings.effective_fast_model,
        )
        if settings.effective_fast_model:
            # The rewrite is a short, easy task: a small model without a
            # reasoning setting is several times quicker than the main model.
            fast_llm = OpenAICompatibleChat(
                base_url=settings.llm_base_url,
                model=settings.effective_fast_model,
                api_key=key,
                temperature=0.0,
                max_tokens=300,
                timeout=15.0,
            )

    ocr = None
    if need_llm and settings.ocr_enabled:
        ocr = VisionLLMOCR(
            base_url=settings.google_base_url,
            model=settings.effective_ocr_model,
            api_key=settings.effective_google_key,
            reasoning_effort="low",
        )

    pipeline = RAGPipeline(settings, embedder, llm, reranker, fast_llm=fast_llm, ocr=ocr)
    search_dirs = [d for d in (settings.preload_dir, Path("data/samples")) if d is not None]
    try:
        loaded = pipeline.load_if_exists()
    except ValueError as exc:  # index built with a different embedding model
        logger.warning("%s Rebuilding the index from the saved PDFs.", exc)
        saved = supported_files(settings.files_dir)
        pipeline.add_files(saved or [p for d in search_dirs for p in supported_files(d)])
        pipeline.save()
        logger.info("Rebuilt index: %d chunks", len(pipeline.index))
        return pipeline
    if loaded:
        pipeline.backfill_documents(search_dirs)
        logger.info("Loaded index with %d chunks from %s", len(pipeline.index), settings.index_dir)
    elif settings.preload_dir and settings.preload_dir.is_dir():
        pipeline.add_files(supported_files(settings.preload_dir))
        pipeline.save()
        logger.info("Pre-loaded %d chunks from %s", len(pipeline.index), settings.preload_dir)
    return pipeline
