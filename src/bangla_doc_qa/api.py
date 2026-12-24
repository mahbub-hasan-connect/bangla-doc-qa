"""REST API with FastAPI. Run with `bdqa serve` and open http://localhost:8000/docs."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from bangla_doc_qa import __version__
from bangla_doc_qa.ingest import is_supported
from bangla_doc_qa.pipeline import RAGPipeline
from bangla_doc_qa.ratelimit import QuestionLimits
from bangla_doc_qa.schemas import Answer


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000, examples=["পরীক্ষা কবে শুরু হবে?"])


class UploadResponse(BaseModel):
    source: str
    chunks_added: int


class Health(BaseModel):
    status: str
    version: str
    chunks: int
    documents: list[str]


def get_pipeline(request: Request) -> RAGPipeline:
    """FastAPI dependency: the pipeline created at startup."""
    pipeline: RAGPipeline = request.app.state.pipeline
    return pipeline


# Declared at module level: FastAPI resolves annotations by name, so a type alias
# defined inside create_app() would not be found.
PipelineDep = Annotated[RAGPipeline, Depends(get_pipeline)]


def create_app(pipeline_factory: Callable[[], RAGPipeline]) -> FastAPI:
    """Build the app. Taking a factory lets tests inject a pipeline with fake models."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        pipeline = pipeline_factory()
        app.state.pipeline = pipeline
        settings = pipeline.settings
        app.state.limits = QuestionLimits(
            settings.max_questions_per_minute, settings.max_questions_per_day
        )
        yield

    app = FastAPI(title="Bangla-English Document Q&A", version=__version__, lifespan=lifespan)

    @app.get("/health")
    def health(pipeline: PipelineDep) -> Health:
        return Health(
            status="ok",
            version=__version__,
            chunks=len(pipeline.index),
            documents=pipeline.index.sources,
        )

    @app.post("/documents", status_code=201)
    async def upload(file: UploadFile, pipeline: PipelineDep) -> UploadResponse:
        name = Path(file.filename or "upload.pdf").name
        if not is_supported(name):
            raise HTTPException(415, "Supported files: PDF, PNG, JPG, WEBP.")
        data = await file.read()
        problem = pipeline.upload_problem(name, len(data))
        if problem:
            raise HTTPException(413, problem)
        # Parse in memory: no temporary file, so nothing to clean up (or to leave
        # locked on Windows) when the PDF is broken.
        try:
            # In a thread: a large PDF can wait on the API rate limit for minutes, and
            # other requests must still be answered.
            added = await run_in_threadpool(pipeline.add_file_bytes, data, source_name=name)
        except Exception as exc:  # pymupdf and the OCR call raise several types
            raise HTTPException(422, f"Could not read file: {exc}") from exc
        pipeline.save()
        return UploadResponse(source=name, chunks_added=added)

    @app.post("/ask")
    def ask(body: AskRequest, request: Request, pipeline: PipelineDep) -> Answer:
        client = request.client.host if request.client else "unknown"
        refused = request.app.state.limits.check(client)
        if refused:
            raise HTTPException(429, refused)
        return pipeline.ask(body.question)

    return app


def default_app() -> FastAPI:
    """Entry point for `uvicorn bangla_doc_qa.api:default_app --factory`."""
    from bangla_doc_qa.factory import build_pipeline

    return create_app(build_pipeline)
