"""Plain data types shared across the package.

Pydantic models give us validation and free JSON (de)serialisation, which the
index files and the FastAPI responses both rely on.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Page(BaseModel):
    """The text of one PDF page."""

    source: str = Field(description="File name of the PDF.")
    page: int = Field(ge=1, description="1-based page number, as a reader would cite it.")
    text: str


class Chunk(BaseModel):
    """A piece of a page that is small enough to embed and to show to the LLM."""

    id: str
    source: str
    page: int
    text: str


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    retriever: str = Field(description="Which step produced the final score, e.g. 'rrf'.")


class Citation(BaseModel):
    source: str
    page: int
    snippet: str


class Answer(BaseModel):
    question: str
    answer: str
    found: bool = Field(description="False when the documents do not contain the answer.")
    citations: list[Citation]
    language: str = Field(description="'bn' or 'en', the language of the question.")
