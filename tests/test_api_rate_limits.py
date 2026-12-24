"""Uploads wait out the provider's rate limit; questions fail fast. No real API calls."""

import time

import httpx2
import pytest
from openai import RateLimitError
from openai.types import CreateEmbeddingResponse

from bangla_doc_qa import ratelimit
from bangla_doc_qa.embeddings import APIEmbedder


class LimitedEmbeddings:
    """Accepts `free` texts, then answers 429 until a wait "resets" the minute."""

    def __init__(self, free: int = 100) -> None:
        self.free = self.left = free
        self.embedded = 0
        self.message = "429"

    def create(self, *, model: str, input: list[str]) -> CreateEmbeddingResponse:
        if len(input) > self.left:
            request = httpx2.Request("POST", "https://example.test")
            raise RateLimitError(
                self.message, response=httpx2.Response(429, request=request), body=None
            )
        self.left -= len(input)
        self.embedded += len(input)
        data = [
            {"object": "embedding", "index": i, "embedding": [1.0, 0.0]} for i in range(len(input))
        ]
        usage = {"prompt_tokens": 0, "total_tokens": 0}
        return CreateEmbeddingResponse.model_validate(
            {"object": "list", "model": model, "data": data, "usage": usage}
        )


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> tuple[APIEmbedder, LimitedEmbeddings, list[float]]:
    embedder = APIEmbedder(base_url="https://example.test", model="m", api_key="x")
    fake = LimitedEmbeddings()
    monkeypatch.setattr(embedder._client, "embeddings", fake)
    waits: list[float] = []

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) % 2 == 0:  # the first wait is too short, the second is enough
            fake.left = fake.free

    monkeypatch.setattr(time, "sleep", sleep)
    return embedder, fake, waits


def test_large_upload_waits_and_embeds_each_passage_once(
    api: tuple[APIEmbedder, LimitedEmbeddings, list[float]],
) -> None:
    embedder, fake, waits = api
    vectors = embedder.embed_passages([f"passage {i}" for i in range(182)])
    assert vectors.shape == (182, 2)
    assert fake.embedded == 182
    assert waits == [10.0, 20.0]


def test_upload_gives_up_when_the_limit_does_not_reset(
    api: tuple[APIEmbedder, LimitedEmbeddings, list[float]],
) -> None:
    embedder, fake, waits = api
    fake.free = fake.left = 0
    with pytest.raises(RateLimitError):
        embedder.embed_passages(["one"])
    assert waits == list(ratelimit.UPLOAD_WAITS)


def test_question_fails_fast(
    api: tuple[APIEmbedder, LimitedEmbeddings, list[float]],
) -> None:
    embedder, fake, waits = api
    fake.left = 0
    with pytest.raises(RateLimitError):
        embedder.embed_queries(["question"])
    assert waits == []


def test_used_up_daily_quota_fails_without_waiting(
    api: tuple[APIEmbedder, LimitedEmbeddings, list[float]],
) -> None:
    embedder, fake, waits = api
    fake.left = 0
    fake.message = "Embed content requests per day limit exceeded on Free Tier."
    with pytest.raises(RateLimitError):
        embedder.embed_passages(["one"])
    assert waits == []
