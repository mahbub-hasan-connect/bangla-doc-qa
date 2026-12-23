from pathlib import Path

import pytest

from bangla_doc_qa.evaluation import (
    ABLATION,
    evaluate_answers,
    evaluate_retrieval,
    first_hit_rank,
    load_eval_set,
    retrieval_table,
)
from bangla_doc_qa.pipeline import RAGPipeline
from bangla_doc_qa.ratelimit import RateLimiter
from bangla_doc_qa.schemas import Answer, Chunk, Citation, RetrievedChunk
from bangla_doc_qa.ui import format_answer
from tests.conftest import EVAL_FILE, FakeLLM


def test_eval_set_is_valid() -> None:
    items = load_eval_set(EVAL_FILE)
    assert len(items) >= 80  # enough for McNemar's test to detect real differences
    assert len({i.id for i in items}) == len(items)
    assert all(i.source and i.page for i in items if i.answerable)
    assert any(not i.answerable for i in items)


def test_first_hit_rank() -> None:
    items = load_eval_set(EVAL_FILE)
    item = items[0]
    wrong = RetrievedChunk(
        chunk=Chunk(id="x", source="o.pdf", page=1, text=""), score=1, retriever="t"
    )
    right = RetrievedChunk(
        chunk=Chunk(id="y", source=item.source or "", page=item.page or 0, text=""),
        score=1,
        retriever="t",
    )
    assert first_hit_rank(item, [wrong, right]) == 2
    assert first_hit_rank(item, [wrong]) is None


def test_retrieval_metrics_on_sample_corpus(loaded_pipeline: RAGPipeline) -> None:
    items = load_eval_set(EVAL_FILE)
    report = evaluate_retrieval(loaded_pipeline, items, ABLATION[0])
    assert report.questions == sum(1 for i in items if i.answerable)
    assert 0 <= report.recall[1] <= report.recall[3] <= report.recall[5] <= 1
    assert report.recall[5] > 0.3  # BM25 alone finds most same-language questions
    assert report.precision[3] <= 1 / 3 + 1e-9  # one relevant page per question
    assert abs(report.map - report.mrr) < 1e-9  # equal with one relevant page
    assert "| BM25 only |" in retrieval_table([report])


def test_answer_metrics_count_not_found(loaded_pipeline: RAGPipeline, fake_llm: FakeLLM) -> None:
    fake_llm.reply = "NOT_FOUND"
    items = load_eval_set(EVAL_FILE)
    report = evaluate_answers(loaded_pipeline, items)
    assert report.not_found_recall == 1.0
    assert report.accuracy == 0.0
    assert report.unanswerable_not_found == report.unanswerable
    assert report.answerable_not_found == report.answerable


def test_rate_limiter_window() -> None:
    limiter = RateLimiter(max_calls=2, period_seconds=60)
    assert limiter.allow("a", now=0)
    assert limiter.allow("a", now=1)
    assert not limiter.allow("a", now=2)
    assert limiter.allow("b", now=2)  # separate key
    assert limiter.allow("a", now=61)  # window moved on


def test_format_answer_lists_sources() -> None:
    answer = Answer(
        question="q",
        answer="উত্তর [1]",
        found=True,
        citations=[Citation(source="a.pdf", page=3, snippet="...")],
        language="bn",
    )
    out = format_answer(answer)
    assert "সূত্র" in out and "`a.pdf`, page 3" in out
    linked = format_answer(answer, lambda source, page: f"/f/{source}#page={page}")
    assert "[a.pdf, page 3](/f/a.pdf#page=3)" in linked


def test_reasoning_effort_defaults_to_minimal_only_for_gemini() -> None:
    from bangla_doc_qa.config import Settings
    from bangla_doc_qa.llm import OpenAICompatibleChat

    gemini = Settings(_env_file=None)  # type: ignore[call-arg]
    groq = Settings(_env_file=None, llm_base_url="https://api.groq.com/openai/v1")  # type: ignore[call-arg]
    assert gemini.effective_reasoning_effort == "low"
    assert groq.effective_reasoning_effort is None

    chat = OpenAICompatibleChat(base_url="http://x", model="m", api_key="k")
    assert "reasoning_effort" not in chat._params("s", "u")
    chat = OpenAICompatibleChat(base_url="http://x", model="m", api_key="k", reasoning_effort="low")
    assert chat._params("s", "u")["reasoning_effort"] == "low"


def test_llm_retries_without_reasoning_effort_after_400() -> None:
    import httpx2 as httpx  # the HTTP client the openai SDK uses
    from openai import BadRequestError

    from bangla_doc_qa.llm import OpenAICompatibleChat

    chat = OpenAICompatibleChat(
        base_url="http://x", model="m", api_key="k", reasoning_effort="minimal"
    )
    seen: list[dict[str, object]] = []

    class Message:
        content = "ok"

    class Choice:
        message = Message()
        finish_reason = "stop"

    class Response:
        choices = (Choice(),)

    def fake_create(**params: object) -> Response:
        seen.append(params)
        if "reasoning_effort" in params:
            request = httpx.Request("POST", "http://x")
            response = httpx.Response(400, request=request, text='{"error": "bad effort"}')
            raise BadRequestError("Error code: 400", response=response, body=None)
        return Response()

    chat._client.chat.completions.create = fake_create  # type: ignore[method-assign, assignment]
    assert chat.complete("s", "u") == "ok"
    assert "reasoning_effort" in seen[0] and "reasoning_effort" not in seen[1]
    assert chat.complete("s", "u") == "ok"
    assert len(seen) == 3  # stays off: no failing call the second time


def test_fast_model_defaults() -> None:
    from bangla_doc_qa.config import Settings

    gemini = Settings(_env_file=None)  # type: ignore[call-arg]
    assert gemini.effective_fast_model == "gemini-3.5-flash-lite"
    same = Settings(_env_file=None, llm_fast_model=gemini.llm_model)  # type: ignore[call-arg]
    assert same.effective_fast_model is None
    groq = Settings(_env_file=None, llm_base_url="https://api.groq.com/openai/v1")  # type: ignore[call-arg]
    assert groq.effective_fast_model == "llama-3.1-8b-instant"


def test_api_embedder_batches_orders_and_normalises() -> None:
    import numpy as np

    from bangla_doc_qa.embeddings import APIEmbedder

    emb = APIEmbedder(base_url="http://x", model="gemini-embedding-001", api_key="k", batch_size=2)
    calls: list[list[str]] = []

    class Item:
        def __init__(self, index: int, embedding: list[float]) -> None:
            self.index, self.embedding = index, embedding

    class Response:
        def __init__(self, data: list[Item]) -> None:
            self.data = data

    def fake_create(model: str, input: list[str]) -> Response:
        calls.append(input)
        items = [Item(i, [float(len(t)), 0.0]) for i, t in enumerate(input)]
        return Response(list(reversed(items)))  # out of order on purpose

    emb._client.embeddings.create = fake_create  # type: ignore[method-assign, assignment]
    vectors = emb.embed_passages(["a", "bb", "ccc"])
    assert calls == [["a", "bb"], ["ccc"]]
    assert vectors.shape == (3, 2)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert emb.name == "api:gemini-embedding-001"


def test_embedding_backend_defaults() -> None:
    from bangla_doc_qa.config import Settings

    assert Settings(_env_file=None).effective_embedding_backend == "api"  # type: ignore[call-arg]
    groq = Settings(_env_file=None, llm_base_url="https://api.groq.com/openai/v1")  # type: ignore[call-arg]
    assert groq.effective_embedding_backend == "local"


def test_api_embedder_handles_missing_index() -> None:
    from bangla_doc_qa.embeddings import APIEmbedder

    emb = APIEmbedder(base_url="http://x", model="m", api_key="k")

    class Item:
        def __init__(self, embedding: list[float]) -> None:
            self.index, self.embedding = None, embedding  # what Gemini returns

    class Response:
        def __init__(self, data: list[Item]) -> None:
            self.data = data

    def fake_create(model: str, input: list[str]) -> Response:
        return Response([Item([float(len(t)), 1.0]) for t in input])

    emb._client.embeddings.create = fake_create  # type: ignore[method-assign, assignment]
    vectors = emb.embed_passages(["a", "bbbb"])
    assert vectors[1][0] > vectors[0][0]  # order kept


def test_llm_switches_to_fallback_model_when_busy() -> None:
    import httpx2 as httpx
    from openai import InternalServerError, RateLimitError

    from bangla_doc_qa.llm import OpenAICompatibleChat, friendly_error

    chat = OpenAICompatibleChat(
        base_url="http://x", model="big", api_key="k", fallback_model="small"
    )
    models: list[object] = []

    class Message:
        content = "ok"

    class Choice:
        message = Message()
        finish_reason = "stop"

    class Response:
        choices = (Choice(),)

    def fake_create(**params: object) -> Response:
        models.append(params["model"])
        if params["model"] == "big":
            request = httpx.Request("POST", "http://x")
            raise InternalServerError(
                "Error code: 503", response=httpx.Response(503, request=request), body=None
            )
        return Response()

    chat._client.chat.completions.create = fake_create  # type: ignore[method-assign, assignment]
    assert chat.complete("s", "u") == "ok"
    assert models == ["big", "small"]

    request = httpx.Request("POST", "http://x")
    busy = RateLimitError("429", response=httpx.Response(429, request=request), body=None)
    assert "এক মিনিট" in friendly_error(busy, "bn")
    assert "try again" in friendly_error(busy, "en")


def test_groq_mode_uses_gemini_only_for_embeddings_and_ocr() -> None:
    from pydantic import SecretStr

    from bangla_doc_qa.config import GEMINI_BASE_URL, Settings

    s = Settings(  # type: ignore[call-arg]
        _env_file=None,
        llm_base_url="https://api.groq.com/openai/v1",
        llm_model="openai/gpt-oss-120b",
        llm_api_key=SecretStr("groq-key"),
        google_api_key=SecretStr("google-key"),
    )
    assert s.effective_google_key == "google-key"
    assert s.effective_embedding_backend == "api"
    assert s.effective_ocr_model == "gemini-3.8-flash"
    assert s.effective_fast_model == "llama-3.1-8b-instant"
    assert s.effective_reasoning_effort == "low"  # gpt-oss reasons; keep it short
    assert s.google_base_url == GEMINI_BASE_URL

    gemini = Settings(_env_file=None, llm_api_key=SecretStr("gemini-key"))  # type: ignore[call-arg]
    assert gemini.effective_google_key == "gemini-key"


def test_dotenv_wins_over_environment_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bangla_doc_qa.config import Settings, overridden_env_vars

    (tmp_path / ".env").write_text(
        "BDQA_LLM_BASE_URL=https://api.groq.com/openai/v1\nBDQA_LLM_MODEL=openai/gpt-oss-120b\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BDQA_LLM_MODEL", "gemini-3.8-flash")  # a forgotten old variable
    settings = Settings()
    assert settings.llm_model == "openai/gpt-oss-120b"
    assert settings.effective_reasoning_effort == "low"
    assert overridden_env_vars() == ["BDQA_LLM_MODEL"]
    assert "key MISSING" in settings.describe() or "key set" in settings.describe()
