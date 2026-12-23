"""Limits that keep a public demo inside the free API quota."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from bangla_doc_qa.api import create_app
from bangla_doc_qa.config import Settings
from bangla_doc_qa.pipeline import RAGPipeline
from bangla_doc_qa.ratelimit import QuestionLimits
from tests.conftest import SAMPLES, FakeEmbedder, FakeLLM


def test_daily_budget_is_shared_by_all_visitors() -> None:
    limits = QuestionLimits(per_minute=10, per_day=2)
    assert limits.check("a") is None
    assert limits.check("b") is None
    refused = limits.check("c")
    assert refused is not None
    assert "today" in refused


def test_per_visitor_limit_comes_first() -> None:
    limits = QuestionLimits(per_minute=1)
    assert limits.check("a") is None
    assert limits.check("a") == "Too many questions. Please wait a minute."
    assert limits.check("b") is None  # no daily limit set


def test_upload_problem_checks_size_and_count(settings: Settings) -> None:
    settings.max_upload_mb = 1
    settings.max_documents = 1
    pipeline = RAGPipeline(settings, FakeEmbedder(), FakeLLM("x"))
    assert pipeline.upload_problem("a.pdf", 2 * 1024 * 1024) == "File is larger than 1 MB."
    assert pipeline.upload_problem("a.pdf", 100) is None

    pipeline.add_file(SAMPLES / "exam_notice_bn.pdf")
    problem = pipeline.upload_problem("other.pdf", 100)
    assert problem is not None
    assert "at most 1 documents" in problem
    # Re-uploading a file that is already there replaces it, so it's allowed.
    assert pipeline.upload_problem("exam_notice_bn.pdf", 100) is None


@pytest.fixture
def small_client(settings: Settings) -> Iterator[TestClient]:
    settings.max_upload_mb = 1
    app = create_app(lambda: RAGPipeline(settings, FakeEmbedder(), FakeLLM("x")))
    with TestClient(app) as c:
        yield c


def test_api_refuses_big_upload(small_client: TestClient) -> None:
    big = b"%PDF-" + b"0" * (2 * 1024 * 1024)
    r = small_client.post("/documents", files={"file": ("big.pdf", big, "application/pdf")})
    assert r.status_code == 413
    assert "1 MB" in r.json()["detail"]
