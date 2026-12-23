from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from bangla_doc_qa.api import create_app
from bangla_doc_qa.config import Settings
from bangla_doc_qa.pipeline import RAGPipeline
from tests.conftest import SAMPLES, FakeEmbedder, FakeLLM


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    settings.max_questions_per_minute = 3
    llm = FakeLLM("Exam starts on 15 January [1].")
    app = create_app(lambda: RAGPipeline(settings, FakeEmbedder(), llm))
    with TestClient(app) as c:
        yield c


def test_upload_then_ask(client: TestClient) -> None:
    with (SAMPLES / "exam_notice_bn.pdf").open("rb") as f:
        r = client.post("/documents", files={"file": ("exam_notice_bn.pdf", f, "application/pdf")})
    assert r.status_code == 201
    assert r.json()["chunks_added"] > 0

    health = client.get("/health").json()
    assert health["documents"] == ["exam_notice_bn.pdf"]

    r = client.post("/ask", json={"question": "When does the exam start?"})
    assert r.status_code == 200
    body = r.json()
    assert body["found"] is True
    assert body["citations"][0]["source"] == "exam_notice_bn.pdf"


def test_rejects_non_pdf(client: TestClient) -> None:
    r = client.post("/documents", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_rejects_broken_pdf(client: TestClient) -> None:
    r = client.post("/documents", files={"file": ("bad.pdf", b"not a pdf", "application/pdf")})
    assert r.status_code == 422


def test_validates_question(client: TestClient) -> None:
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_rate_limit(client: TestClient) -> None:
    codes = [client.post("/ask", json={"question": "hi"}).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
