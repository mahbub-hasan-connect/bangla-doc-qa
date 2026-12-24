import numpy as np
import pytest

from bangla_doc_qa.config import Settings
from bangla_doc_qa.pipeline import RAGPipeline, parse_rewrite
from bangla_doc_qa.prompts import NOT_FOUND_MESSAGES
from bangla_doc_qa.schemas import Answer
from tests.conftest import SAMPLES, FakeEmbedder, FakeLLM


def test_answer_maps_citation_numbers_to_file_and_page(
    loaded_pipeline: RAGPipeline, fake_llm: FakeLLM
) -> None:
    contexts = loaded_pipeline.retrieve("CGPA eligible internship")
    fake_llm.reply = "The minimum CGPA is 2.75 [1]."
    answer = loaded_pipeline.ask("CGPA eligible internship")
    assert answer.found
    assert answer.citations[0].source == contexts[0].chunk.source
    assert answer.citations[0].page == contexts[0].chunk.page


def test_prompt_contains_numbered_sources(loaded_pipeline: RAGPipeline, fake_llm: FakeLLM) -> None:
    loaded_pipeline.ask("What is the stipend policy?")
    _, user_prompt = fake_llm.calls[-1]
    assert "[1] (source:" in user_prompt
    assert "Question: What is the stipend policy?" in user_prompt


def test_hallucinated_citation_numbers_are_dropped(
    loaded_pipeline: RAGPipeline, fake_llm: FakeLLM
) -> None:
    fake_llm.reply = "Answer [1][99]."
    answer = loaded_pipeline.ask("stipend")
    assert "[99]" not in answer.answer
    assert len(answer.citations) == 1


def test_not_found_reply_in_question_language(
    loaded_pipeline: RAGPipeline, fake_llm: FakeLLM
) -> None:
    fake_llm.reply = "NOT_FOUND"
    bn = loaded_pipeline.ask("হোস্টেলের ভাড়া কত?")
    en = loaded_pipeline.ask("What is the hostel rent?")
    assert not bn.found and bn.answer == NOT_FOUND_MESSAGES["bn"]
    assert not en.found and en.answer == NOT_FOUND_MESSAGES["en"]
    assert bn.citations == []


def test_empty_index_answers_not_found_without_calling_llm(
    pipeline: RAGPipeline, fake_llm: FakeLLM
) -> None:
    answer = pipeline.ask("anything?")
    assert not answer.found
    assert fake_llm.calls == []


def test_missing_llm_gives_clear_error(settings: Settings) -> None:
    p = RAGPipeline(settings, FakeEmbedder(), llm=None)
    p.add_pdf(SAMPLES / "internship_policy_en.pdf")
    with pytest.raises(RuntimeError, match="BDQA_LLM_API_KEY"):
        p.ask("stipend?")


def test_pipeline_persists_and_reloads(loaded_pipeline: RAGPipeline, settings: Settings) -> None:
    loaded_pipeline.save()
    fresh = RAGPipeline(settings, FakeEmbedder(), FakeLLM())
    assert fresh.load_if_exists()
    assert len(fresh.index) == len(loaded_pipeline.index)
    assert fresh.retriever.index is fresh.index


def test_ask_stream_yields_pieces_then_final_answer(
    loaded_pipeline: RAGPipeline, fake_llm: FakeLLM
) -> None:
    fake_llm.reply = "The minimum CGPA is 2.75 [1]."
    events = list(loaded_pipeline.ask_stream("CGPA eligible internship"))
    pieces = [e for e in events if isinstance(e, str)]
    final = events[-1]
    assert "".join(pieces) == fake_llm.reply
    assert isinstance(final, Answer) and final.found and final.citations


def test_banglish_question_is_rewritten_before_search(
    loaded_pipeline: RAGPipeline, fake_llm: FakeLLM
) -> None:
    fake_llm.rewrite_reply = "BN: পুনঃনিরীক্ষণের ফি কত?\nEN: What is the fee for re-checking results?"
    fake_llm.reply = "ফি ৩০০ টাকা [1]।"
    answer = loaded_pipeline.ask("punoniriikkhon er fee koto?")
    assert answer.language == "bn"
    assert answer.citations[0].source == "exam_notice_bn.pdf"
    assert answer.citations[0].page == 3
    _, prompt = fake_llm.calls[-1]
    assert "In Bangla: পুনঃনিরীক্ষণের ফি কত?" in prompt


def test_short_english_misread_as_banglish_stays_english(
    loaded_pipeline: RAGPipeline, fake_llm: FakeLLM
) -> None:
    fake_llm.rewrite_reply = "BN: পরীক্ষার ফি?\nEN: Exam fee?"
    fake_llm.reply = "The fee is 1,200 taka [1]."
    assert loaded_pipeline.ask("Exam fee?").language == "en"


def test_unparseable_rewrite_falls_back_to_original(
    loaded_pipeline: RAGPipeline, fake_llm: FakeLLM
) -> None:
    fake_llm.rewrite_reply = ""
    fake_llm.reply = "NOT_FOUND"
    assert loaded_pipeline.rewrite_banglish("kichu ekta") == ("", "")
    assert not loaded_pipeline.ask("kichu ekta").found


@pytest.mark.parametrize(
    "reply",
    [
        "BN: বাসা ছাড়ার নোটিশ?\nEN: Notice before leaving?",
        "**BN:** বাসা ছাড়ার নোটিশ?\n**EN:** Notice before leaving?",
        "- bn : বাসা ছাড়ার নোটিশ?\n- en : Notice before leaving?",
        "বাসা ছাড়ার নোটিশ?\nNotice before leaving?",
    ],
)
def test_parse_rewrite_tolerates_formatting(reply: str) -> None:
    assert parse_rewrite(reply) == ("বাসা ছাড়ার নোটিশ?", "Notice before leaving?")


def test_empty_llm_reply_is_not_reported_as_not_found(
    loaded_pipeline: RAGPipeline, fake_llm: FakeLLM
) -> None:
    fake_llm.reply = ""
    answer = loaded_pipeline.ask("What is the stipend policy?")
    assert not answer.found
    assert "empty reply" in answer.answer


def test_indexed_pdf_is_kept_for_download(pipeline: RAGPipeline) -> None:
    pipeline.add_pdf(SAMPLES / "exam_notice_bn.pdf")
    stored = pipeline.stored_documents()
    assert [p.name for p in stored] == ["exam_notice_bn.pdf"]
    assert stored[0].read_bytes() == (SAMPLES / "exam_notice_bn.pdf").read_bytes()


def test_document_path_cannot_escape_files_dir(pipeline: RAGPipeline) -> None:
    path = pipeline.document_path("../../secret.pdf")
    assert path.parent == pipeline.settings.files_dir


def test_backfill_copies_missing_originals(pipeline: RAGPipeline) -> None:
    pipeline.add_pdf(SAMPLES / "exam_notice_bn.pdf")
    pipeline.document_path("exam_notice_bn.pdf").unlink()
    pipeline.backfill_documents([SAMPLES])
    assert pipeline.document_path("exam_notice_bn.pdf").is_file()


def test_repeated_question_is_answered_from_cache(
    loaded_pipeline: RAGPipeline, fake_llm: FakeLLM
) -> None:
    fake_llm.reply = "No stipend [1]."
    first = loaded_pipeline.ask("Does the university pay a stipend?")
    calls = len(fake_llm.calls)
    again = list(loaded_pipeline.ask_stream("  does the university pay a STIPEND? "))
    assert len(fake_llm.calls) == calls
    assert again == [first]


def test_cache_is_cleared_when_documents_change(
    loaded_pipeline: RAGPipeline, fake_llm: FakeLLM
) -> None:
    fake_llm.reply = "No stipend [1]."
    loaded_pipeline.ask("Stipend?")
    calls = len(fake_llm.calls)
    loaded_pipeline.add_pdf(SAMPLES / "exam_notice_bn.pdf")
    loaded_pipeline.ask("Stipend?")
    assert len(fake_llm.calls) == calls + 1


def test_rewrite_uses_fast_model_and_falls_back_to_main(
    settings: Settings, fake_llm: FakeLLM
) -> None:
    class BrokenFast(FakeLLM):
        name = "broken-fast"

        def complete(self, system: str, user: str) -> str:
            raise RuntimeError("model not found")

    fake_llm.rewrite_reply = "BN: পরীক্ষা কবে?\nEN: When is the exam?"
    fast = FakeLLM(rewrite_reply="BN: পরীক্ষা কবে?\nEN: When is the exam? (fast)")
    p = RAGPipeline(settings, FakeEmbedder(), fake_llm, fast_llm=fast)
    assert p.rewrite_banglish("porikkha kobe")[1].endswith("(fast)")
    assert fake_llm.calls == []

    p = RAGPipeline(settings, FakeEmbedder(), fake_llm, fast_llm=BrokenFast())
    assert p.rewrite_banglish("porikkha kobe") == ("পরীক্ষা কবে?", "When is the exam?")


def test_factory_rebuilds_index_when_embedding_model_changes(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bangla_doc_qa import factory

    # An index built with one embedder...
    old = RAGPipeline(settings, FakeEmbedder(), FakeLLM())
    old.add_pdf(SAMPLES / "internship_policy_en.pdf")
    old.save()

    # ...then the app starts with a different one (e.g. switched to API embeddings).
    class NewEmbedder(FakeEmbedder):
        def __init__(self, **_: object) -> None:
            super().__init__()
            self.name = "api:new-model"

    monkeypatch.setattr(factory, "APIEmbedder", NewEmbedder)
    pipeline = factory.build_pipeline(settings, need_llm=False)
    assert pipeline.index.embedder.name == "api:new-model"
    assert pipeline.index.sources == ["internship_policy_en.pdf"]


class FlakyEmbedder(FakeEmbedder):
    """Works until `fail` is set, then behaves like an API that is rate-limited."""

    def __init__(self) -> None:
        super().__init__()
        self.fail = False
        self.embedded: list[str] = []

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        if self.fail:
            raise RuntimeError("429 rate limited")
        self.embedded.extend(texts)
        return super().embed_passages(texts)


def test_failed_reupload_keeps_every_document(settings: Settings) -> None:
    embedder = FlakyEmbedder()
    p = RAGPipeline(settings, embedder, FakeLLM())
    p.add_files(sorted(SAMPLES.glob("*.pdf")))
    before = [c.id for c in p.index.chunks]

    embedder.fail = True
    with pytest.raises(RuntimeError, match="429"):
        p.add_file(SAMPLES / "exam_notice_bn.pdf")
    p.save()  # the web app saves after every upload, even a failed one

    assert [c.id for c in p.index.chunks] == before
    fresh = RAGPipeline(settings, FakeEmbedder(), FakeLLM())
    assert fresh.load_if_exists()
    assert [c.id for c in fresh.index.chunks] == before


def test_reupload_embeds_only_the_new_file_and_search_still_works(settings: Settings) -> None:
    embedder = FlakyEmbedder()
    p = RAGPipeline(settings, embedder, FakeLLM())
    p.add_files(sorted(SAMPLES.glob("*.pdf")))
    total = len(p.index)

    embedder.embedded.clear()
    added = p.add_file(SAMPLES / "exam_notice_bn.pdf")

    assert len(embedder.embedded) == added
    assert len(p.index) == total
    # Each chunk must still line up with its own vector.
    for position, chunk in enumerate(p.index.chunks):
        assert p.index.search_vector(chunk.text, 1)[0][0] == position


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("When does the annual exam start?", "Write the answer in English"),
        ("পরীক্ষা কবে শুরু হবে?", "Write the answer in Bangla script"),
        ("porikkha kobe shuru hobe?", "Write the answer in Bangla script"),
    ],
)
def test_prompt_names_the_answer_language(
    loaded_pipeline: RAGPipeline, fake_llm: FakeLLM, question: str, expected: str
) -> None:
    fake_llm.rewrite_reply = "BN: পরীক্ষা কবে শুরু হবে?\nEN: When will the exam start?"
    loaded_pipeline.ask(question)
    assert expected in fake_llm.calls[-1][1]


def test_citation_markers_match_the_source_list(
    loaded_pipeline: RAGPipeline, fake_llm: FakeLLM
) -> None:
    contexts = loaded_pipeline.retrieve("stipend")
    fake_llm.reply = "First fact [3]. Second fact [১][3]."  # models also use Bangla digits
    answer = loaded_pipeline.ask("stipend")
    assert answer.answer == "First fact [1]. Second fact [2][1]."
    assert [c.snippet for c in answer.citations] == [
        contexts[2].chunk.text[:300],
        contexts[0].chunk.text[:300],
    ]
