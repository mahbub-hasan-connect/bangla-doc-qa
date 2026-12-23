from pathlib import Path

import pytest

from bangla_doc_qa.index import HybridIndex
from bangla_doc_qa.pipeline import RAGPipeline
from bangla_doc_qa.retrieval import reciprocal_rank_fusion
from tests.conftest import FakeEmbedder


def test_rrf_rewards_items_ranked_well_by_both() -> None:
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60)
    order = [i for i, _ in fused]
    assert order[0] == 1  # rank 1 and 2
    assert order[1] == 3  # rank 3 and 1
    assert set(order) == {1, 2, 3, 4}
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


@pytest.mark.parametrize("mode", ["hybrid", "bm25", "vector"])
def test_finds_the_right_page(loaded_pipeline: RAGPipeline, mode: str) -> None:
    results = loaded_pipeline.retriever.retrieve("CGPA eligible internship", top_k=3, mode=mode)
    assert results[0].chunk.source == "internship_policy_en.pdf"
    assert results[0].chunk.page == 1


def test_bangla_keyword_query(loaded_pipeline: RAGPipeline) -> None:
    results = loaded_pipeline.retrieve("পুনঃনিরীক্ষণের ফি")
    assert (results[0].chunk.source, results[0].chunk.page) == ("exam_notice_bn.pdf", 3)


def test_reranker_reorders_candidates(loaded_pipeline: RAGPipeline) -> None:
    class PreferHoliday:
        def score(self, query: str, passages: list[str]) -> list[float]:
            return [1.0 if "Directorate" in p or "office hours" in p else 0.0 for p in passages]

    loaded_pipeline.retriever.reranker = PreferHoliday()
    results = loaded_pipeline.retriever.retrieve("office hours", top_k=2)
    assert results[0].retriever == "reranker"
    assert results[0].chunk.source == "holiday_circular_bilingual.pdf"


def test_empty_index_returns_nothing() -> None:
    index = HybridIndex(FakeEmbedder())
    assert index.search_bm25("anything", 5) == []
    assert index.search_vector("anything", 5) == []


def test_save_and_load_round_trip(loaded_pipeline: RAGPipeline, tmp_path: Path) -> None:
    loaded_pipeline.index.save(tmp_path)
    restored = HybridIndex.load(tmp_path, FakeEmbedder())
    assert len(restored) == len(loaded_pipeline.index)
    before = loaded_pipeline.index.search_bm25("stipend", 3)
    assert restored.search_bm25("stipend", 3) == before


def test_load_refuses_a_different_embedding_model(
    loaded_pipeline: RAGPipeline, tmp_path: Path
) -> None:
    loaded_pipeline.index.save(tmp_path)
    other = FakeEmbedder()
    other.name = "another-model"
    with pytest.raises(ValueError, match="Re-run ingestion"):
        HybridIndex.load(tmp_path, other)


def test_re_adding_a_file_replaces_it(loaded_pipeline: RAGPipeline) -> None:
    before = len(loaded_pipeline.index)
    from tests.conftest import SAMPLES

    loaded_pipeline.add_pdf(SAMPLES / "exam_notice_bn.pdf")
    assert len(loaded_pipeline.index) == before
    assert loaded_pipeline.index.remove_source("exam_notice_bn.pdf") > 0
    assert "exam_notice_bn.pdf" not in loaded_pipeline.index.sources
