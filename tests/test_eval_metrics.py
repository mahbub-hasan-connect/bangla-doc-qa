"""The evaluation's own maths: if these are wrong, every number in the README is."""

from pathlib import Path

import pytest

from bangla_doc_qa.evaluation import (
    ABLATION,
    QuestionAnswer,
    QuestionRetrieval,
    RetrievalReport,
    average_precision,
    compare,
    contains_key_phrases,
    evaluate_retrieval,
    load_eval_set,
    markdown_report,
    mcnemar_exact,
    radar_svg,
    summarize_answers,
    token_f1,
    update_readme,
)
from bangla_doc_qa.pipeline import RAGPipeline
from tests.conftest import EVAL_FILE, FakeLLM


def test_key_phrases_fold_digits_commas_and_alternatives() -> None:
    assert contains_key_phrases("ফি ১,২০০ টাকা [1]", ["1200"])
    assert contains_key_phrases("The fee is 1,200 taka", ["১,২০০ | ১২০০"])
    assert contains_key_phrases("8 AM to 3 PM", ["8 am", "3 pm"])
    assert not contains_key_phrases("8 AM to 4 PM", ["8 am", "3 pm"])
    assert contains_key_phrases("anything", [])


def test_token_f1() -> None:
    assert token_f1("৩০০ টাকা", "৩০০ টাকা") == 1.0
    assert token_f1("totally different", "৩০০ টাকা") == 0.0
    # Half the predicted words are right, all reference words are found: F1 = 2/3.
    assert token_f1("300 taka per subject [1]", "300 taka") == pytest.approx(2 / 3)


def test_average_precision() -> None:
    assert average_precision({("a", 1)}, [("b", 1), ("a", 1)]) == 0.5
    two = {("a", 1), ("a", 2)}
    assert average_precision(two, [("a", 1), ("x", 1), ("a", 2)]) == pytest.approx((1 + 2 / 3) / 2)
    assert average_precision({("a", 1)}, [("b", 1)]) == 0.0


def test_mcnemar_exact() -> None:
    # No disagreements: no evidence of a difference.
    assert mcnemar_exact([True, False], [True, False]) == (0, 0, 1.0)
    # 10 disagreements, all in A's favour: p = 2 * 0.5**10.
    a, b = [True] * 10, [False] * 10
    only_a, only_b, p = mcnemar_exact(a, b)
    assert (only_a, only_b) == (10, 0)
    assert p == pytest.approx(2 / 1024)
    # An even split is exactly what chance predicts.
    assert mcnemar_exact([True, False], [False, True])[2] == 1.0


def _report(name: str, ranks: list[int | None], tags: list[str] | None = None) -> RetrievalReport:
    rows = [QuestionRetrieval(id=str(i), tags=tags or ["bn"], rank=r) for i, r in enumerate(ranks)]
    n = len(rows)
    return RetrievalReport(
        config=name,
        questions=n,
        recall={k: sum(r is not None and r <= k for r in ranks) / n for k in (1, 3, 5)},
        precision={1: 0.5, 3: 0.2, 5: 0.1},
        mrr=0.5,
        map=0.5,
        per_question=rows,
    )


def test_compare_counts_disagreements() -> None:
    a = _report("A", [1, 1, 1, 2])
    b = _report("B", [2, 2, 1, 1])
    result = compare(a, b, k=1)
    assert (result.only_a, result.only_b) == (2, 1)


def test_confusion_matrix() -> None:
    def row(answerable: bool, found: bool, correct: bool = False) -> QuestionAnswer:
        return QuestionAnswer(
            id="x",
            tags=[],
            answerable=answerable,
            found=found,
            correct=correct,
            cited=correct,
            f1=1.0 if correct else 0.0,
            answer="",
        )

    report = summarize_answers(
        [
            row(True, True, True),
            row(True, True),
            row(True, False),
            row(False, False),
            row(False, True),
        ]
    )
    assert report.answerable_answered == 2
    assert report.answerable_not_found == 1
    assert report.unanswerable_not_found == 1
    assert report.unanswerable_answered == 1
    assert report.accuracy == pytest.approx(1 / 3)
    assert report.overall_accuracy == pytest.approx(2 / 5)
    assert report.not_found_precision == 0.5
    assert report.not_found_recall == 0.5


def test_rewrite_setup_uses_the_banglish_rewrite(
    loaded_pipeline: RAGPipeline, fake_llm: FakeLLM
) -> None:
    fake_llm.rewrite_reply = "BN: পরীক্ষা কবে শুরু হবে?\nEN: When does the exam start?"
    items = [i for i in load_eval_set(EVAL_FILE) if "banglish" in i.tags][:3]
    report = evaluate_retrieval(loaded_pipeline, items, ABLATION[3])
    assert report.questions == 3
    assert fake_llm.calls  # the rewrite asked the LLM


def test_report_chart_and_readme(tmp_path: Path) -> None:
    reports = [_report(c.name, [1, 2, None, 4], ["banglish"]) for c in ABLATION]
    svg = radar_svg(reports)
    assert svg.startswith("<svg") and svg.count("<polygon") == 4 + len(reports)
    text = markdown_report(
        reports,
        [compare(reports[2], reports[0])],
        None,
        total_questions=4,
        chart_path="eval/results/radar.svg",
        settings_note="test",
    )
    assert "Recall@1" in text and "McNemar" in text and "Banglish (4)" in text

    readme = tmp_path / "README.md"
    readme.write_text("top\n<!-- eval:start -->\nold\n<!-- eval:end -->\nbottom\n", "utf-8")
    assert update_readme(readme, "NEW")
    assert readme.read_text("utf-8") == "top\n<!-- eval:start -->\nNEW\n<!-- eval:end -->\nbottom\n"
    plain = tmp_path / "plain.md"
    plain.write_text("no markers", "utf-8")
    assert not update_readme(plain, "x")


def test_eval_command_writes_report_chart_and_readme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loaded_pipeline: RAGPipeline
) -> None:
    from typer.testing import CliRunner

    from bangla_doc_qa import cli, factory

    monkeypatch.setattr(factory, "build_pipeline", lambda *a, **k: loaded_pipeline)
    monkeypatch.chdir(tmp_path)
    Path("README.md").write_text("<!-- eval:start -->\n<!-- eval:end -->\n", "utf-8")
    out = tmp_path / "results"
    result = CliRunner().invoke(
        cli.app,
        [
            "eval",
            "--eval-file",
            str(EVAL_FILE),
            "--answers",
            "--delay",
            "0",
            "--out",
            str(out),
            "--update-readme",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / "radar.svg").read_text("utf-8").startswith("<svg")
    assert "McNemar" in (out / "report.md").read_text("utf-8")
    assert "Hybrid + Banglish rewrite" in Path("README.md").read_text("utf-8")
