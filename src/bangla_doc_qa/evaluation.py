"""Measure retrieval and answer quality on a labelled question set.

Each line of the eval file is a JSON object:

    {"id": "bn01", "question": "...", "source": "file.pdf", "page": 2,
     "answer_contains": ["১৫ জানুয়ারি | 15 January"], "reference": "...",
     "answerable": true, "tags": ["bn"]}

`answer_contains` lists key phrases that a correct answer must contain; " | "
separates accepted alternatives. `reference` is a short model answer for token F1.

Retrieval metrics (no answer generation needed, so they are cheap to run), at the
level of pages, because a citation points to a page:
* Recall@k: share of the relevant pages found in the top k pages. Each question
  here has one relevant page, so this is also the "hit rate".
* Precision@k: share of the top k pages that are relevant. With one relevant
  page it can be at most 1/k, so compare it between setups, not against 1.0.
* MRR: 1/rank of the first relevant page, averaged.
* MAP@10: mean average precision over the top 10 pages. With one relevant page
  per question it equals MRR; it differs once a question has several.

Answer metrics (need the LLM):
* Accuracy: the answer contains every key phrase.
* Token F1: word overlap with the reference answer (as in SQuAD). Generated answers
  are longer than the references, so F1 is lower than accuracy by design.
* Citation accuracy: the answer cites the correct page.
* Confusion matrix and "not found" precision, recall and F1: does the app say
  "not found" for exactly the questions the documents can't answer?

Ablation: the same questions through BM25 only, vector only, hybrid, and hybrid
with the Banglish rewrite. McNemar's exact test says whether the difference
between two setups is bigger than chance on this many questions.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

from bangla_doc_qa.pipeline import RAGPipeline
from bangla_doc_qa.schemas import RetrievedChunk
from bangla_doc_qa.text import detect_language, normalize, tokenize

logger = logging.getLogger(__name__)

KS = (1, 3, 5)
MAX_PAGES = 10


class EvalItem(BaseModel):
    id: str
    question: str
    source: str | None = None
    page: int | None = None
    answer_contains: list[str] = Field(default_factory=list)
    reference: str = ""
    answerable: bool = True
    tags: list[str] = Field(default_factory=list)


class Config(BaseModel):
    """One retrieval setup in the ablation."""

    name: str
    mode: str  # "bm25", "vector" or "hybrid"
    rewrite: bool = False


ABLATION = [
    Config(name="BM25 only", mode="bm25"),
    Config(name="Vector only", mode="vector"),
    Config(name="Hybrid (RRF)", mode="hybrid"),
    Config(name="Hybrid + Banglish rewrite", mode="hybrid", rewrite=True),
]


# ---------------------------------------------------------------- loading


def load_eval_set(path: str | Path) -> list[EvalItem]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [EvalItem.model_validate_json(line) for line in lines if line.strip()]


# ---------------------------------------------------------------- retrieval

Page = tuple[str, int]


class QuestionRetrieval(BaseModel):
    id: str
    tags: list[str]
    rank: int | None  # rank of the correct page, None if not in the top MAX_PAGES


class RetrievalReport(BaseModel):
    config: str
    questions: int
    recall: dict[int, float]
    precision: dict[int, float]
    mrr: float
    map: float
    per_question: list[QuestionRetrieval]

    def hits(self, k: int) -> list[bool]:
        return [q.rank is not None and q.rank <= k for q in self.per_question]

    def recall_for(self, tag: str, k: int = 3) -> float | None:
        rows = [q for q in self.per_question if tag in q.tags]
        if not rows:
            return None
        return sum(q.rank is not None and q.rank <= k for q in rows) / len(rows)


def ranked_pages(results: list[RetrievedChunk]) -> list[Page]:
    """Distinct (file, page) pairs in the order their first chunk appears."""
    return list(dict.fromkeys((r.chunk.source, r.chunk.page) for r in results))


def first_hit_rank(item: EvalItem, results: list[RetrievedChunk]) -> int | None:
    pages = ranked_pages(results)
    target = (item.source or "", item.page or 0)
    return pages.index(target) + 1 if target in pages else None


def average_precision(relevant: set[Page], ranked: list[Page]) -> float:
    hits, total = 0, 0.0
    for i, page in enumerate(ranked, start=1):
        if page in relevant:
            hits += 1
            total += hits / i
    return total / len(relevant) if relevant else 0.0


def evaluate_retrieval(
    pipeline: RAGPipeline, items: list[EvalItem], config: Config = ABLATION[2]
) -> RetrievalReport:
    labelled = [i for i in items if i.answerable and i.source and i.page]
    rows: list[QuestionRetrieval] = []
    precision = dict.fromkeys(KS, 0.0)
    ap_total = 0.0
    queries = [
        pipeline.prepare_query(i.question, detect_language(i.question), rewrite=True)[0]
        if config.rewrite
        else i.question
        for i in labelled
    ]
    if config.mode != "bm25":
        # One batched embedding call up front (the API embedder caches the vectors),
        # instead of ~80 single calls that would hit the free tier's rate limit.
        pipeline.index.embedder.embed_queries(queries)
    for item, query in zip(labelled, queries, strict=True):
        # Ask for plenty of chunks: several can come from the same page.
        results = pipeline.retriever.retrieve(query, top_k=MAX_PAGES * 2, mode=config.mode)
        pages = ranked_pages(results)[:MAX_PAGES]
        relevant = {(item.source or "", item.page or 0)}
        for k in KS:
            precision[k] += len(relevant & set(pages[:k])) / k
        ap_total += average_precision(relevant, pages)
        rank = pages.index(next(iter(relevant))) + 1 if relevant <= set(pages) else None
        rows.append(QuestionRetrieval(id=item.id, tags=item.tags, rank=rank))

    n = max(len(labelled), 1)
    return RetrievalReport(
        config=config.name,
        questions=len(labelled),
        recall={k: sum(r.rank is not None and r.rank <= k for r in rows) / n for k in KS},
        precision={k: v / n for k, v in precision.items()},
        mrr=sum(1 / r.rank for r in rows if r.rank) / n,
        map=ap_total / n,
        per_question=rows,
    )


# ---------------------------------------------------------------- statistics


class McNemarResult(BaseModel):
    a: str
    b: str
    only_a: int  # questions A got right and B got wrong
    only_b: int
    p_value: float


def mcnemar_exact(a_correct: list[bool], b_correct: list[bool]) -> tuple[int, int, float]:
    """McNemar's exact test on paired yes/no outcomes.

    Only the questions where the two setups disagree carry information. Under
    "no real difference", each disagreement is a coin flip, so we use the
    two-sided binomial test. The exact version suits small samples like ours.
    """
    only_a = sum(a and not b for a, b in zip(a_correct, b_correct, strict=True))
    only_b = sum(b and not a for a, b in zip(a_correct, b_correct, strict=True))
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return only_a, only_b, min(1.0, 2 * tail)


def compare(a: RetrievalReport, b: RetrievalReport, k: int = 3) -> McNemarResult:
    only_a, only_b, p = mcnemar_exact(a.hits(k), b.hits(k))
    return McNemarResult(a=a.config, b=b.config, only_a=only_a, only_b=only_b, p_value=p)


# ---------------------------------------------------------------- answers

_BN_TO_ASCII = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3})")
_CITATION = re.compile(r"\[\d+\]")


def fold(text: str) -> str:
    """Normalize for matching: Bangla digits to ASCII, no thousands commas, lowercase."""
    text = normalize(text).translate(_BN_TO_ASCII).lower()
    return _THOUSANDS.sub("", text)


def contains_key_phrases(answer: str, phrases: list[str]) -> bool:
    text = fold(answer)
    return all(any(fold(alt.strip()) in text for alt in p.split("|")) for p in phrases)


def token_f1(prediction: str, reference: str) -> float:
    pred = tokenize(fold(_CITATION.sub("", prediction)), remove_stopwords=False)
    ref = tokenize(fold(reference), remove_stopwords=False)
    if not pred or not ref:
        return float(pred == ref)
    common = 0
    remaining = list(ref)
    for token in pred:
        if token in remaining:
            remaining.remove(token)
            common += 1
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


class QuestionAnswer(BaseModel):
    id: str
    tags: list[str]
    answerable: bool
    found: bool
    correct: bool
    cited: bool
    f1: float
    answer: str
    error: str | None = None


class AnswerReport(BaseModel):
    answerable: int
    unanswerable: int
    accuracy: float  # answerable questions answered correctly
    overall_accuracy: float  # all questions: correct answer, or correct "not found"
    citation_accuracy: float
    mean_f1: float
    # Confusion matrix. Rows: truth; columns: what the app did.
    answerable_answered: int
    answerable_not_found: int
    unanswerable_answered: int
    unanswerable_not_found: int
    not_found_precision: float
    not_found_recall: float
    not_found_f1: float
    errors: int
    per_question: list[QuestionAnswer]

    @property
    def failures(self) -> list[str]:
        return [
            f"{q.id}: {q.error or q.answer[:120]}"
            for q in self.per_question
            if (q.answerable and not q.correct) or (not q.answerable and q.found)
        ]


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def evaluate_answers(
    pipeline: RAGPipeline,
    items: list[EvalItem],
    *,
    delay: float = 0.0,
    progress: Callable[[int, int], None] | None = None,
) -> AnswerReport:
    """Ask every question for real. `delay` spaces the calls out for free-tier rate limits."""
    rows: list[QuestionAnswer] = []
    for n, item in enumerate(items, start=1):
        answer, error = None, None
        for attempt in range(2):
            try:
                answer = pipeline.ask(item.question)
                break
            except Exception as exc:  # rate limit or a busy server: wait once, then record
                error = f"{type(exc).__name__}: {exc}"[:200]
                logger.warning("%s failed (attempt %d): %s", item.id, attempt + 1, error)
                time.sleep(delay * 10 if delay else 0)
        if answer is None:
            rows.append(
                QuestionAnswer(
                    id=item.id,
                    tags=item.tags,
                    answerable=item.answerable,
                    found=False,
                    correct=False,
                    cited=False,
                    f1=0.0,
                    answer="",
                    error=error,
                )
            )
        else:
            correct = item.answerable and answer.found
            correct = correct and contains_key_phrases(answer.answer, item.answer_contains)
            rows.append(
                QuestionAnswer(
                    id=item.id,
                    tags=item.tags,
                    answerable=item.answerable,
                    found=answer.found,
                    correct=correct,
                    cited=any(
                        c.source == item.source and c.page == item.page for c in answer.citations
                    ),
                    f1=token_f1(answer.answer, item.reference) if item.answerable else 0.0,
                    answer=answer.answer,
                )
            )
        if progress:
            progress(n, len(items))
        if delay and n < len(items):
            time.sleep(delay)
    return summarize_answers(rows)


def summarize_answers(rows: list[QuestionAnswer]) -> AnswerReport:
    ans = [r for r in rows if r.answerable]
    unans = [r for r in rows if not r.answerable]
    tp = sum(not r.found for r in unans)  # correctly said "not found"
    fp = sum(not r.found for r in ans)  # said "not found" but the answer was there
    fn = sum(r.found for r in unans)  # answered something the documents don't say
    precision, recall = _safe_div(tp, tp + fp), _safe_div(tp, tp + fn)
    correct = sum(r.correct for r in ans)
    return AnswerReport(
        answerable=len(ans),
        unanswerable=len(unans),
        accuracy=_safe_div(correct, len(ans)),
        overall_accuracy=_safe_div(correct + tp, len(rows)),
        citation_accuracy=_safe_div(sum(r.cited for r in ans), len(ans)),
        mean_f1=_safe_div(sum(r.f1 for r in ans), len(ans)),
        answerable_answered=len(ans) - fp,
        answerable_not_found=fp,
        unanswerable_answered=fn,
        unanswerable_not_found=tp,
        not_found_precision=precision,
        not_found_recall=recall,
        not_found_f1=_safe_div(2 * precision * recall, precision + recall),
        errors=sum(r.error is not None for r in rows),
        per_question=rows,
    )


# ---------------------------------------------------------------- reporting

TAG_GROUPS = [
    ("bn", "Bangla → Bangla doc"),
    ("en", "English → English doc"),
    ("cross-lingual", "Cross-lingual"),
    ("banglish", "Banglish"),
    ("mixed-doc", "Bilingual doc"),
]


def retrieval_table(reports: list[RetrievalReport]) -> str:
    head = "| Setup | Recall@1 | Recall@3 | Recall@5 | Precision@1 | Precision@3 | MRR | MAP@10 |"
    rows = [head, "|---|---|---|---|---|---|---|---|"]
    for r in reports:
        rows.append(
            f"| {r.config} | {r.recall[1]:.2f} | {r.recall[3]:.2f} | {r.recall[5]:.2f} "
            f"| {r.precision[1]:.2f} | {r.precision[3]:.2f} | {r.mrr:.2f} | {r.map:.2f} |"
        )
    return "\n".join(rows)


def tag_table(reports: list[RetrievalReport], k: int = 3) -> str:
    cols = [
        (t, label) for t, label in TAG_GROUPS if reports and reports[0].recall_for(t) is not None
    ]
    counts = (
        {t: sum(t in q.tags for q in reports[0].per_question) for t, _ in cols} if reports else {}
    )
    head = "| Setup | " + " | ".join(f"{label} ({counts[t]})" for t, label in cols) + " |"
    rows = [head, "|---" * (len(cols) + 1) + "|"]
    for r in reports:
        cells = " | ".join(f"{r.recall_for(t, k):.2f}" for t, _ in cols)
        rows.append(f"| {r.config} | {cells} |")
    return "\n".join(rows)


def mcnemar_table(results: list[McNemarResult]) -> str:
    rows = [
        "| Comparison (Recall@3) | Only A right | Only B right | p-value | Verdict |",
        "|---|---|---|---|---|",
    ]
    for m in results:
        verdict = "significant (p < 0.05)" if m.p_value < 0.05 else "could be chance"
        rows.append(
            f"| A: {m.a} vs B: {m.b} | {m.only_a} | {m.only_b} | {m.p_value:.3f} | {verdict} |"
        )
    return "\n".join(rows)


def answer_tables(report: AnswerReport) -> str:
    return "\n".join(
        [
            "| Metric | Value |",
            "|---|---|",
            f"| Answer accuracy ({report.answerable} answerable questions) "
            f"| {report.accuracy:.2f} |",
            f"| Token F1 vs reference answers | {report.mean_f1:.2f} |",
            f"| Citation accuracy (cites the right page) | {report.citation_accuracy:.2f} |",
            f"| Overall accuracy (all {report.answerable + report.unanswerable} questions) "
            f"| {report.overall_accuracy:.2f} |",
            f'| "Not found" precision / recall / F1 | {report.not_found_precision:.2f} / '
            f"{report.not_found_recall:.2f} / {report.not_found_f1:.2f} |",
            "",
            "Confusion matrix (rows: truth, columns: what the app did):",
            "",
            '| | Answered | Said "not found" |',
            "|---|---|---|",
            f"| Answerable | {report.answerable_answered} | {report.answerable_not_found} |",
            f"| Not in the documents | {report.unanswerable_answered} "
            f"| {report.unanswerable_not_found} |",
        ]
    )


# Categorical slots 1-4 of a colour-blind-checked palette, in fixed order.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]


def radar_axes(report: RetrievalReport) -> list[tuple[str, float]]:
    return [
        ("Recall@1", report.recall[1]),
        ("Recall@3", report.recall[3]),
        ("Recall@5", report.recall[5]),
        ("MRR", report.mrr),
        ("Banglish R@3", report.recall_for("banglish") or 0.0),
        ("Cross-lingual R@3", report.recall_for("cross-lingual") or 0.0),
    ]


def radar_svg(reports: list[RetrievalReport], size: int = 560) -> str:
    """A static radar chart (SVG, no dependencies) comparing the setups.

    The table above it in the README holds the exact numbers; the chart shows the shape.
    """
    width = size + 160  # room for the axis labels on both sides
    cx, cy, radius = width / 2, size / 2 + 10, size * 0.34
    axes = [name for name, _ in radar_axes(reports[0])] if reports else []
    n = len(axes)

    def point(i: int, value: float) -> tuple[float, float]:
        angle = -math.pi / 2 + 2 * math.pi * i / n
        return cx + radius * value * math.cos(angle), cy + radius * value * math.sin(angle)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {size + 70}" '
        f'width="{width}" font-family="system-ui, sans-serif" font-size="13">',
        f'<rect width="{width}" height="{size + 70}" fill="#ffffff"/>',
        "<title>Retrieval quality by setup (0 to 1, higher is better)</title>",
        '<text x="20" y="28" font-size="15" font-weight="600" fill="#191919">'
        "Retrieval quality by setup (higher is better)</text>",
    ]
    for ring in (0.25, 0.5, 0.75, 1.0):
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (point(i, ring) for i in range(n)))
        out.append(f'<polygon points="{pts}" fill="none" stroke="#e0e0e0" stroke-width="1"/>')
        x, y = point(0, ring)
        out.append(
            f'<text x="{x - 6:.1f}" y="{y + 4:.1f}" text-anchor="end" font-size="11" '
            f'fill="#666666">{ring:.2f}</text>'
        )
    for i, name in enumerate(axes):
        x, y = point(i, 1.0)
        out.append(
            f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" '
            'stroke="#e0e0e0" stroke-width="1"/>'
        )
        lx, ly = point(i, 1.16)
        anchor = "middle" if abs(lx - cx) < 10 else ("start" if lx > cx else "end")
        out.append(
            f'<text x="{lx:.1f}" y="{ly + 4:.1f}" text-anchor="{anchor}" '
            f'fill="#191919">{name}</text>'
        )
    for r, color in zip(reports, SERIES_COLORS, strict=False):
        pts = " ".join(
            f"{x:.1f},{y:.1f}" for x, y in (point(i, v) for i, (_, v) in enumerate(radar_axes(r)))
        )
        out.append(
            f'<polygon points="{pts}" fill="{color}" fill-opacity="0.08" '
            f'stroke="{color}" stroke-width="2" stroke-linejoin="round"/>'
        )
        for i, (_, v) in enumerate(radar_axes(r)):
            x, y = point(i, v)
            out.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}" '
                f'stroke="#ffffff" stroke-width="2"/>'
            )
    # Legend, two per row, below the chart.
    for j, (r, color) in enumerate(zip(reports, SERIES_COLORS, strict=False)):
        x = 60 + (j % 2) * (width / 2)
        y = size + 10 + (j // 2) * 24
        out.append(f'<rect x="{x}" y="{y}" width="14" height="14" rx="3" fill="{color}"/>')
        out.append(f'<text x="{x + 22}" y="{y + 12}" fill="#191919">{r.config}</text>')
    out.append("</svg>")
    return "\n".join(out)


def markdown_report(
    retrieval: list[RetrievalReport],
    tests: list[McNemarResult],
    answers: AnswerReport | None,
    *,
    total_questions: int,
    chart_path: str,
    settings_note: str,
) -> str:
    parts = [
        f"Run with `uv run bdqa eval --answers --update-readme` on {total_questions} labelled "
        f"questions over the PDFs in the test set ({settings_note}).",
        "",
        "**Retrieval** (page level, no answer generation):",
        "",
        retrieval_table(retrieval),
        "",
        f"![Radar chart comparing the retrieval setups]({chart_path})",
        "",
        "**Recall@3 by question type** (number of questions in brackets):",
        "",
        tag_table(retrieval),
        "",
        "**Is the difference real?** McNemar's exact test on the questions where two "
        "setups disagree:",
        "",
        mcnemar_table(tests),
    ]
    if answers is not None:
        parts += ["", "**Answers** (full system, real LLM calls):", "", answer_tables(answers)]
        if answers.errors:
            parts += [
                "",
                f"{answers.errors} questions failed with an API error and count as wrong.",
            ]
    return "\n".join(parts)


README_START = "<!-- eval:start -->"
README_END = "<!-- eval:end -->"


def update_readme(readme: Path, report: str) -> bool:
    """Replace the text between the eval markers. Returns False if the markers are missing."""
    text = readme.read_text(encoding="utf-8")
    start, end = text.find(README_START), text.find(README_END)
    if start == -1 or end == -1 or end < start:
        return False
    new = text[: start + len(README_START)] + "\n" + report + "\n" + text[end:]
    readme.write_text(new, encoding="utf-8")
    return True


def dump(obj: BaseModel) -> str:
    return json.dumps(obj.model_dump(), ensure_ascii=False, indent=2)
