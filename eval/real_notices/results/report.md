Run with `uv run bdqa eval --answers --update-readme` on 32 labelled questions over the PDFs in the test set (answers by `gemini-3.5-flash-lite`, embeddings `api:gemini-embedding-001`).

**Retrieval** (page level, no answer generation):

| Setup | Recall@1 | Recall@3 | Recall@5 | Precision@1 | Precision@3 | MRR | MAP@10 |
|---|---|---|---|---|---|---|---|
| BM25 only | 0.69 | 0.86 | 0.86 | 0.69 | 0.29 | 0.77 | 0.77 |
| Vector only | 0.90 | 0.97 | 1.00 | 0.90 | 0.32 | 0.94 | 0.94 |
| Hybrid (RRF) | 0.79 | 1.00 | 1.00 | 0.79 | 0.33 | 0.90 | 0.90 |
| Hybrid + Banglish rewrite | 0.83 | 1.00 | 1.00 | 0.83 | 0.33 | 0.91 | 0.91 |

![Radar chart comparing the retrieval setups](eval/real_notices/results/radar.svg)

**Recall@3 by question type** (number of questions in brackets):

| Setup | Bangla → Bangla doc (13) | English → English doc (11) | Cross-lingual (3) | Banglish (2) |
|---|---|---|---|---|
| BM25 only | 1.00 | 1.00 | 0.00 | 0.50 |
| Vector only | 1.00 | 0.91 | 1.00 | 1.00 |
| Hybrid (RRF) | 1.00 | 1.00 | 1.00 | 1.00 |
| Hybrid + Banglish rewrite | 1.00 | 1.00 | 1.00 | 1.00 |

**Is the difference real?** McNemar's exact test on the questions where two setups disagree:

| Comparison (Recall@3) | Only A right | Only B right | p-value | Verdict |
|---|---|---|---|---|
| A: Hybrid (RRF) vs B: BM25 only | 4 | 0 | 0.125 | could be chance |
| A: Hybrid (RRF) vs B: Vector only | 1 | 0 | 1.000 | could be chance |
| A: Hybrid + Banglish rewrite vs B: Hybrid (RRF) | 0 | 0 | 1.000 | could be chance |

**Answers** (full system, real LLM calls):

| Metric | Value |
|---|---|
| Answer accuracy (29 answerable questions) | 0.97 |
| Token F1 vs reference answers | 0.46 |
| Citation accuracy (cites the right page) | 0.97 |
| Overall accuracy (all 32 questions) | 0.97 |
| "Not found" precision / recall / F1 | 0.75 / 1.00 / 0.86 |

Confusion matrix (rows: truth, columns: what the app did):

| | Answered | Said "not found" |
|---|---|---|
| Answerable | 28 | 1 |
| Not in the documents | 0 | 3 |
