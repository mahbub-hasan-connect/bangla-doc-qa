Run with `uv run bdqa eval --answers --update-readme` on 93 labelled questions over the PDFs in the test set (answers by `gemini-3.5-flash-lite`, embeddings `api:gemini-embedding-001`).

**Retrieval** (page level, no answer generation):

| Setup | Recall@1 | Recall@3 | Recall@5 | Precision@1 | Precision@3 | MRR | MAP@10 |
|---|---|---|---|---|---|---|---|
| BM25 only | 0.59 | 0.63 | 0.63 | 0.59 | 0.21 | 0.61 | 0.61 |
| Vector only | 0.81 | 1.00 | 1.00 | 0.81 | 0.33 | 0.90 | 0.90 |
| Hybrid (RRF) | 0.81 | 0.96 | 1.00 | 0.81 | 0.32 | 0.89 | 0.89 |
| Hybrid + Banglish rewrite | 0.81 | 0.96 | 1.00 | 0.81 | 0.32 | 0.89 | 0.89 |

![Radar chart comparing the retrieval setups](eval/results/radar.svg)

**Recall@3 by question type** (number of questions in brackets):

| Setup | Bangla → Bangla doc (21) | English → English doc (20) | Cross-lingual (15) | Banglish (22) | Bilingual doc (6) |
|---|---|---|---|---|---|
| BM25 only | 1.00 | 1.00 | 0.00 | 0.36 | 1.00 |
| Vector only | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Hybrid (RRF) | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 |
| Hybrid + Banglish rewrite | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 |

**Is the difference real?** McNemar's exact test on the questions where two setups disagree:

| Comparison (Recall@3) | Only A right | Only B right | p-value | Verdict |
|---|---|---|---|---|
| A: Hybrid (RRF) vs B: BM25 only | 26 | 0 | 0.000 | significant (p < 0.05) |
| A: Hybrid (RRF) vs B: Vector only | 0 | 3 | 0.250 | could be chance |
| A: Hybrid + Banglish rewrite vs B: Hybrid (RRF) | 0 | 0 | 1.000 | could be chance |

**Answers** (full system, real LLM calls):

| Metric | Value |
|---|---|
| Answer accuracy (78 answerable questions) | 0.99 |
| Token F1 vs reference answers | 0.66 |
| Citation accuracy (cites the right page) | 1.00 |
| Overall accuracy (all 93 questions) | 0.99 |
| "Not found" precision / recall / F1 | 1.00 / 1.00 / 1.00 |

Confusion matrix (rows: truth, columns: what the app did):

| | Answered | Said "not found" |
|---|---|---|
| Answerable | 78 | 0 |
| Not in the documents | 0 | 15 |
