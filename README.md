# বাংলা-ইংরেজি ডকুমেন্ট প্রশ্নোত্তর · Bangla-English Document Q&A

[![CI](https://github.com/mahbub-hasan-connect/bangla-doc-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/mahbub-hasan-connect/bangla-doc-qa/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Ruff](https://img.shields.io/badge/lint-ruff-261230)
![mypy strict](https://img.shields.io/badge/types-mypy%20strict-2a6db2)

Upload Bangla or English PDFs, such as university notices, government circulars or
policies, and ask questions in either language. The app answers in the language of the
question and cites the **file and page** each fact came from. When the documents don't
contain the answer, it says so instead of guessing.

> Live demo: https://bangla-doc-qa.onrender.com 

Example of the kind of output it gives:

```
Q: When does the annual exam start?            (English question, Bangla PDF)
A: The annual exam starts on 15 January 2027 [1].
   Sources: [1] exam_notice_bn.pdf, page 1

প্রশ্ন: ইন্টার্নশিপের জন্য ন্যূনতম সিজিপিএ কত?       (Bangla question, English PDF)
উত্তর: ইন্টার্নশিপের জন্য ন্যূনতম সিজিপিএ ২.৭৫ [1]।
   সূত্র: [1] internship_policy_en.pdf, page 1
```

## Features

- **Bangla-aware text pipeline.** Repairs common PDF extraction bugs in Bangla text and
  tokenizes without splitting words (see [What breaks with Bangla](#what-breaks-with-bangla-and-what-i-did-about-it)).
- **Hybrid retrieval.** BM25 keyword search and multilingual vector search, merged with
  Reciprocal Rank Fusion, with an optional cross-encoder re-ranker.
- **Cross-lingual search.** Ask in Bangla about an English document, or the other way round.
- **Banglish questions.** "basa charar koto din age janate hobe?" is detected and rewritten
  into Bangla script and English by the LLM before searching, because Banglish has no
  fixed spelling and neither BM25 nor the embedding model handles it.
- **Images and scanned PDFs.** Photos (JPG, PNG, WEBP) and PDF pages without a text layer
  are read with Gemini's vision model (OCR for Bangla and English), then indexed like any page.
- **Resilient API calls.** Busy (503) or rate-limited (429) requests are retried with
  backoff, then sent to a fallback model, and users see a friendly Bangla/English message.
- **Clickable sources.** Each citation links to the PDF opened at the cited page, and
  every indexed PDF can be downloaded from the sidebar.
- **Fast answers.** Answers stream word by word; Gemini runs with low "thinking"; the
  Banglish rewrite uses the smaller Flash-Lite model; repeated questions come from a cache.
- **Grounded answers with page citations.** The model cites numbered passages, and code maps
  the numbers to file and page, so a citation can't name a page that wasn't retrieved.
- **"Not found" handling** for questions the documents don't answer.
- **Swappable LLM.** Any OpenAI-compatible API: Google Gemini (default, free tier), Groq,
  OpenRouter, OpenAI, or a local model with Ollama. Switching is a config change.
- **Evaluation with an ablation.** 93 labelled questions (Bangla, English, cross-lingual,
  Banglish and unanswerable), plus 32 on 15 real public notices. Recall/Precision@k, MRR, MAP, answer accuracy, token F1,
  a "not found" confusion matrix, McNemar significance tests and a radar chart.
- **Three interfaces.** Gradio web demo, FastAPI REST API with OpenAPI docs, and a CLI.
- **Engineering basics.** uv lockfile, ruff, strict mypy, pytest (100+ tests, no network or
  models needed), pre-commit, GitHub Actions CI, Docker, settings via environment variables,
  secrets kept out of git, rate limiting on the public demo.

## How it works

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDF] --> B[PyMuPDF<br/>text per page]
        B --> C[Bangla normalizer]
        C --> D[Sentence-aware chunks<br/>with overlap]
        D --> E[(BM25 index)]
        D --> F[(FAISS vectors<br/>multilingual-e5)]
    end
    subgraph Question
        Q[Question] --> E
        Q --> F
        E --> R[Reciprocal Rank Fusion]
        F --> R
        R --> X[Cross-encoder re-ranker<br/>optional]
        X --> L[LLM with numbered passages]
        L --> P[Parse citations to<br/>file + page]
    end
```

| Step | Choice | Why |
| --- | --- | --- |
| PDF text | PyMuPDF | Fast, keeps page numbers, and maps most Bangla glyphs back to Unicode |
| Embeddings | `gemini-embedding-001` via API (default), or local `intfloat/multilingual-e5-small` / `BAAI/bge-m3` | API mode needs almost no RAM (fits an 8 GB laptop); local mode needs no API calls |
| Vector store | FAISS `IndexFlatIP` | Exact search, no server to run; fast for tens of thousands of chunks |
| Keyword search | `bm25s` with a custom Bangla tokenizer | Exact matches on dates, fees and names, which embeddings miss |
| Fusion | Reciprocal Rank Fusion (k=60) | Merges rankings whose scores are on different scales, with no tuning |
| Re-ranker | `BAAI/bge-reranker-v2-m3` | Multilingual cross-encoder; off by default because it is slow on CPU |
| LLM | OpenAI-compatible client | One client for Gemini, Groq, Ollama, OpenRouter and OpenAI |
| UI / API | Gradio, FastAPI | Gradio runs on Hugging Face Spaces; FastAPI gives typed, documented endpoints |

## Quick start

You need [uv](https://docs.astral.sh/uv/) (it installs the right Python for you).

```bash
git clone https://github.com/mahbub-hasan-connect/bangla-doc-qa.git
cd bangla-doc-qa
uv sync                          # create .venv and install locked dependencies
cp .env.example .env             # then put your API key in .env
uv run bdqa ingest data/samples  # index the sample PDFs
uv run bdqa ui                   # open http://127.0.0.1:7860
```

On Windows, see [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) for step-by-step commands.

### Other ways to use it

```bash
uv run bdqa ask "পরীক্ষার ফি কত টাকা?"     # one question in the terminal
uv run bdqa serve                         # REST API, docs at http://127.0.0.1:8000/docs
uv run bdqa eval                          # retrieval ablation + McNemar tests (few API calls)
uv run bdqa eval --answers                # also score real answers (~95 LLM calls, ~4 min)
```

REST API:

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| `GET` | `/health` | | status, number of chunks, document names |
| `POST` | `/documents` | multipart `file` (PDF or image, max `BDQA_MAX_UPLOAD_MB`) | chunks added |
| `POST` | `/ask` | `{"question": "..."}` | answer, `found`, citations with file and page |

### Configuration

All settings are environment variables with the prefix `BDQA_`, or lines in `.env`.
See [.env.example](.env.example) for the full list. The most useful ones:

| Variable | Default | Notes |
| --- | --- | --- |
| `BDQA_LLM_BASE_URL` | Gemini OpenAI-compatible endpoint | Switch to Groq or Ollama here |
| `BDQA_LLM_MODEL` | `gemini-3.8-flash` | |
| `BDQA_LLM_API_KEY` | none | Never commit it |
| `BDQA_EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | `BAAI/bge-m3` is stronger but ~2 GB. Re-run `ingest` after changing it |
| `BDQA_GOOGLE_API_KEY` | none | Gemini key for embeddings and OCR when answers come from Groq |
| `BDQA_USE_RERANKER` | `false` | Needs `uv sync --extra local` |
| `BDQA_TOP_K` | `5` | Passages sent to the LLM |

## Evaluation

[`eval/questions.jsonl`](eval/questions.jsonl) has **93 labelled questions** over the three
sample PDFs: 21 Bangla, 20 English, 15 cross-lingual (question and document in different
languages), 22 Banglish (Bangla typed in English letters), 6 on a bilingual circular,
and 15 that the documents can't answer. Each answerable question records the correct
file and page, key phrases a correct answer must contain, and a short reference answer.

One command runs everything and writes the tables and chart below:

```bash
uv run bdqa eval --answers --update-readme
```

What it measures:

- **Retrieval, as an ablation.** The same questions through four setups (BM25 only,
  vector only, hybrid, and hybrid with the Banglish rewrite), scored with Recall@k,
  Precision@k, MRR and MAP@10 at page level. Every question has one correct page, so
  Precision@k is at most 1/k and MAP equals MRR here; both are computed in general form.
- **Is a difference real?** McNemar's exact test compares two setups on the questions
  where they disagree. With under 100 questions, a gap of a few points can be chance,
  and the p-value says so.
- **Answers.** Accuracy (key phrases present), token F1 against the reference answer,
  citation accuracy, and a confusion matrix of "answered" vs "not found", with
  precision, recall and F1 for saying "not found".

The index is built fresh from the sample PDFs in a temporary folder, so your own
uploads don't change the scores. Raw per-question results go to
[`eval/results/results.json`](eval/results/results.json).

<!-- eval:start -->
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
<!-- eval:end -->

### On real public notices

The sample PDFs are short and clean, so the same evaluation also runs on 15 real notices
from Bangladesh Bank, the University of Dhaka and DUET, with 32 more questions in
[`eval/real_notices/questions.jsonl`](eval/real_notices/questions.jsonl). Nine of the notices
are in Bangla, and all nine have a garbled text layer, so those pages are read with OCR. The
PDFs belong to their publishers, so a script downloads them instead of the repository
keeping copies:

```bash
uv run python scripts/download_notices.py
uv run bdqa eval --docs data/real_notices --eval-file eval/real_notices/questions.jsonl \
    --out eval/real_notices/results --answers
```

Answers and OCR by `gemini-3.5-flash-lite`, embeddings by `gemini-embedding-001`.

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

**How to read these numbers**

- Both runs used `gemini-3.5-flash-lite`, because the default `gemini-3.8-flash` was overloaded
  at the time. Scores with another model will differ.
- Vector search alone does about as well as hybrid search on both sets. The question sets are
  too small to show that adding BM25 helps.
- Two answers were marked wrong. One gives the right date as "January 5" where the check looks
  for "5 January". In the other, the app said "not found" although search had found the page.
- An earlier run answered 13 of the 50 English questions in Bangla. The prompt now names the
  answer language, and this run had none.
- The sample PDFs are fictional and make only 8 passages, so the real-notice scores say more.

## What breaks with Bangla, and what I did about it

These all came up while building this project. Each has a test in [`tests/`](tests/).

1. **`\w` doesn't match Bangla vowel signs.** In Python, `re.findall(r"\w+", "বাংলাদেশ")`
   returns `['ব', 'ল', 'দ', 'শ']`, because vowel signs such as `া` and the hasanta `্` are
   combining marks, not letters. Most English-first tokenizers, including the default BM25
   tokenizer, therefore shred Bangla. [`text.py`](src/bangla_doc_qa/text.py) tokenizes on the
   Bengali Unicode block instead.
2. **PDF text extraction loses or duplicates glyphs.** A PDF stores shaped glyphs, not
   letters, and the mapping back to Unicode is often wrong for conjuncts. In the sample
   PDFs, `পরীক্ষা` comes out as `পরীক্ষাা` (vowel sign twice), and `শিক্ষার্থীর` as
   `শিক্ষাথীর` (the reph `র্` is lost). The normalizer removes doubled vowel signs. The
   lost reph can't be recovered from the text alone; vector search still matches those
   words because the rest of the word survives.
3. **Words split across lines.** `দপ্তর` was extracted as three lines: `দপ্`, `ত`, `র`. The
   normalizer re-joins a line that ends in hasanta and one- or two-letter Bangla fragments.
4. **"Sort by position" drops Bangla glyphs.** PyMuPDF's `sort=True` option, often used for
   multi-column layouts, turned `দপ্তর` into `দপ্র` by dropping a glyph. The default reading
   order kept it, so ingestion uses the default.
5. **Two encodings for the same letter.** `য়` can be one code point (U+09DF) or two
   (য + ় nukta). Text is NFC-normalized everywhere, stop words included.
6. **Bangla digits.** `১৫` and `15` should match. The tokenizer maps Bangla digits to ASCII.
7. **Sentences end with `।` (danda),** not a full stop, so the sentence splitter handles both.
8. **Banglish.** Many people type Bangla in English letters, with no fixed spelling
   (`basa`, `bashA`, `baasa`). A query like that matched nothing in a rent agreement that
   clearly answered it. A cheap heuristic spots Banglish (Latin letters but no common
   English words), and one short LLM call rewrites it into Bangla script and English.
9. **Mixed-script questions.** `CGPA কত?` is a Bangla question with more Latin letters than
   Bangla ones. Language detection treats a question as Bangla when at least 30% of its
   letters are Bangla.

10. **Garbled text layers.** Many real notices look fine but extract as nonsense: old Bijoy
    fonts (SutonnyMJ) store `বাংলাদেশ` as ``evsjv‡`k``, and some Unicode fonts map glyphs to
    the wrong letters. The app detects such pages and reads them with OCR instead, which
    costs one Gemini call per page.

Scanned PDFs and photos are also handled by OCR through Gemini's vision model.

## Project structure

```
src/bangla_doc_qa/
  config.py       settings from env vars / .env (pydantic-settings)
  schemas.py      Page, Chunk, Answer, Citation (pydantic models)
  text.py         Bangla normalizer, tokenizer, sentence splitter, language detection
  ingest.py       PDF -> pages (PyMuPDF)
  chunking.py     pages -> overlapping chunks that never cross a page
  embeddings.py   Embedder protocol: Gemini API (default) or local sentence-transformers
  index.py        FAISS + BM25 index, save/load
  retrieval.py    hybrid retrieval, Reciprocal Rank Fusion, re-ranking hook
  rerank.py       cross-encoder re-ranker
  llm.py          ChatModel protocol + OpenAI-compatible client
  prompts.py      system prompt and context formatting
  pipeline.py     ties it together: ingest, retrieve, answer, parse citations
  evaluation.py   Hit@k, MRR, answer and "not found" accuracy
  ocr.py          images and scanned pages to text with a vision model
  ratelimit.py    per-visitor and daily question limits for the public demo
  api.py          FastAPI app
  ui.py           Gradio app
  cli.py          `bdqa` command (Typer)
  logging_setup.py  logs to the terminal and storage/logs/app.log
scripts/          deploy_space.py: one-command deploy to Hugging Face Spaces
tests/            100+ tests with a fake embedder and fake LLM (no downloads, no API calls)
eval/             labelled questions
data/samples/     three fictional sample PDFs (Bangla, English, bilingual) and their HTML sources
```

Design notes: the embedder, re-ranker and LLM are `Protocol` interfaces, so tests inject
fakes and the real models are created in one place ([`factory.py`](src/bangla_doc_qa/factory.py)).

## Development

```bash
uv sync                       # install, including dev tools
uv run pre-commit install     # run ruff and mypy before every commit
uv run pytest                 # tests
uv run ruff check . && uv run ruff format . && uv run mypy src tests
```

CI runs the same checks on every push and pull request.

## Deploying

- **Docker:** `docker build -t bangla-doc-qa .` then
  `docker run -p 7860:7860 --env-file .env bangla-doc-qa`.
  The image has no PyTorch (about 300 MB) and pre-loads the sample PDFs.
- **Render (free) or Hugging Face Spaces (paid plan):** step by step in
  [docs/DEPLOY.md](docs/DEPLOY.md), with limits that protect the free API quota.

## Roadmap

- Convert legacy Bijoy/SutonnyMJ text to Unicode directly, without an OCR call.
- Answer-quality evaluation with an LLM judge, and a larger question set from real notices.

## License

MIT, see [LICENSE](LICENSE). Note that PyMuPDF, which this project uses, is licensed under
AGPL-3.0; if you distribute or host a modified version, check that its terms fit your use.

The sample PDFs are fictional and were written for testing.
