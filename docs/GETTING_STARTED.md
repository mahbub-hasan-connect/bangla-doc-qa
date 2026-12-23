# Getting started on Windows

These steps take about 15 minutes, most of it downloading.

## 1. Install the tools (once)

Open **PowerShell** and run:

```powershell
# uv: installs Python and the project's dependencies
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Git, if you don't have it yet
winget install --id Git.Git -e
```

Close and reopen PowerShell so the new commands are found. Check with `uv --version`.

## 2. Install the project

```powershell
cd D:\Projects\bangla-doc-qa
uv sync
```

`uv sync` reads `uv.lock` and installs exactly the versions the project was tested with
into a `.venv` folder. PyTorch is not installed by default: embeddings go through the
Gemini API, which is lighter on RAM. To run the embedding model on your own PC instead,
use `uv sync --extra local`.

## 3. Add your API key

1. Get a free key at <https://aistudio.google.com/apikey>.
2. Copy the example settings: `Copy-Item .env.example .env`
3. Open `.env` in VS Code and paste the key after `BDQA_LLM_API_KEY=`.

`.env` is listed in `.gitignore`, so it will never be uploaded to GitHub.

## 4. Run it

```powershell
uv run bdqa ingest data\samples   # first run downloads the embedding model (~470 MB)
uv run bdqa ui                    # open http://127.0.0.1:7860
```

Try: `পরীক্ষা কবে শুরু হবে?`, `What is the exam fee?`, or `ইন্টার্নশিপের জন্য ন্যূনতম সিজিপিএ কত?`

Then fill in the evaluation table in the README:

```powershell
uv run bdqa eval
$env:BDQA_USE_RERANKER="true"; uv run bdqa eval; Remove-Item Env:BDQA_USE_RERANKER
uv run bdqa eval --answers
```

## 5. Check the code quality tools work

```powershell
uv run pytest
uv run ruff check .
uv run mypy src tests
uv run pre-commit install
```

## 6. Put it on GitHub

1. Create an **empty** repository named `bangla-doc-qa` at <https://github.com/new>
   (no README, no .gitignore, no license: the project already has them).
2. In PowerShell, inside the project folder:

```powershell
git init -b main
git add .
git status            # check that .env and .venv are NOT listed
git commit -m "Initial commit: Bangla-English document Q&A with hybrid RAG"
git remote add origin https://github.com/mahbub-hasan-connect/bangla-doc-qa.git
git push -u origin main
```

The CI badge in the README turns green once the GitHub Actions run passes.
