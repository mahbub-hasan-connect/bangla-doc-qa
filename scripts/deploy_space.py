"""Publish the web app to a Hugging Face Space (needs a paid plan), in one step.

Run from the project folder, after `uvx --from huggingface_hub hf auth login`:

    uv run --with huggingface_hub python scripts/deploy_space.py

What it does:
1. Creates the Space <your-hf-name>/bangla-doc-qa (Docker) if it doesn't exist.
2. Copies the API keys from your .env into the Space as *secrets*. They are
   encrypted there and never appear in the Space's files or logs.
3. Sets the demo limits (upload size, questions per day) as Space variables.
4. Uploads only the files the app needs, in one commit. The Space's README is
   docs/space-README.md, which carries the settings Hugging Face reads.

Run it again whenever you change the code: it updates the same Space.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import dotenv_values
from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parent.parent

# Keys copied from .env. Secrets are hidden; variables are visible on the Space page.
SECRETS = ("BDQA_LLM_API_KEY", "BDQA_GOOGLE_API_KEY")
VARIABLES = ("BDQA_LLM_BASE_URL", "BDQA_LLM_MODEL", "BDQA_LLM_FAST_MODEL")

# Limits for the public demo, to stay inside the free API quotas.
DEMO_LIMITS = {
    "BDQA_DEMO_MODE": "true",
    "BDQA_MAX_UPLOAD_MB": "5",
    "BDQA_MAX_DOCUMENTS": "20",
    "BDQA_MAX_OCR_PAGES": "5",
    "BDQA_MAX_QUESTIONS_PER_MINUTE": "5",
    "BDQA_MAX_QUESTIONS_PER_DAY": "300",
}

# The only files the container needs (see the Dockerfile).
FILES = ["Dockerfile", "pyproject.toml", "uv.lock", "app.py", ".dockerignore"]
FOLDERS = {"src": "*.py", "data/samples": "*.pdf"}


def files_to_upload() -> list[CommitOperationAdd]:
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(ROOT / f)) for f in FILES]
    for folder, pattern in FOLDERS.items():
        for path in sorted((ROOT / folder).rglob(pattern)):
            ops.append(
                CommitOperationAdd(
                    path_in_repo=path.relative_to(ROOT).as_posix(), path_or_fileobj=str(path)
                )
            )
    readme = str(ROOT / "docs" / "space-README.md")
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme))
    return ops


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="bangla-doc-qa", help="Space name (default: %(default)s)")
    args = parser.parse_args()

    env = {k: v for k, v in dotenv_values(ROOT / ".env").items() if v}
    if "BDQA_LLM_API_KEY" not in env:
        print("Your .env has no BDQA_LLM_API_KEY. Add your keys to .env first.")
        return 1

    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception:
        print("Not logged in. Run: uvx --from huggingface_hub hf auth login")
        return 1
    repo_id = f"{user}/{args.name}"

    print(f"Creating or updating the Space {repo_id} ...")
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)

    for key in SECRETS:
        if key in env:
            api.add_space_secret(repo_id, key, env[key])
            print(f"  secret   {key} = (hidden)")
    for key in VARIABLES:
        if key in env:
            api.add_space_variable(repo_id, key, env[key])
            print(f"  variable {key} = {env[key]}")
    for key, value in DEMO_LIMITS.items():
        api.add_space_variable(repo_id, key, value)
        print(f"  variable {key} = {value}")

    ops = files_to_upload()
    print(f"Uploading {len(ops)} files ...")
    api.create_commit(
        repo_id,
        operations=ops,
        repo_type="space",
        commit_message="Deploy app",
    )
    url = f"https://huggingface.co/spaces/{repo_id}"
    print(f"\nDone. The Space is building (about 3 to 5 minutes): {url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
