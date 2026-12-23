"""Download the real public notices used by eval/real_notices/questions.jsonl.

    uv run python scripts/download_notices.py
    uv run bdqa eval --docs data/real_notices --eval-file eval/real_notices/questions.jsonl \
        --out eval/real_notices/results

The PDFs belong to Bangladesh Bank, the University of Dhaka and DUET, so the repository
keeps only their links (eval/real_notices/sources.json), not copies.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "eval" / "real_notices" / "sources.json"
TARGET = ROOT / "data" / "real_notices"


def main() -> int:
    TARGET.mkdir(parents=True, exist_ok=True)
    failed = 0
    for name, url in json.loads(SOURCES.read_text(encoding="utf-8")).items():
        path = TARGET / name
        if path.exists():
            continue
        try:
            response = httpx.get(url, timeout=60, follow_redirects=True)
            response.raise_for_status()
            # Some sites answer a missing file with a normal web page.
            if not response.content.startswith(b"%PDF"):
                raise ValueError("not a PDF")
        except (httpx.HTTPError, ValueError) as exc:
            print(f"FAILED {name}: {exc}")
            failed += 1
            continue
        path.write_bytes(response.content)
        print(f"saved  {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
