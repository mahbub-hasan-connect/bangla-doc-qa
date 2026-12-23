"""Command-line interface: `bdqa ingest`, `bdqa ask`, `bdqa eval`, `bdqa serve`, `bdqa ui`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(help="Bangla-English document Q&A assistant.", no_args_is_help=True)


@app.callback()
def _setup(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    from bangla_doc_qa.logging_setup import setup_logging

    setup_logging(verbose=verbose)


@app.command()
def ingest(paths: list[Path]) -> None:
    """Index PDFs and images (files or folders) into the local index."""
    from bangla_doc_qa.factory import build_pipeline
    from bangla_doc_qa.ingest import is_supported

    files = [
        f
        for p in paths
        for f in ([p] if p.is_file() else sorted(p.glob("**/*")))
        if f.is_file() and is_supported(f.name)
    ]
    # need_llm=True so scanned pages and images can be OCR'd.
    pipeline = build_pipeline()
    added = pipeline.add_files(files)
    pipeline.save()
    typer.echo(f"Indexed {len(files)} files, {added} new chunks. Total: {len(pipeline.index)}")


@app.command()
def ask(question: str) -> None:
    """Ask one question from the terminal."""
    from bangla_doc_qa.factory import build_pipeline
    from bangla_doc_qa.ui import format_answer

    typer.echo(format_answer(build_pipeline().ask(question)))


@app.command(name="eval")
def evaluate(
    eval_file: Path = Path("eval/questions.jsonl"),
    docs: Annotated[Path, typer.Option(help="Folder of PDFs that the questions are about.")] = Path(
        "data/samples"
    ),
    answers: Annotated[
        bool, typer.Option(help="Also ask every question for real (about 95 LLM calls).")
    ] = False,
    rewrite: Annotated[
        bool, typer.Option(help="Include the Banglish-rewrite setup (a few LLM calls).")
    ] = True,
    out: Annotated[Path, typer.Option(help="Folder for the report, JSON and chart.")] = Path(
        "eval/results"
    ),
    update_readme: Annotated[bool, typer.Option(help="Write the results into README.md.")] = False,
    delay: Annotated[
        float, typer.Option(help="Seconds between answer calls (free-tier rate limits).")
    ] = 2.0,
) -> None:
    """Score retrieval (ablation + McNemar) and optionally answers; write tables and a chart."""
    import json
    import tempfile

    from bangla_doc_qa.config import get_settings
    from bangla_doc_qa.evaluation import (
        ABLATION,
        compare,
        evaluate_answers,
        evaluate_retrieval,
        load_eval_set,
        markdown_report,
        radar_svg,
    )
    from bangla_doc_qa.evaluation import update_readme as write_readme
    from bangla_doc_qa.factory import build_pipeline

    items = load_eval_set(eval_file)
    need_llm = answers or rewrite
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        # A fresh index of the `docs` folder only, so your own uploads don't change the scores.
        settings = get_settings().model_copy(
            update={
                "index_dir": Path(tmp) / "index",
                "files_dir": Path(tmp) / "files",
                "preload_dir": docs,
                "cache_size": 0,
            }
        )
        pipeline = build_pipeline(settings, need_llm=need_llm)
        configs = [c for c in ABLATION if rewrite or not c.rewrite]
        reports = []
        for config in configs:
            typer.echo(f"Retrieval: {config.name} ...")
            reports.append(evaluate_retrieval(pipeline, items, config))
        by_name = {r.config: r for r in reports}
        pairs = [("Hybrid (RRF)", "BM25 only"), ("Hybrid (RRF)", "Vector only")]
        if rewrite:
            pairs.append(("Hybrid + Banglish rewrite", "Hybrid (RRF)"))
        tests = [compare(by_name[a], by_name[b]) for a, b in pairs]

        answer_report = None
        if answers:
            typer.echo(
                f"Asking {len(items)} questions (about {len(items) * delay / 60:.0f} min) ..."
            )
            answer_report = evaluate_answers(
                pipeline,
                items,
                delay=delay,
                progress=lambda n, total: typer.echo(f"  {n}/{total}") if n % 10 == 0 else None,
            )

    out.mkdir(parents=True, exist_ok=True)
    (out / "radar.svg").write_text(radar_svg(reports), encoding="utf-8")
    note = f"answers by `{settings.llm_model}`, embeddings `{pipeline.index.embedder.name}`"
    report = markdown_report(
        reports,
        tests,
        answer_report,
        total_questions=len(items),
        chart_path=(out / "radar.svg").as_posix(),
        settings_note=note,
    )
    (out / "report.md").write_text(report + "\n", encoding="utf-8")
    raw = {
        "retrieval": [r.model_dump() for r in reports],
        "mcnemar": [t.model_dump() for t in tests],
        "answers": answer_report.model_dump() if answer_report else None,
    }
    (out / "results.json").write_text(
        json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    typer.echo("\n" + report)
    typer.echo(f"\nSaved {out / 'report.md'}, {out / 'results.json'} and {out / 'radar.svg'}")
    if answer_report and answer_report.failures:
        typer.echo("\nWrong or missed answers:\n" + "\n".join(answer_report.failures))
    if update_readme:
        if write_readme(Path("README.md"), report):
            typer.echo("README.md updated.")
        else:
            typer.echo("README.md has no <!-- eval:start --> / <!-- eval:end --> markers.")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the FastAPI server."""
    import uvicorn

    uvicorn.run("bangla_doc_qa.api:default_app", factory=True, host=host, port=port)


@app.command()
def ui() -> None:
    """Start the Gradio demo."""
    from bangla_doc_qa.ui import main

    main()
