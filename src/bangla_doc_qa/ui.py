"""Gradio web demo (this is what runs on Hugging Face Spaces)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from urllib.parse import quote

import gradio as gr

from bangla_doc_qa.ingest import SUPPORTED_EXTENSIONS
from bangla_doc_qa.llm import friendly_error
from bangla_doc_qa.pipeline import RAGPipeline
from bangla_doc_qa.prompts import NOT_FOUND
from bangla_doc_qa.ratelimit import QuestionLimits
from bangla_doc_qa.schemas import Answer
from bangla_doc_qa.text import detect_language, looks_like_banglish

logger = logging.getLogger(__name__)

EXAMPLES = [
    "পরীক্ষা কবে শুরু হবে?",
    "What is the exam fee?",
    "How many credit hours is an internship worth?",
    "ইন্টার্নশিপের জন্য ন্যূনতম সিজিপিএ কত?",
    "নতুন অফিস সময় কী?",
    "porikkha kobe shuru hobe?",
]

# Given a source name and a page, return a URL that opens the PDF at that page (or None).
PageLink = Callable[[str, int], str | None]


def format_answer(answer: Answer, page_link: PageLink | None = None) -> str:
    if not answer.citations:
        return answer.answer
    lines = []
    for n, c in enumerate(answer.citations, 1):
        url = page_link(c.source, c.page) if page_link else None
        where = f"`{c.source}`, page {c.page}"
        lines.append(
            f"- **[{n}]** [{c.source}, page {c.page}]({url})" if url else f"- **[{n}]** {where}"
        )
    label = "সূত্র" if answer.language == "bn" else "Sources"
    return f"{answer.answer}\n\n**{label}:**\n" + "\n".join(lines)


def build_ui(pipeline: RAGPipeline) -> gr.Blocks:
    settings = pipeline.settings
    limits = QuestionLimits(settings.max_questions_per_minute, settings.max_questions_per_day)

    def page_link(source: str, page: int) -> str | None:
        path = pipeline.document_path(source)
        if not path.is_file():
            return None
        # Gradio serves allowed files at /gradio_api/file=<path>. Browsers' PDF
        # viewers understand #page=N, so the link opens the cited page directly.
        url = f"/gradio_api/file={quote(path.resolve().as_posix(), safe='/:')}"
        return f"{url}#page={page}" if path.suffix.lower() == ".pdf" else url

    def doc_files() -> list[str]:
        return [str(p) for p in pipeline.stored_documents()]

    def missing_note() -> str:
        missing = [s for s in pipeline.index.sources if not pipeline.document_path(s).is_file()]
        if not pipeline.index.sources:
            return "_No documents yet._"
        if not missing:
            return ""
        names = ", ".join(missing)
        return f"_Indexed, but no copy to download (upload again to fix): {names}_"

    def upload(files: list[str] | None) -> tuple[list[str], str, str]:
        messages = []
        for f in files or []:
            name = Path(f).name
            problem = pipeline.upload_problem(name, Path(f).stat().st_size)
            if problem:
                messages.append(f"⚠️ {name}: {problem}")
                continue
            try:
                added = pipeline.add_file(f, source_name=name)
            except Exception as exc:  # broken PDF, or the OCR call failed
                logger.exception("Could not read %s", name)
                messages.append(f"⚠️ {name}: could not read this file ({exc}).")
                continue
            if added == 0 and name not in pipeline.index.sources:
                messages.append(f"⚠️ {name}: no readable text found.")
            else:
                messages.append(f"✅ {name}: indexed.")
        pipeline.save()
        return doc_files(), missing_note(), "\n\n".join(messages)

    def respond(message: str, history: list[dict[str, str]], request: gr.Request) -> Iterator[str]:
        client = request.client.host if request and request.client else "anon"
        refused = limits.check(client)
        if refused:
            yield f"{refused} / অনুগ্রহ করে একটু পরে আবার চেষ্টা করুন।"
            return
        partial = ""
        try:
            for event in pipeline.ask_stream(message):
                if isinstance(event, Answer):
                    yield format_answer(event, page_link)
                else:
                    partial += event
                    # Don't flash the internal NOT_FOUND marker while it streams in.
                    if not NOT_FOUND.startswith(partial.strip()[: len(NOT_FOUND)]):
                        yield partial
        except Exception as exc:  # show a friendly message instead of a stack trace
            logger.exception("Answering failed")
            lang = (
                "bn" if detect_language(message) == "bn" or looks_like_banglish(message) else "en"
            )
            yield friendly_error(exc, lang)

    demo: gr.Blocks
    with gr.Blocks(title="Bangla-English Document Q&A") as demo:
        gr.Markdown(
            "# বাংলা-ইংরেজি ডকুমেন্ট প্রশ্নোত্তর · Bangla-English Document Q&A\n"
            "Upload PDFs or photos of documents, then ask in Bangla, English or Banglish. "
            "Every answer cites the file and page; click a source to open it."
        )
        if settings.demo_mode:
            gr.Markdown(
                f"> **Public demo.** Please don't upload private documents: uploads are "
                f"visible to other visitors and are deleted when the app restarts. "
                f"Limits: {settings.max_upload_mb} MB per file, "
                f"{settings.max_questions_per_minute} questions per minute."
            )
        with gr.Row():
            with gr.Column(scale=1):
                uploader = gr.File(
                    label="Upload PDFs or images (JPG, PNG, WEBP)",
                    file_types=list(SUPPORTED_EXTENSIONS),
                    file_count="multiple",
                )
                status = gr.Markdown()
                docs = gr.File(
                    value=doc_files(),
                    label="Documents (click to download)",
                    file_count="multiple",
                    interactive=False,
                )
                missing = gr.Markdown(missing_note())
                uploader.upload(upload, inputs=uploader, outputs=[docs, missing, status])
            with gr.Column(scale=2):
                gr.ChatInterface(respond, examples=EXAMPLES)
    return demo


def launch(pipeline: RAGPipeline) -> None:
    files_dir = pipeline.settings.files_dir
    files_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Starting the web app at http://127.0.0.1:7860 ...")
    # Only this folder is served for downloads; nothing else on disk is exposed.
    build_ui(pipeline).launch(allowed_paths=[str(files_dir.resolve())])


def main() -> None:
    from bangla_doc_qa.factory import build_pipeline
    from bangla_doc_qa.logging_setup import setup_logging

    # Timings, rewrites and retrieved pages go to the terminal and storage/logs/app.log.
    setup_logging()
    launch(build_pipeline())


if __name__ == "__main__":
    main()
