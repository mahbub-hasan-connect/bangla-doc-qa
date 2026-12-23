"""Read PDFs and images into pages of clean text, keeping the page number for citations."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import pymupdf

from bangla_doc_qa.ocr import IMAGE_TYPES, OCR
from bangla_doc_qa.schemas import Page
from bangla_doc_qa.text import looks_garbled, normalize

logger = logging.getLogger(__name__)

# Below this many characters we treat a page as scanned (an image with no text layer).
MIN_TEXT_CHARS = 20
# OCR costs one API call per page, so cap it to protect the free-tier quota.
MAX_OCR_PAGES = 30
# Resolution for rendering scanned pages before OCR: enough for small Bangla text.
OCR_DPI = 150

SUPPORTED_EXTENSIONS = (".pdf", *IMAGE_TYPES)


def is_supported(name: str) -> bool:
    return Path(name).suffix.lower() in SUPPORTED_EXTENSIONS


def load_file_bytes(
    data: bytes,
    *,
    source_name: str,
    ocr: OCR | None = None,
    max_ocr_pages: int = MAX_OCR_PAGES,
) -> list[Page]:
    """Load a PDF or an image, chosen by the file extension."""
    suffix = Path(source_name).suffix.lower()
    if suffix == ".pdf":
        return load_pdf_bytes(data, source_name=source_name, ocr=ocr, max_ocr_pages=max_ocr_pages)
    if suffix in IMAGE_TYPES:
        return load_image_bytes(data, source_name=source_name, ocr=ocr)
    raise ValueError(f"Unsupported file type {suffix!r}. Use PDF, PNG, JPG or WEBP.")


def load_image_bytes(data: bytes, *, source_name: str, ocr: OCR | None) -> list[Page]:
    """OCR an image into a single page."""
    if ocr is None:
        raise ValueError("Images need OCR, which needs an LLM API key (BDQA_LLM_API_KEY).")
    mime = IMAGE_TYPES[Path(source_name).suffix.lower()]
    text = normalize(ocr.image_to_text(data, mime))
    logger.info("OCR read %d characters from %s", len(text), source_name)
    return [Page(source=source_name, page=1, text=text)] if len(text) >= MIN_TEXT_CHARS else []


def load_pdf(path: str | Path, *, source_name: str | None = None) -> list[Page]:
    """Extract the text of every page of a PDF file."""
    path = Path(path)
    return load_pdf_bytes(path.read_bytes(), source_name=source_name or path.name)


def load_pdf_bytes(
    data: bytes,
    *,
    source_name: str,
    ocr: OCR | None = None,
    max_ocr_pages: int = MAX_OCR_PAGES,
) -> list[Page]:
    """Extract the text of every page of a PDF held in memory.

    We hand PyMuPDF the bytes, not a file path, so it never holds the file open.
    On Windows an open handle stops the file from being deleted, which broke
    cleanup of temporary uploads when a PDF failed to parse.

    Pages without a text layer (scans) and pages whose text is garbled (old Bijoy
    fonts, broken glyph maps) are rendered to an image and sent to `ocr` if one is
    given, at most `max_ocr_pages` per file. Otherwise scans are skipped and garbled
    text is kept as it is.
    """
    name = source_name
    pages: list[Page] = []
    ocr_pages = 0
    with pymupdf.open(stream=data, filetype="pdf") as doc:  # type: ignore[no-untyped-call]
        for number, page in enumerate(doc, start=1):
            # We keep PyMuPDF's default reading order. sort=True looks tempting for
            # multi-column layouts, but on Bangla text it re-orders glyph fragments
            # by position and drops some of them (দপ্তর came out as দপ্র in our samples).
            raw = page.get_text("text")
            text = normalize(raw)
            garbled = looks_garbled(text)
            if len(text) < MIN_TEXT_CHARS or garbled:
                if ocr is not None and ocr_pages < max_ocr_pages:
                    ocr_pages += 1
                    image = page.get_pixmap(dpi=OCR_DPI).tobytes("png")
                    ocr_text = normalize(ocr.image_to_text(image, "image/png"))
                    logger.info(
                        "OCR read %d characters from %s page %d", len(ocr_text), name, number
                    )
                    if len(ocr_text) >= MIN_TEXT_CHARS:
                        text = ocr_text
                elif garbled:
                    logger.warning("%s page %d: garbled text, and no OCR to fix it", name, number)
            if len(text) >= MIN_TEXT_CHARS:
                pages.append(Page(source=name, page=number, text=text))
    if ocr is not None and ocr_pages == max_ocr_pages:
        logger.warning("%s: OCR stopped after %d pages", name, max_ocr_pages)
    return pages


def load_pdfs(paths: Iterable[str | Path]) -> list[Page]:
    return [page for p in paths for page in load_pdf(p)]
