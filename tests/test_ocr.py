"""Images and scanned PDF pages go through OCR (a fake one here: no API calls)."""

from pathlib import Path

import pymupdf
import pytest

from bangla_doc_qa.config import Settings
from bangla_doc_qa.ingest import is_supported, load_file_bytes, load_pdf_bytes
from bangla_doc_qa.pipeline import RAGPipeline
from tests.conftest import FakeEmbedder, FakeLLM

OCR_TEXT = "বাসা ছাড়ার অন্তত ৬০ দিন আগে নোটিশ দিতে হবে। Notice period is 60 days."


class FakeOCR:
    def __init__(self, text: str = OCR_TEXT) -> None:
        self.text = text
        self.calls: list[tuple[int, str]] = []

    def image_to_text(self, data: bytes, mime_type: str) -> str:
        self.calls.append((len(data), mime_type))
        return self.text


def scanned_pdf(pages: int = 2) -> bytes:
    """A PDF whose pages hold only a picture, like a phone scan."""
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), False)
    pixmap.clear_with(200)
    doc = pymupdf.open()
    for _ in range(pages):
        page = doc.new_page()
        page.insert_image(page.rect, pixmap=pixmap)
    data: bytes = doc.tobytes()
    return data


def png_bytes() -> bytes:
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
    pixmap.clear_with(255)
    data: bytes = pixmap.tobytes("png")
    return data


@pytest.mark.parametrize(
    ("name", "ok"),
    [
        ("a.pdf", True),
        ("photo.JPG", True),
        ("x.jpeg", True),
        ("s.png", True),
        ("w.webp", True),
        ("notes.txt", False),
        ("doc.docx", False),
    ],
)
def test_supported_extensions(name: str, ok: bool) -> None:
    assert is_supported(name) is ok


def test_image_is_ocrd_into_one_page() -> None:
    ocr = FakeOCR()
    pages = load_file_bytes(png_bytes(), source_name="notice.png", ocr=ocr)
    assert len(pages) == 1
    assert pages[0].page == 1 and pages[0].source == "notice.png"
    assert "৬০ দিন" in pages[0].text
    assert ocr.calls[0][1] == "image/png"


def test_image_without_ocr_gives_clear_error() -> None:
    with pytest.raises(ValueError, match="OCR"):
        load_file_bytes(png_bytes(), source_name="notice.jpg", ocr=None)


def test_unsupported_type_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        load_file_bytes(b"hi", source_name="notes.txt")


def test_scanned_pdf_pages_are_ocrd_with_page_numbers() -> None:
    ocr = FakeOCR()
    pages = load_pdf_bytes(scanned_pdf(2), source_name="scan.pdf", ocr=ocr)
    assert [p.page for p in pages] == [1, 2]
    assert len(ocr.calls) == 2
    assert all(mime == "image/png" for _, mime in ocr.calls)


def test_scanned_pdf_without_ocr_is_skipped() -> None:
    assert load_pdf_bytes(scanned_pdf(1), source_name="scan.pdf", ocr=None) == []


def test_text_pdf_pages_do_not_call_ocr() -> None:
    from tests.conftest import SAMPLES

    ocr = FakeOCR()
    load_pdf_bytes((SAMPLES / "internship_policy_en.pdf").read_bytes(), source_name="a", ocr=ocr)
    assert ocr.calls == []


def test_uploaded_image_can_be_searched_and_cited(settings: Settings, tmp_path: Path) -> None:
    llm = FakeLLM("৬০ দিন আগে নোটিশ দিতে হবে [1]।")
    pipeline = RAGPipeline(settings, FakeEmbedder(), llm, ocr=FakeOCR())
    assert pipeline.add_file_bytes(png_bytes(), source_name="rent_photo.jpg") > 0
    answer = pipeline.ask("নোটিশ কত দিন আগে দিতে হবে?")
    assert answer.citations[0].source == "rent_photo.jpg"
    assert pipeline.document_path("rent_photo.jpg").is_file()


def test_ocr_page_cap_is_configurable() -> None:
    ocr = FakeOCR()
    pages = load_pdf_bytes(scanned_pdf(3), source_name="scan.pdf", ocr=ocr, max_ocr_pages=1)
    assert [p.page for p in pages] == [1]
    assert len(ocr.calls) == 1


def garbled_pdf() -> bytes:
    doc = pymupdf.open()
    doc.new_page().insert_text((50, 50), "evsjv k e¨vsK cÖavb Kvh©vjq wbe©vnx Kg©KZ©v")
    data: bytes = doc.tobytes()
    return data


def test_garbled_text_layer_is_replaced_by_ocr() -> None:
    ocr = FakeOCR()
    pages = load_pdf_bytes(garbled_pdf(), source_name="bijoy.pdf", ocr=ocr)
    assert len(ocr.calls) == 1
    assert "৬০ দিন" in pages[0].text and "Kvh" not in pages[0].text


def test_garbled_text_is_kept_when_ocr_is_missing_or_empty() -> None:
    for ocr in (None, FakeOCR(text="")):
        pages = load_pdf_bytes(garbled_pdf(), source_name="bijoy.pdf", ocr=ocr)
        assert "Kvh" in pages[0].text


def test_healthy_bangla_samples_do_not_call_ocr() -> None:
    from tests.conftest import SAMPLES

    ocr = FakeOCR()
    for path in SAMPLES.glob("*.pdf"):
        load_pdf_bytes(path.read_bytes(), source_name=path.name, ocr=ocr)
    assert ocr.calls == []
