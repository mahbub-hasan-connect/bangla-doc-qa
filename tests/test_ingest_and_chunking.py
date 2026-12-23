import itertools
from pathlib import Path

import pymupdf
import pytest

from bangla_doc_qa.chunking import chunk_page, chunk_pages
from bangla_doc_qa.ingest import load_pdf
from bangla_doc_qa.schemas import Page
from tests.conftest import SAMPLES


def test_load_pdf_keeps_page_numbers_and_bangla_text() -> None:
    pages = load_pdf(SAMPLES / "exam_notice_bn.pdf")
    assert [p.page for p in pages] == [1, 2, 3]
    first_page = " ".join(pages[0].text.split())
    assert "১৫ জানুয়ারি" in first_page
    assert "দপ্তর" in first_page  # rebuilt from a word the PDF split over three lines
    assert "পরীক্ষাা" not in first_page  # doubled vowel sign repaired
    assert "প্রবেশপত্র" in pages[1].text
    assert all(p.source == "exam_notice_bn.pdf" for p in pages)


def test_load_pdf_skips_pages_without_text(tmp_path: Path) -> None:
    path = tmp_path / "blank.pdf"
    doc = pymupdf.open()
    doc.new_page()
    page = doc.new_page()
    page.insert_text((72, 72), "This page has enough text to be indexed.")
    doc.save(path)
    pages = load_pdf(path)
    assert [p.page for p in pages] == [2]


def test_chunks_respect_size_and_never_cross_pages() -> None:
    pages = load_pdf(SAMPLES / "internship_policy_en.pdf")
    chunks = chunk_pages(pages, chunk_size=200, overlap=40)
    assert len(chunks) > len(pages)
    assert all(len(c.text) <= 200 for c in chunks)
    page_texts = {p.page: p.text.replace("\n", " ") for p in pages}
    for c in chunks:
        assert c.text.split()[0] in page_texts[c.page]


def test_chunk_overlap_repeats_text() -> None:
    text = " ".join(f"Sentence number {i} is here." for i in range(30))
    chunks = chunk_page(Page(source="a.pdf", page=1, text=text), chunk_size=120, overlap=40)
    for prev, nxt in itertools.pairwise(chunks):
        assert nxt.text.split()[0] in prev.text


def test_long_sentence_is_split() -> None:
    page = Page(source="a.pdf", page=1, text="ক" * 1000)
    chunks = chunk_page(page, chunk_size=300, overlap=50)
    assert all(len(c.text) <= 300 for c in chunks)
    assert len(chunks) >= 4


def test_chunk_ids_are_stable_and_unique() -> None:
    page = Page(source="a.pdf", page=2, text="One. Two. Three.")
    first = chunk_page(page, chunk_size=60, overlap=10)
    second = chunk_page(page, chunk_size=60, overlap=10)
    assert [c.id for c in first] == [c.id for c in second]
    assert first[0].id.startswith("a.pdf:p2:")


def test_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValueError, match="overlap"):
        chunk_page(Page(source="a", page=1, text="x"), chunk_size=100, overlap=100)
