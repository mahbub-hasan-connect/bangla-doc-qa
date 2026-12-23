import re

import pytest

from bangla_doc_qa.text import (
    detect_language,
    looks_garbled,
    looks_like_banglish,
    normalize,
    split_sentences,
    tokenize,
)


def test_python_word_regex_breaks_bangla() -> None:
    # Documents the bug that tokenize() exists to avoid.
    assert re.findall(r"\w+", "বাংলাদেশ") != ["বাংলাদেশ"]


def test_tokenize_keeps_bangla_words_whole() -> None:
    assert tokenize("বাংলাদেশ বিশ্ববিদ্যালয়") == ["বাংলাদেশ", "বিশ্ববিদ্যালয়"]


def test_tokenize_removes_stopwords_and_lowercases() -> None:
    assert tokenize("What is the Exam fee?") == ["exam", "fee"]
    assert "এবং" not in tokenize("পরীক্ষা এবং ফলাফল")


def test_tokenize_maps_bangla_digits_to_ascii() -> None:
    # So "১৫" in a Bangla notice matches "15" in an English question.
    assert tokenize("১৫ জানুয়ারি") == tokenize("15 জানুয়ারি")


def test_tokenize_keeps_numbers_with_separators() -> None:
    assert "1,200" in tokenize("fee is 1,200 taka")
    assert "2.75" in tokenize("CGPA of 2.75")


def test_normalize_collapses_doubled_vowel_sign() -> None:
    assert normalize("পরীক্ষাা") == "পরীক্ষা"


def test_normalize_rejoins_word_split_after_hasanta() -> None:
    assert normalize("দপ্\nতর") == "দপ্তর"


def test_normalize_rejoins_short_bangla_fragment_lines() -> None:
    assert normalize("নিয়ন্ত্রকের দপ্তর\nর") == "নিয়ন্ত্রকের দপ্তরর"


def test_normalize_removes_zero_width_space_and_unifies_unicode_forms() -> None:
    decomposed = "\u09af\u09bc"  # য + nukta
    precomposed = "\u09df"  # য়
    assert normalize(f"নিয{decomposed[1]}ম\u200b") == normalize(f"নি{precomposed}ম")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("প্রথম বাক্য। দ্বিতীয় বাক্য।", ["প্রথম বাক্য।", "দ্বিতীয় বাক্য।"]),
        ("One. Two? Three!", ["One.", "Two?", "Three!"]),
    ],
)
def test_split_sentences(text: str, expected: list[str]) -> None:
    assert split_sentences(text) == expected


@pytest.mark.parametrize(
    ("text", "lang"),
    [("পরীক্ষা কবে?", "bn"), ("When is the exam?", "en"), ("CGPA কত?", "bn"), ("", "en")],
)
def test_detect_language(text: str, lang: str) -> None:
    assert detect_language(text) == lang


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("basa charar koto din aga janate hobe?", True),
        ("internship er jonno CGPA koto lagbe", True),
        ("What is the exam fee?", False),
        ("When does the exam start?", False),
        ("পরীক্ষা কবে?", False),
        ("CGPA কত?", False),
        ("hello", False),
    ],
)
def test_looks_like_banglish(text: str, expected: bool) -> None:
    assert looks_like_banglish(text) is expected


@pytest.mark.parametrize(
    ("text", "garbled"),
    [
        ("evsjv‡`k e¨vsK cÖavb Kvh©vjq gwZwSj, XvKv-1000", True),  # Bijoy font
        ("সু\u09a9াযবাইজরয ডেটা ভযাননজনভন্ট এন্ড", True),  # unassigned code point
        ("বাংলাদেশ ব্াংক িাতরখ", True),  # signs in impossible places
        ("বাংলাদেশ ব্যাংক, প্রধান কার্যালয়, মতিঝিল, ঢাকা-১০০০। তারিখ: ১০ ফেব্রুয়ারি", False),
        ("The exam fee is 1,200 taka. © 2026 University of Dhaka, all rights reserved.", False),
        ("Les étudiants étrangers doivent être présents à l'université.", False),
        ("", False),
    ],
)
def test_looks_garbled(text: str, garbled: bool) -> None:
    assert looks_garbled(text) is garbled
