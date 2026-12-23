"""Bangla-aware text helpers: cleaning, tokenising, sentence splitting, language detection.

Why this module exists
----------------------
Generic NLP code quietly breaks Bangla:

* Python's regex ``\\w`` does not match Bangla vowel signs (e.g. ``া``, ``ি``) or the
  hasanta ``্``, because they are combining marks, not letters. So
  ``re.findall(r"\\w+", "বাংলাদেশ")`` returns ``['ব', 'ল', 'দ', 'শ']``. BM25 on those
  "words" is useless. :func:`tokenize` keeps marks inside words.
* Text copied out of PDFs often contains zero-width characters, different Unicode
  forms of the same letter, and glyph-extraction bugs such as a vowel sign printed
  twice (``পরীক্ষাা``). :func:`normalize` repairs the common cases.
* Bangla ends sentences with the danda ``।``, not a full stop.
"""

from __future__ import annotations

import re
import unicodedata

# Bengali Unicode block: U+0980 to U+09FF.
_BN_CHAR = r"\u0980-\u09FF"
_BN_LETTER_RE = re.compile(f"[{_BN_CHAR}]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")

# Dependent vowel signs (kar) that PDF extractors sometimes emit twice in a row.
_VOWEL_SIGNS = "\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc"
_DOUBLED_SIGN_RE = re.compile(f"([{_VOWEL_SIGNS}])\\1+")

HASANTA = "\u09cd"

# Zero-width space, word joiner and BOM carry no meaning for search.
# ZWJ/ZWNJ (U+200D/U+200C) are kept: they change how Bangla conjuncts render.
_INVISIBLE_RE = re.compile("[\u200b\u2060\ufeff\u00ad]")

# A token is a run of Bangla characters (letters + marks + digits) or of Latin
# letters/digits. Numbers like "1,200" or "২০২৭" stay one token.
_TOKEN_RE = re.compile(f"[{_BN_CHAR}\u200c\u200d]+|[A-Za-z0-9]+(?:[.,][0-9]+)*")

# Sentence ends: danda, double danda, ., ?, ! followed by space or end of text.
_SENTENCE_END_RE = re.compile(r"(?<=[।॥.?!])\s+")

_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

# A small stop-word list keeps very common words from dominating BM25 scores.
_STOPWORDS_TEXT = """
a an and are as at be by for from has have in is it of on or that the this to was
were will with what when where which who how does do did can
এবং ও বা যে এর এই সেই কি কী কে করা হবে হয় হয়েছে থেকে জন্য সঙ্গে সাথে তার তাদের
একটি একজন না নয় করে করতে কোন কোনো কত কখন কোথায় কেন
"""
# NFC-normalised so they match tokens, which are normalised too (য় has two encodings).
STOPWORDS: frozenset[str] = frozenset(
    unicodedata.normalize("NFC", w) for w in _STOPWORDS_TEXT.split()
)


def normalize(text: str) -> str:
    """Clean text extracted from a PDF so that search sees one form of each word."""
    text = unicodedata.normalize("NFC", text)
    text = _INVISIBLE_RE.sub("", text)
    text = _DOUBLED_SIGN_RE.sub(r"\1", text)
    text = _join_broken_lines(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _join_broken_lines(text: str) -> str:
    """Re-join Bangla words that a PDF split across lines.

    Two patterns are common: a line that ends in hasanta (the next letter belongs
    to the same conjunct), and a line that holds only one or two Bangla letters
    (a fragment of the previous word).
    """
    text = re.sub(f"{HASANTA}\\s*\\n\\s*", HASANTA, text)
    lines = text.split("\n")
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        is_fragment = 0 < len(stripped) <= 2 and all(_BN_LETTER_RE.match(c) for c in stripped)
        if out and is_fragment:
            out[-1] = out[-1].rstrip() + stripped
        else:
            out.append(line)
    return "\n".join(out)


# Symbols that Bijoy-encoded fonts (SutonnyMJ) use as Bangla glyphs: "বাংলাদেশ" is stored
# as "evsjv‡`k". Accented letters are left out, so French or German text is not flagged.
_BIJOY_SYMBOL_RE = re.compile("[‡†¨©ª«¬®¯°±²³µ¶¸¹º»¼½¾¿×÷]")
_BN_WORD_RE = re.compile(f"[{_BN_CHAR}\u200c\u200d]+")
# Sequences real Bangla never has: a sign with no letter before it, a vowel sign after
# hasanta, or two vowel signs in a row.
_BN_SIGN = "\u09be-\u09cc"
_IMPOSSIBLE_RE = re.compile(
    f"(?<![{_BN_CHAR}\u200c\u200d])[\u0981-\u0983{_BN_SIGN}{HASANTA}]"
    f"|{HASANTA}[{_BN_SIGN}]|[{_BN_SIGN}]{{2}}"
)
# On real notices, garbled pages scored 8% or more on these checks and healthy ones under 1%.
_GARBLED_SHARE = 0.04


def looks_garbled(text: str) -> bool:
    """Guess whether a PDF's text layer is unreadable although the page looks fine.

    Two causes are common in Bangladeshi notices: old Bijoy fonts, which store Bangla as
    Latin characters, and Unicode fonts whose PDF maps glyphs to the wrong letters.
    """
    letters = sum(c.isalpha() for c in text)
    if letters and len(_BIJOY_SYMBOL_RE.findall(text)) / letters >= _GARBLED_SHARE:
        return True
    words = len(_BN_WORD_RE.findall(text))
    if not words:
        return False
    # Wrong glyph maps often give code points that Unicode has never assigned.
    unassigned = sum(unicodedata.category(c) == "Cn" for c in _BN_LETTER_RE.findall(text))
    return (unassigned + len(_IMPOSSIBLE_RE.findall(text))) / words >= _GARBLED_SHARE


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Split text into lowercase search tokens without breaking Bangla words."""
    text = normalize(text).lower().translate(_BN_DIGITS)
    tokens = _TOKEN_RE.findall(text)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def split_sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation, including the Bangla danda (।)."""
    parts = _SENTENCE_END_RE.split(text.replace("\n", " "))
    return [p.strip() for p in parts if p.strip()]


# Words that almost every English question contains. Banglish questions
# ("basa charar koto din age janate hobe?") contain none of them.
_ENGLISH_MARKERS_TEXT = """
what when where which who whom whose why how is are was were do does did can could
should would will the a an of to in for on with from by about any there this that
my your i you it
"""
_ENGLISH_MARKERS = frozenset(_ENGLISH_MARKERS_TEXT.split())


def looks_like_banglish(text: str) -> bool:
    """Guess whether Latin-script text is Bangla typed in English letters.

    A cheap heuristic: the text has Latin letters, no Bangla letters, at least
    two words, and none of the most common English function words.
    """
    if _BN_LETTER_RE.search(text) or not _LATIN_LETTER_RE.search(text):
        return False
    words = re.findall(r"[a-z]+", text.lower())
    return len(words) >= 2 and not any(w in _ENGLISH_MARKERS for w in words)


def detect_language(text: str) -> str:
    """Return 'bn' if the text is largely Bangla script, otherwise 'en'.

    The threshold is low (30% of letters) because Bangla questions often contain
    English terms, e.g. "CGPA কত?" is a Bangla question.
    """
    bn = len(_BN_LETTER_RE.findall(text))
    latin = len(_LATIN_LETTER_RE.findall(text))
    return "bn" if bn > 0 and bn >= 0.3 * (bn + latin) else "en"
