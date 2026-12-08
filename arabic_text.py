"""
Arabic text utilities for the Al-Ghazali RAG system.

Classical Arabic text needs some care before it can be searched well:

* The same word is spelled in several ways (أ / إ / آ / ا, ى / ي, ة / ه,
  مائة / مئة), and diacritics (tashkeel) and tatweel are used inconsistently.
* Words carry attached clitics (و، ف، ب، ل، ك، ال) and pronoun suffixes,
  so "فالفلاسفة" and "الفلاسفة" and "فلاسفتهم" never match exactly.

This module provides:

* ``normalize_arabic``  - orthographic normalisation used for lexical search
                          and for evaluation matching (never for display).
* ``tokenize``          - normalisation + stop-word removal + light stemming,
                          used by the BM25 keyword index.
* ``split_sentences``   - sentence splitter that respects Arabic punctuation.

Everything here is pure Python with no external dependencies.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List

# Harakat, tanween, shadda, sukun, dagger alef, Quranic marks.
_DIACRITICS_RE = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"

_CHAR_MAP = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ئ": "ي",
        "ؤ": "و",
        "ة": "ه",
        # Arabic-Indic and Persian digits -> ASCII
        **{chr(0x0660 + i): str(i) for i in range(10)},
        **{chr(0x06F0 + i): str(i) for i in range(10)},
    }
)

# Anything that is not a letter/digit becomes a space for tokenisation.
_NON_WORD_RE = re.compile(r"[^\w\s]|_", re.UNICODE)
_SPACES_RE = re.compile(r"\s+")

# Common function words (already normalised). Kept deliberately small so that
# content-bearing words such as "الله" or "النبي" are never dropped.
ARABIC_STOPWORDS = {
    "في", "من", "علي", "الي", "عن", "مع", "ان", "او", "ام", "ثم", "بل", "لا",
    "لم", "لن", "ما", "ماذا", "متي", "كيف", "اين", "هل", "قد", "لقد", "كان",
    "كانت", "يكون", "تكون", "هو", "هي", "هم", "هن", "انا", "نحن", "انت", "انتم",
    "هذا", "هذه", "ذلك", "تلك", "هولاء", "اولئك", "الذي", "التي", "الذين",
    "اللذين", "اللتين", "اللاتي", "كل", "بعض", "غير", "اذا", "اذ", "لو", "لولا",
    "حتي", "كما", "لما", "عند", "عندما", "بين", "فيه", "فيها", "منه", "منها",
    "عليه", "عليها", "اليه", "به", "بها", "له", "لها", "لهم", "و", "ف", "ب",
    "ل", "ك", "يا", "اما", "الا", "انما", "اي", "ايضا", "قال", "قلت", "فقال",
    "وهو", "وهي", "وقد", "ولا", "وما", "ومن", "وفي", "فان", "وان", "لان",
    "الغزالي", "غزالي",  # present in nearly every question, carries no signal
}

ENGLISH_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "and", "or", "is", "are", "was",
    "were", "be", "what", "why", "how", "who", "when", "where", "which", "did",
    "does", "do", "his", "her", "their", "he", "she", "it", "about", "for",
    "with", "by", "as", "at", "that", "this", "according", "ghazali", "al",
}

_PREFIXES = ("وبال", "وكال", "فبال", "ولل", "فلل", "وال", "فال", "بال", "كال", "لل", "ال")
_SINGLE_PREFIXES = ("و", "ف", "ب", "ل", "ك")
_SUFFIXES = ("هما", "كما", "تين", "تان", "ات", "ون", "ين", "ان", "ها", "هم",
             "هن", "كم", "كن", "نا", "يه", "يا", "ه", "ي")

_SENTENCE_END_RE = re.compile(r"(?<=[.!?؟])\s+")
_CLAUSE_END_RE = re.compile(r"(?<=[،؛,;:])\s+")


def strip_diacritics(text: str) -> str:
    """Remove tashkeel and tatweel but keep letters unchanged."""
    return _DIACRITICS_RE.sub("", text).replace(_TATWEEL, "")


def normalize_arabic(text: str, *, keep_punctuation: bool = False) -> str:
    """
    Orthographic normalisation for search and matching.

    >>> normalize_arabic("إنّ الشُّكوكَ هي المُوصِلة")
    'ان الشكوك هي الموصله'
    """
    text = unicodedata.normalize("NFKC", text)
    text = strip_diacritics(text)
    text = text.translate(_CHAR_MAP)
    # مائة / مئة spelling variants (also inside ثلاثمائة, أربعمائة ...)
    text = text.replace("مايه", "ميه")
    if not keep_punctuation:
        text = _NON_WORD_RE.sub(" ", text)
    return _SPACES_RE.sub(" ", text).strip().lower()


def light_stem(token: str) -> str:
    """
    Light10-style stemmer: strip one clitic prefix and one suffix while
    keeping at least three letters. Light stemming is the standard choice for
    Arabic IR because aggressive root extraction conflates unrelated words.
    """
    if not token or not ("؀" <= token[0] <= "ۿ"):
        return token
    for p in _PREFIXES:
        if token.startswith(p) and len(token) - len(p) >= 3:
            token = token[len(p):]
            break
    else:
        for p in _SINGLE_PREFIXES:
            if token.startswith(p) and len(token) - 1 >= 4:
                token = token[1:]
                break
    for s in _SUFFIXES:
        if token.endswith(s) and len(token) - len(s) >= 3:
            token = token[: -len(s)]
            break
    return token


def tokenize(text: str) -> List[str]:
    """
    Normalise, drop stop words and light-stem. Used for BM25.

    Both the surface form and the stem are emitted when they differ. Stripping
    a one-letter prefix is ambiguous (the ب of "بغداد" is part of the word, the
    ب of "ببغداد" is a preposition), so indexing both forms lets "بغداد" match
    "ببغداد" through the surface/stem pair instead of missing it.
    """
    tokens = []
    for tok in normalize_arabic(text).split():
        if tok in ARABIC_STOPWORDS or tok in ENGLISH_STOPWORDS:
            continue
        if len(tok) < 2:
            continue
        stem = light_stem(tok)
        if stem in ARABIC_STOPWORDS:
            continue
        tokens.append(stem)
        if stem != tok:
            tokens.append(tok)
    return tokens


def stems(text: str) -> List[str]:
    """Stems only (no surface forms) - handy for inspection and tests."""
    return [light_stem(t) for t in normalize_arabic(text).split()
            if t not in ARABIC_STOPWORDS and t not in ENGLISH_STOPWORDS and len(t) >= 2]


def split_sentences(text: str, max_len: int = 600) -> List[str]:
    """
    Split text into sentences on . ! ? ؟ and, for sentences that are still
    longer than ``max_len`` characters, further on clause punctuation (، ؛ :).
    Classical texts often run for hundreds of characters without a full stop.
    """
    sentences: List[str] = []
    for sent in _SENTENCE_END_RE.split(text):
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) <= max_len:
            sentences.append(sent)
            continue
        buf = ""
        for clause in _CLAUSE_END_RE.split(sent):
            if buf and len(buf) + len(clause) + 1 > max_len:
                sentences.append(buf.strip())
                buf = ""
            buf = f"{buf} {clause}" if buf else clause
        if buf.strip():
            sentences.append(buf.strip())
    return sentences


def is_arabic(text: str) -> bool:
    """True when most letters in ``text`` are Arabic."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    arabic = sum(1 for c in letters if "؀" <= c <= "ۿ")
    return arabic / len(letters) > 0.5
