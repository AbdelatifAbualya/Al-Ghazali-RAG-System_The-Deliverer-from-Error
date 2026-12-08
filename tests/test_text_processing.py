"""Fast tests (no models, no network): normalisation, chunking, BM25, fusion."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from al_ghazali_rag import (  # noqa: E402
    BM25Index,
    RAGConfig,
    chunk_text,
    load_chunks,
    parse_sections,
    reciprocal_rank_fusion,
)
from arabic_text import light_stem, normalize_arabic, split_sentences, stems, tokenize  # noqa: E402


# ---- arabic_text ---------------------------------------------------------

def test_normalize_removes_diacritics_and_unifies_letters():
    assert normalize_arabic("إنّ الشُّكوكَ هي المُوصِلة") == "ان الشكوك هي الموصله"
    assert normalize_arabic("أحمد وآدم وإبراهيم") == "احمد وادم وابراهيم"
    assert normalize_arabic("مستشفى") == "مستشفي"


def test_normalize_unifies_hundred_spellings_and_digits():
    assert normalize_arabic("ثلاثمائة") == normalize_arabic("ثلاثمئة")
    assert normalize_arabic("١٢٣") == "123"


def test_stems_match_clitic_variants():
    assert stems("الفلاسفة") == stems("فالفلاسفة") == stems("وللفلاسفة")


def test_tokenize_matches_ambiguous_one_letter_prefix():
    # "بغداد" starts with ب as part of the word; "ببغداد" has the preposition
    assert set(tokenize("بغداد")) & set(tokenize("ببغداد"))


def test_tokenize_drops_stopwords():
    assert tokenize("ما هو رأي الغزالي في الفلسفة") == tokenize("رأي الفلسفة")


def test_light_stem_keeps_short_words():
    assert light_stem("علم") == "علم"
    assert len(light_stem("والكتاب")) >= 3


def test_split_sentences_breaks_long_sentences_on_clauses():
    text = "، ".join(["كلمة طويلة جدا"] * 100) + "."
    parts = split_sentences(text, max_len=200)
    assert len(parts) > 1
    assert all(len(p) <= 220 for p in parts)


# ---- chunking ------------------------------------------------------------

def test_parse_sections_ignores_basmala_and_joins_wrapped_lines():
    content = "[بسم الله الرحمن الرحيم]\nسطر أول\nمكمل للسطر.\n[فصل]\nنص الفصل."
    title, sections = parse_sections(content, "العنوان من اسم الملف")
    assert title == "العنوان من اسم الملف"
    assert sections[0] == ("العنوان من اسم الملف", "سطر أول مكمل للسطر.")
    assert sections[1] == ("فصل", "نص الفصل.")


def test_chunk_text_respects_sizes_and_overlaps():
    sentences = [f"هذه الجملة رقم {i} وهي جملة متوسطة الطول للاختبار." for i in range(60)]
    chunks = chunk_text(" ".join(sentences), target=400, max_chars=600, min_chars=100, overlap=1)
    assert len(chunks) > 3
    assert all(len(c) <= 700 for c in chunks)
    # consecutive chunks share exactly the overlap sentence
    assert chunks[0].split(". ")[-1].rstrip(".") in chunks[1]


def test_corpus_chunks_are_focused_and_complete():
    chunks = load_chunks(RAGConfig())
    assert len(chunks) > 100, "chapters must be split into many passages"
    assert max(len(c.text) for c in chunks) < 1500
    assert {c.chapter_number for c in chunks} == {f"{i:02d}" for i in range(1, 11)}
    assert len({c.id for c in chunks}) == len(chunks)
    mizan = [c for c in chunks if c.chapter_number == "10"]
    assert all(c.book == "ميزان العمل" for c in mizan)


def test_every_eval_gold_phrase_is_in_some_chunk():
    chunks = [normalize_arabic(c.text) for c in load_chunks(RAGConfig())]
    items = json.loads((ROOT / "eval" / "retrieval_eval.json").read_text(encoding="utf-8"))
    for it in items:
        golds = [normalize_arabic(g) for g in it["gold"]]
        assert any(g in c for g in golds for c in chunks), it["id"]


# ---- retrieval building blocks -------------------------------------------

def test_bm25_finds_lexical_match_despite_clitics():
    docs = ["الكلام في علم الطبيعة", "قال الفلاسفة إن العالم قديم", "طريق الصوفية علم وعمل"]
    index = BM25Index(docs)
    top, score = index.search("ما رأي الفلاسفة في قدم العالم؟", 3)[0]
    assert top == 1 and score > 0
    assert index.search("xyz", 3) == []


def test_reciprocal_rank_fusion_rewards_agreement():
    fused = reciprocal_rank_fusion([([1, 2, 3], 1.0), ([3, 1, 4], 1.0)])
    order = [i for i, _ in fused]
    assert order[0] == 1
    assert set(order) == {1, 2, 3, 4}
