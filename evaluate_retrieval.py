#!/usr/bin/env python3
"""
Retrieval evaluation for the Al-Ghazali RAG system.

Each item in ``eval/retrieval_eval.json`` has a question (Arabic or English,
deliberately paraphrased so it does not copy the source wording) and one or
more *gold phrases* that appear verbatim in the passage that answers it.
A retrieved chunk counts as a hit when its normalised text contains a gold
phrase, so the metric is independent of how the text is chunked.

Metrics
-------
Hit@k   share of questions with a gold passage in the top k
MRR@10  mean reciprocal rank of the first gold passage
ctx     average characters sent to the LLM for the top-5 passages
        (a retriever that returns whole chapters "hits" easily but buries
        the answer in noise, so this column matters as much as Hit@k)

Usage
-----
    python evaluate_retrieval.py                      # hybrid (default config)
    python evaluate_retrieval.py --mode dense         # ablations: dense | bm25
    python evaluate_retrieval.py --legacy             # the original v1 pipeline
    RAG_RERANKER_MODEL=BAAI/bge-reranker-v2-m3 python evaluate_retrieval.py
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence

from al_ghazali_rag import PROJECT_DIR, AlGhazaliRAG, RAGConfig, list_chapter_files
from arabic_text import normalize_arabic

EVAL_FILE = PROJECT_DIR / "eval" / "retrieval_eval.json"


def first_hit_rank(texts: Sequence[str], gold: Sequence[str]) -> int:
    """1-based rank of the first text containing a gold phrase, 0 if none."""
    gold_n = [normalize_arabic(g) for g in gold]
    for rank, text in enumerate(texts, start=1):
        t = normalize_arabic(text)
        if any(g in t for g in gold_n):
            return rank
    return 0


def summarise(ranks: List[int], ctx_chars: List[int]) -> Dict[str, float]:
    n = len(ranks)
    return {
        "n": n,
        "hit@1": sum(1 for r in ranks if r == 1) / n,
        "hit@3": sum(1 for r in ranks if 0 < r <= 3) / n,
        "hit@5": sum(1 for r in ranks if 0 < r <= 5) / n,
        "mrr@10": sum(1 / r for r in ranks if 0 < r <= 10) / n,
        "ctx": sum(ctx_chars) / n,
    }


def print_table(rows: Dict[str, Dict[str, float]]):
    print(f"\n{'subset':<10}{'n':>4}{'Hit@1':>8}{'Hit@3':>8}{'Hit@5':>8}{'MRR@10':>8}{'ctx':>8}")
    for name, m in rows.items():
        print(
            f"{name:<10}{m['n']:>4}{m['hit@1']:>8.2f}{m['hit@3']:>8.2f}"
            f"{m['hit@5']:>8.2f}{m['mrr@10']:>8.3f}{m['ctx']:>8.0f}"
        )


# --------------------------------------------------------------------------- #
# The original (v1) pipeline, reproduced for comparison
# --------------------------------------------------------------------------- #

class LegacyRetriever:
    """all-MiniLM-L6-v2 + split on blank lines (= one chunk per chapter)."""

    def __init__(self, data_dir: Path):
        import numpy as np
        from sentence_transformers import SentenceTransformer

        self.np = np
        self.chunks: List[str] = []
        breaks = ["أما بعد:", "اعلموا - أحسن الله تعالى إرشادكم", "ولم أزل في عنفوان شبابي",
                  "وقد كان التعطش إلى درك حقائق الأمور", "فقلت في نفسي: أولاً إنما مطلوبي العلم"]
        for path in list_chapter_files(data_dir):
            content = path.read_text(encoding="utf-8").strip()
            if path.name.startswith("01_"):
                parts, pos = [], 0
                for b in breaks:
                    nxt = content.find(b, pos)
                    if nxt > pos:
                        parts.append(content[pos:nxt].strip())
                        pos = nxt
                parts.append(content[pos:].strip())
            else:
                parts = [p.strip() for p in content.split("\n\n")]
            self.chunks.extend(p for p in parts if len(p) > 50)
        self.model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        self.emb = self.model.encode(self.chunks, normalize_embeddings=True)

    def retrieve(self, question: str, k: int) -> List[str]:
        q = self.model.encode([question], normalize_embeddings=True)[0]
        order = self.np.argsort(-(self.emb @ q))[:k]
        return [self.chunks[i] for i in order]


# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", default="hybrid", choices=["hybrid", "dense", "bm25"])
    parser.add_argument("--legacy", action="store_true", help="evaluate the original v1 pipeline")
    parser.add_argument("--model", help="override the embedding model")
    parser.add_argument("--verbose", "-v", action="store_true", help="list misses")
    parser.add_argument("--json", help="write per-question results to this file")
    args = parser.parse_args()

    items = json.loads(EVAL_FILE.read_text(encoding="utf-8"))

    if args.legacy:
        retriever = LegacyRetriever(RAGConfig().data_dir)
        print(f"Legacy pipeline: {len(retriever.chunks)} chunks")
        search = lambda q, k: retriever.retrieve(q, k)  # noqa: E731
        label = "legacy (MiniLM, chapter chunks)"
    else:
        config = RAGConfig()
        if args.model:
            config.embedding_model = args.model
        # evaluate in a throw-away index so the real one is never touched
        tmp = tempfile.TemporaryDirectory()
        config.db_dir = Path(tmp.name)
        rag = AlGhazaliRAG(config=config)
        if args.mode == "bm25":  # keyword-only: no need to load the embedding model
            rag.load_text_chunks()
            search = lambda q, k: [rag.chunks[i].text for i, _ in rag.bm25.search(q, k)]  # noqa: E731
        else:
            rag.setup()
            search = lambda q, k: [h["text"] for h in rag.retrieve(q, k, mode=args.mode)]  # noqa: E731
        label = "bm25" if args.mode == "bm25" else f"{args.mode} ({config.embedding_model}" + (
            f" + {config.reranker_model})" if config.reranker_model else ")"
        )

    results, ranks, ctx = [], {"all": [], "ar": [], "en": []}, {"all": [], "ar": [], "en": []}
    for it in items:
        texts = search(it["question"], 10)
        rank = first_hit_rank(texts, it["gold"])
        chars = sum(len(t) for t in texts[:5])
        for key in ("all", it["lang"]):
            ranks[key].append(rank)
            ctx[key].append(chars)
        results.append({"id": it["id"], "lang": it["lang"], "rank": rank, "question": it["question"]})
        if args.verbose and not 0 < rank <= 5:
            print(f"  MISS {it['id']} (rank {rank or '>10'}): {it['question']}")

    print(f"\n=== {label} ===")
    print_table({k: summarise(ranks[k], ctx[k]) for k in ("all", "ar", "en") if ranks[k]})

    if args.json:
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
