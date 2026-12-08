#!/usr/bin/env python3
"""
Al-Ghazali RAG System - المنقذ من الضلال
=========================================

Retrieval-Augmented Generation over Al-Ghazali's "المنقذ من الضلال"
(The Deliverer from Error) plus a passage from "ميزان العمل".

Pipeline
--------
1. Loading      Chapter files in ``data/`` (``NN_title.txt``). Bracketed lines
                such as ``[الصنف الأول]`` are treated as section headings.
2. Chunking     Sentence-aware chunks of ~700 characters with one sentence of
                overlap, never crossing a section boundary. Every chunk keeps
                its book / chapter / section so it can be cited precisely.
3. Embedding    A multilingual model (default ``intfloat/multilingual-e5-base``)
                so Arabic passages and Arabic *or English* questions share one
                vector space. Chapter and section titles are prepended to each
                passage before embedding (contextual chunk headers).
4. Indexing     ChromaDB with cosine distance, plus an in-memory BM25 index
                over normalised, light-stemmed Arabic tokens. The index is
                fingerprinted (model + chunking + text) and rebuilt
                automatically whenever any of those change.
5. Retrieval    Hybrid search: dense + BM25 merged with Reciprocal Rank Fusion,
                optionally re-scored by a multilingual cross-encoder.
6. Prompting    Numbered sources with full citations; the model is told to
                answer only from them and to cite them as [1], [2], ...

Usage
-----
    python al_ghazali_rag.py "ما رأي الغزالي في الفلسفة؟"
    python al_ghazali_rag.py --rebuild

    from al_ghazali_rag import AlGhazaliRAG
    rag = AlGhazaliRAG()
    rag.setup()
    result = rag.query("لماذا ترك الغزالي التدريس في بغداد؟")
    print(result["prompt"])
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from arabic_text import is_arabic, split_sentences, tokenize

PROJECT_DIR = Path(__file__).resolve().parent

BOOK_MUNQIDH = "المنقذ من الضلال"
BOOK_MIZAN = "ميزان العمل"

_HEADING_RE = re.compile(r"^\s*\[(.+?)\]\s*$")
_CHAPTER_FILE_RE = re.compile(r"^(\d{2})_.+\.txt$")


# --------------------------------------------------------------------------- #
# Configuration and data model
# --------------------------------------------------------------------------- #

@dataclass
class RAGConfig:
    """All tunables in one place. Every field can be set via environment."""

    data_dir: Path = field(default_factory=lambda: Path(os.getenv("RAG_DATA_DIR", PROJECT_DIR / "data")))
    db_dir: Path = field(default_factory=lambda: Path(os.getenv("RAG_DB_DIR", PROJECT_DIR / "chroma_db")))
    collection_name: str = "al_ghazali"

    # Multilingual retrieval model. Alternatives: "BAAI/bge-m3" (best, ~2.3 GB),
    # "intfloat/multilingual-e5-small" (fastest, ~470 MB).
    embedding_model: str = field(
        default_factory=lambda: os.getenv("RAG_EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
    )
    # Optional cross-encoder re-ranker, e.g. "BAAI/bge-reranker-v2-m3".
    reranker_model: Optional[str] = field(default_factory=lambda: os.getenv("RAG_RERANKER_MODEL") or None)
    device: str = field(default_factory=lambda: os.getenv("RAG_DEVICE", "cpu"))

    chunk_target_chars: int = 700
    chunk_max_chars: int = 1000
    chunk_min_chars: int = 200
    chunk_overlap_sentences: int = 1

    top_k: int = 5
    candidate_k: int = 20
    rrf_k: int = 60
    dense_weight: float = 1.0
    bm25_weight: float = 1.0


@dataclass
class Chunk:
    id: str
    text: str
    book: str
    filename: str
    chapter_number: str
    chapter_title: str
    section: str
    chunk_number: int
    total_chunks: int = 0

    @property
    def header(self) -> str:
        title = self.chapter_title
        if title.startswith(self.book):
            title = title[len(self.book):].lstrip(" -–:")
        parts = [self.book, title] if title else [self.book]
        if self.section and self.section != self.chapter_title:
            parts.append(self.section)
        return " - ".join(parts)

    @property
    def search_text(self) -> str:
        """Text used for embedding and BM25: header + body."""
        return f"{self.header}\n{self.text}"

    def citation(self) -> str:
        return f"{self.header} (مقطع {self.chunk_number}/{self.total_chunks})"

    def metadata(self) -> Dict[str, Any]:
        """Flat metadata for ChromaDB (scalars only) and for the UIs."""
        return {
            "book": self.book,
            "filename": self.filename,
            "chapter": self.chapter_number,
            "chapter_title": self.chapter_title,
            "section": self.section,
            "chunk_number": self.chunk_number,
            "total_chunks": self.total_chunks,
            "citation": self.citation(),
        }


# --------------------------------------------------------------------------- #
# Loading and chunking
# --------------------------------------------------------------------------- #

def book_for_file(filename: str) -> str:
    return BOOK_MIZAN if "mizan" in filename.lower() else BOOK_MUNQIDH


def list_chapter_files(data_dir: Path) -> List[Path]:
    """Return ``NN_*.txt`` content files in order, skipping ``00_metadata``."""
    files = []
    for path in sorted(Path(data_dir).glob("*.txt")):
        m = _CHAPTER_FILE_RE.match(path.name)
        if m and m.group(1) != "00":
            files.append(path)
    return files


def parse_sections(content: str, fallback_title: str) -> Tuple[str, List[Tuple[str, str]]]:
    """
    Split a chapter into (section_title, body_text) pairs.

    The first bracketed line is the chapter title. Lines inside a section are
    joined with spaces because the source wraps lines mid-sentence.
    """
    chapter_title = ""
    sections: List[Tuple[str, List[str]]] = []
    current_title = ""
    current_lines: List[str] = []

    for raw in content.splitlines():
        line = raw.strip().strip('"')
        if not line:
            continue
        heading = _HEADING_RE.match(line)
        if heading:
            title = heading.group(1).strip()
            if not chapter_title and not current_lines and not sections:
                # a leading basmala is not a chapter title
                chapter_title = "" if title.startswith("بسم الله") else title
                current_title = title
                continue
            if current_lines:
                sections.append((current_title, current_lines))
            current_title, current_lines = title, []
            continue
        current_lines.append(line)

    if current_lines:
        sections.append((current_title, current_lines))

    chapter_title = chapter_title or fallback_title
    return chapter_title, [
        (t if t and not t.startswith("بسم الله") else chapter_title, " ".join(lines))
        for t, lines in sections
    ]


def chunk_text(text: str, target: int, max_chars: int, min_chars: int, overlap: int) -> List[str]:
    """Pack sentences into chunks of ~``target`` chars with sentence overlap."""
    sentences = split_sentences(text, max_len=max_chars)
    if not sentences:
        return []

    chunks: List[List[str]] = []
    current: List[str] = []
    length = 0
    fresh = 0  # sentences in ``current`` that are not overlap from the previous chunk
    for sent in sentences:
        if current and fresh and length >= min_chars and length + len(sent) + 1 > target:
            chunks.append(current)
            current = current[-overlap:] if overlap else []
            # don't let overlap alone exceed half a chunk
            while current and sum(len(s) for s in current) > target // 2:
                current = current[1:]
            length = sum(len(s) + 1 for s in current)
            fresh = 0
        current.append(sent)
        length += len(sent) + 1
        fresh += 1
    if current and fresh:
        chunks.append(current)

    texts = [" ".join(c).strip() for c in chunks]
    # Fold a short tail into the previous chunk instead of leaving a fragment.
    if len(texts) > 1 and len(texts[-1]) < min_chars:
        tail_sents = chunks[-1][overlap:] if overlap else chunks[-1]
        merged = texts[-2] + " " + " ".join(tail_sents)
        if len(merged) <= max_chars + min_chars:
            texts = texts[:-2] + [merged.strip()]
    return texts


def load_chunks(config: RAGConfig) -> List[Chunk]:
    files = list_chapter_files(config.data_dir)
    if not files:
        raise FileNotFoundError(
            f"No chapter files (NN_title.txt) found in {config.data_dir}"
        )

    chunks: List[Chunk] = []
    for path in files:
        content = path.read_text(encoding="utf-8")
        chapter_number = path.name[:2]
        fallback = path.stem[3:].replace("_", " ")
        chapter_title, sections = parse_sections(content, fallback)
        book = book_for_file(path.name)

        file_chunks: List[Chunk] = []
        for section_title, body in sections:
            for text in chunk_text(
                body,
                config.chunk_target_chars,
                config.chunk_max_chars,
                config.chunk_min_chars,
                config.chunk_overlap_sentences,
            ):
                file_chunks.append(
                    Chunk(
                        id=f"{chapter_number}-{len(file_chunks) + 1:03d}",
                        text=text,
                        book=book,
                        filename=path.name,
                        chapter_number=chapter_number,
                        chapter_title=chapter_title,
                        section=section_title,
                        chunk_number=len(file_chunks) + 1,
                    )
                )
        for c in file_chunks:
            c.total_chunks = len(file_chunks)
        chunks.extend(file_chunks)
    return chunks


# --------------------------------------------------------------------------- #
# BM25 keyword index
# --------------------------------------------------------------------------- #

class BM25Index:
    """Okapi BM25 over Arabic-normalised, light-stemmed tokens."""

    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(d)) for d in documents]
        self.doc_len = [sum(d.values()) for d in self.docs]
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.docs else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> List[float]:
        terms = [t for t in tokenize(query) if t in self.idf]
        out = []
        for doc, dl in zip(self.docs, self.doc_len):
            s = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                    s += self.idf[t] * tf * (self.k1 + 1) / denom
            out.append(s)
        return out

    def search(self, query: str, k: int) -> List[Tuple[int, float]]:
        scored = [(i, s) for i, s in enumerate(self.scores(query)) if s > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]


def reciprocal_rank_fusion(
    rankings: Sequence[Tuple[Sequence[int], float]], k: int = 60
) -> List[Tuple[int, float]]:
    """Fuse ranked lists of doc indices: score = Σ w / (k + rank)."""
    fused: Dict[int, float] = {}
    for ranked, weight in rankings:
        for rank, idx in enumerate(ranked, start=1):
            fused[idx] = fused.get(idx, 0.0) + weight / (k + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


# --------------------------------------------------------------------------- #
# Prompting
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT = """أنت باحث متخصص في تراث الإمام أبي حامد الغزالي، تجيب عن الأسئلة اعتماداً على المقاطع المرقّمة المقتبسة من كتبه فقط.

القواعد:
1. اعتمد على المقاطع المقدَّمة وحدها، ولا تُضف معلومات من خارجها ولو كنت تعرفها.
2. وثّق كل معلومة برقم المقطع بين قوسين مربعين مثل [1] أو [2][3].
3. اقتبس عبارة الغزالي بنصها بين علامتي تنصيص عندما تكون هي جوهر الجواب.
4. ميّز بين الكتابين: "المنقذ من الضلال" و"ميزان العمل" عند الإحالة.
5. إذا لم تتضمن المقاطع جواباً كافياً فقل ذلك صراحة، واذكر ما تتضمنه منها فقط.
6. أجب بلغة السؤال: بالعربية الفصحى إن كان السؤال عربياً، وبالإنجليزية إن كان إنجليزياً (مع إبقاء الاقتباسات بالعربية وترجمتها).
7. اكتب نصاً واضحاً بلا تنسيق Markdown (لا تستخدم ** أو #)."""


def format_context(chunks: Sequence[Chunk]) -> str:
    return "\n\n".join(
        f"[{i}] {c.citation()}\n{c.text}" for i, c in enumerate(chunks, start=1)
    )


def build_user_message(question: str, context: str) -> str:
    return (
        "المقاطع المرجعية:\n"
        f"{context}\n\n"
        f"السؤال: {question}\n\n"
        "الإجابة (من المقاطع أعلاه فقط، مع ذكر أرقام المقاطع):"
    )


# --------------------------------------------------------------------------- #
# The RAG system
# --------------------------------------------------------------------------- #

def _model_prefixes(model_name: str) -> Tuple[str, str]:
    """Query/passage prefixes required by some retrieval models."""
    name = model_name.lower()
    if "e5" in name:
        return "query: ", "passage: "
    return "", ""


class AlGhazaliRAG:
    """Hybrid (dense + BM25) RAG over Al-Ghazali's texts."""

    def __init__(self, data_folder: Optional[str] = None, config: Optional[RAGConfig] = None):
        self.config = config or RAGConfig()
        if data_folder:
            self.config.data_dir = Path(data_folder)
        self.chunks: List[Chunk] = []
        self.model = None
        self.reranker = None
        self.client = None
        self.collection = None
        self.bm25: Optional[BM25Index] = None
        self._query_prefix, self._passage_prefix = _model_prefixes(self.config.embedding_model)

    # ---- backward-compatible accessors -------------------------------------
    @property
    def text_chunks(self) -> List[str]:
        return [c.text for c in self.chunks]

    @property
    def collection_name(self) -> str:
        return self.config.collection_name

    @property
    def model_name(self) -> str:
        return self.config.embedding_model

    # ---- setup --------------------------------------------------------------
    def load_text_chunks(self) -> List[str]:
        self.chunks = load_chunks(self.config)
        self.bm25 = BM25Index([c.search_text for c in self.chunks])
        per_file = Counter(c.filename for c in self.chunks)
        print(f"📚 Loaded {len(self.chunks)} chunks from {len(per_file)} files")
        for name, n in per_file.items():
            print(f"   {n:3d}  {name}")
        return self.text_chunks

    def initialize_embedding_model(self):
        from sentence_transformers import SentenceTransformer

        print(f"🤖 Loading embedding model: {self.config.embedding_model}")
        self.model = SentenceTransformer(self.config.embedding_model, device=self.config.device)
        if self.config.reranker_model:
            from sentence_transformers import CrossEncoder

            print(f"🤖 Loading re-ranker: {self.config.reranker_model}")
            self.reranker = CrossEncoder(self.config.reranker_model, device=self.config.device)

    def _fingerprint(self) -> str:
        h = hashlib.sha256()
        cfg = {
            "model": self.config.embedding_model,
            "target": self.config.chunk_target_chars,
            "max": self.config.chunk_max_chars,
            "min": self.config.chunk_min_chars,
            "overlap": self.config.chunk_overlap_sentences,
            "version": 2,
        }
        h.update(json.dumps(cfg, sort_keys=True).encode())
        for c in self.chunks:
            h.update(c.id.encode())
            h.update(c.search_text.encode("utf-8"))
        return h.hexdigest()[:16]

    def _embed(self, texts: List[str], prefix: str, batch_size: int = 16):
        return self.model.encode(
            [prefix + t for t in texts],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 32,
            convert_to_numpy=True,
        )

    def setup_vector_database(self, rebuild: bool = False):
        import chromadb

        self.config.db_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.config.db_dir))
        fingerprint = self._fingerprint()
        name = self.config.collection_name

        existing = None
        try:
            existing = self.client.get_collection(name)
        except Exception:
            pass

        if existing is not None and not rebuild:
            meta = existing.metadata or {}
            if meta.get("fingerprint") == fingerprint and existing.count() == len(self.chunks):
                print(f"✅ Vector index is up to date ({existing.count()} chunks)")
                self.collection = existing
                return
            print("🔄 Corpus, chunking or model changed - rebuilding vector index")
        if existing is not None:
            self.client.delete_collection(name)

        self.collection = self.client.create_collection(
            name,
            metadata={
                "hnsw:space": "cosine",
                "fingerprint": fingerprint,
                "embedding_model": self.config.embedding_model,
            },
        )
        print(f"🔢 Embedding {len(self.chunks)} chunks ...")
        embeddings = self._embed([c.search_text for c in self.chunks], self._passage_prefix)
        self.collection.add(
            ids=[c.id for c in self.chunks],
            documents=[c.text for c in self.chunks],
            metadatas=[c.metadata() for c in self.chunks],
            embeddings=embeddings.tolist(),
        )
        print(f"✅ Indexed {len(self.chunks)} chunks")

    # kept for compatibility with older scripts
    def populate_database(self):
        if self.collection is None:
            self.setup_vector_database()

    def setup(self, rebuild: bool = False):
        self.load_text_chunks()
        self.initialize_embedding_model()
        self.setup_vector_database(rebuild=rebuild)
        print("🎉 RAG system ready")

    # ---- retrieval ----------------------------------------------------------
    def _dense_search(self, question: str, k: int) -> Tuple[List[int], Dict[int, float]]:
        q = self._embed([question], self._query_prefix)
        res = self.collection.query(
            query_embeddings=q.tolist(),
            n_results=min(k, len(self.chunks)),
            include=["distances"],
        )
        index_of = {c.id: i for i, c in enumerate(self.chunks)}
        ranked, sims = [], {}
        for cid, dist in zip(res["ids"][0], res["distances"][0]):
            i = index_of[cid]
            ranked.append(i)
            sims[i] = 1.0 - float(dist)
        return ranked, sims

    def retrieve(
        self,
        question: str,
        top_k: Optional[int] = None,
        mode: str = "hybrid",
        extra_queries: Sequence[str] = (),
    ) -> List[Dict[str, Any]]:
        """
        Retrieve passages.

        ``mode`` is "hybrid" (default), "dense" or "bm25"; the single-retriever
        modes exist for evaluation and debugging. ``extra_queries`` are
        alternative phrasings of the same question (e.g. an Arabic translation
        of an English question); their rankings are fused with the original.
        """
        if self.model is None or self.collection is None or self.bm25 is None:
            raise RuntimeError("System not initialised. Call setup() first.")
        question = (question or "").strip()
        if not question:
            raise ValueError("Question cannot be empty")

        cfg = self.config
        top_k = top_k or cfg.top_k
        cand_k = max(cfg.candidate_k, top_k)

        if mode not in ("hybrid", "dense", "bm25"):
            raise ValueError(f"Unknown retrieval mode: {mode}")

        queries = [question] + [q.strip() for q in extra_queries if q and q.strip()]
        rankings = []
        dense_sims: Dict[int, float] = {}
        bm25_scores: Dict[int, float] = {}
        for q in queries:
            if mode in ("hybrid", "dense"):
                ranked, sims = self._dense_search(q, cand_k)
                rankings.append((ranked, cfg.dense_weight))
                for i, s in sims.items():
                    dense_sims[i] = max(s, dense_sims.get(i, -1.0))
            if mode in ("hybrid", "bm25"):
                hits = self.bm25.search(q, cand_k)
                rankings.append(([i for i, _ in hits], cfg.bm25_weight))
                for i, s in hits:
                    bm25_scores[i] = max(s, bm25_scores.get(i, 0.0))
        fused_scores = dict(reciprocal_rank_fusion(rankings, k=cfg.rrf_k))
        candidates = sorted(fused_scores, key=fused_scores.get, reverse=True)[:cand_k]

        rerank_scores: Dict[int, float] = {}
        if self.reranker is not None and candidates:
            pairs = [(question, self.chunks[i].search_text) for i in candidates]
            for i, s in zip(candidates, self.reranker.predict(pairs)):
                rerank_scores[i] = float(s)
            candidates.sort(key=lambda i: rerank_scores[i], reverse=True)

        hits = []
        for rank, i in enumerate(candidates[:top_k], start=1):
            c = self.chunks[i]
            hits.append(
                {
                    "rank": rank,
                    "chunk": c,
                    "text": c.text,
                    "metadata": c.metadata(),
                    "dense_similarity": dense_sims.get(i),
                    "bm25_score": bm25_scores.get(i, 0.0),
                    "fused_score": fused_scores.get(i, 0.0),
                    "rerank_score": rerank_scores.get(i),
                }
            )
        return hits

    def query(
        self,
        question: str,
        n_results: Optional[int] = None,
        extra_queries: Sequence[str] = (),
        search_query: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Retrieve context and build the grounded prompt for an LLM.

        ``search_query`` replaces the question for retrieval only (the prompt
        still shows the user's own question). The pipeline passes an Arabic
        rendering of non-Arabic questions here.
        """
        hits = self.retrieve(search_query or question, n_results, extra_queries=extra_queries)
        chunks = [h["chunk"] for h in hits]
        context = format_context(chunks)
        user_message = build_user_message(question.strip(), context)
        return {
            "question": question.strip(),
            "language": "ar" if is_arabic(question) else "en",
            "context": context,
            "system_prompt": SYSTEM_PROMPT,
            "user_message": user_message,
            "prompt": f"{SYSTEM_PROMPT}\n\n{user_message}",
            "hits": hits,
            "retrieved_chunks": [c.text for c in chunks],
            "metadatas": [c.metadata() for c in chunks],
            # cosine distance (1 - similarity); kept for the testing UI
            "distances": [
                1.0 - h["dense_similarity"] if h["dense_similarity"] is not None else 1.0
                for h in hits
            ],
            "sources": [c.citation() for c in chunks],
        }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(description="Al-Ghazali RAG retrieval")
    parser.add_argument("question", nargs="*", help="question to search for")
    parser.add_argument("-k", type=int, default=5, help="number of passages")
    parser.add_argument("--rebuild", action="store_true", help="force re-indexing")
    parser.add_argument("--chunks", action="store_true", help="print chunk statistics and exit")
    parser.add_argument("--prompt", action="store_true", help="print the full LLM prompt")
    args = parser.parse_args(argv)

    rag = AlGhazaliRAG()
    if args.chunks:
        rag.load_text_chunks()
        lens = [len(c.text) for c in rag.chunks]
        print(f"chunks={len(lens)} min={min(lens)} avg={sum(lens)//len(lens)} max={max(lens)}")
        return

    rag.setup(rebuild=args.rebuild)
    if not args.question:
        return
    result = rag.query(" ".join(args.question), n_results=args.k)
    if args.prompt:
        print(result["prompt"])
        return
    for h in result["hits"]:
        dense = h["dense_similarity"]
        print(f"\n#{h['rank']}  {h['metadata']['citation']}")
        print(
            f"    dense={dense if dense is None else round(dense, 3)}  "
            f"bm25={h['bm25_score']:.2f}  fused={h['fused_score']:.4f}"
            + (f"  rerank={h['rerank_score']:.3f}" if h["rerank_score"] is not None else "")
        )
        print("    " + h["text"][:300] + ("…" if len(h["text"]) > 300 else ""))


if __name__ == "__main__":
    main()
