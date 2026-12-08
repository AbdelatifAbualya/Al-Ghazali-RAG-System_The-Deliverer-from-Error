# Al-Ghazali RAG System — المنقذ من الضلال

Retrieval-Augmented Generation over al-Ghazali's intellectual autobiography
**"المنقذ من الضلال"** (*The Deliverer from Error*) plus the passage on
methodological doubt from **"ميزان العمل"** (*The Scale of Action*).
You can ask questions in Arabic or English. The answers come only from the
original Arabic text and cite numbered passages.

## How it works

```
data/NN_*.txt ──► section-aware, sentence-based chunking (~570 chars, 1-sentence overlap)
                     │  each chunk keeps book / chapter / section for citation
                     ▼
        ┌──────────────────────────┐      ┌──────────────────────────────┐
        │ dense: multilingual-e5   │      │ BM25 over normalised,        │
        │ (Arabic ⇄ English space) │      │ light-stemmed Arabic tokens  │
        │ ChromaDB, cosine         │      │                              │
        └────────────┬─────────────┘      └──────────────┬───────────────┘
                     └──── Reciprocal Rank Fusion ───────┘
                                   │  (optional cross-encoder re-ranking)
                                   ▼
                top-5 passages ─► grounded prompt ─► LLM ─► answer with [1][2] citations
```

| Step | What it does | Why |
|---|---|---|
| **Arabic normalisation** (`arabic_text.py`) | Strips tashkeel and tatweel, unifies أ/إ/آ→ا, ى→ي, ة→ه, مائة→مئة, Arabic-Indic digits | The source spells the same word in several ways |
| **Light stemming** | Removes clitics (و، ف، ب، ل، ك، ال) and common suffixes | `فالفلاسفة`, `للفلاسفة` and `الفلاسفة` match each other |
| **Chunking** | Sections come from the `[…]` headings. Text is split into sentences (falling back to clauses after `،` for very long sentences) and packed into ~700-char chunks with one sentence of overlap | Focused passages instead of whole chapters |
| **Contextual headers** | Book, chapter and section are added to each chunk before indexing | Passages can be found by topic and are cited precisely |
| **Multilingual embeddings** | `intfloat/multilingual-e5-base` with the `query:`/`passage:` prefixes | English questions find Arabic passages |
| **Hybrid retrieval** | Dense and BM25 rankings merged with RRF | Exact terms (names, numbers, technical vocabulary) and paraphrases both work |
| **Query translation** | For non-Arabic questions, the LLM writes an Arabic search query that is searched as well | Keyword search can't match English to Arabic on its own |
| **Self-maintaining index** | The index is fingerprinted by model, chunking settings and text, and rebuilt automatically when any of them changes | The vector DB is never stale |
| **Grounded prompt** | System prompt plus numbered passages. The model cites `[n]`, quotes verbatim and says so when the text doesn't answer | Answers you can check against the source |

## Measured retrieval quality

`eval/retrieval_eval.json` holds 34 questions (22 Arabic, 12 English). They
are paraphrased so they don't copy the source wording, and they cover every
chapter. Each question has a gold phrase that appears verbatim in the
answering passage. `python evaluate_retrieval.py` reproduces these numbers:

| Pipeline | Hit@1 | Hit@3 | Hit@5 | MRR@10 | chars sent to LLM (top-5) |
|---|---|---|---|---|---|
| v1: `all-MiniLM-L6-v2`, one chunk per chapter | 0.03 | 0.09 | 0.21 | 0.14 | ~18,000 |
| v2 ablation: dense only (e5-base) | 0.62 | 0.76 | 0.85 | 0.71 | ~3,300 |
| v2 ablation: BM25 only (Arabic questions) | 0.77 | 0.95 | 0.95 | 0.86 | – |
| **v2: hybrid e5-base + BM25** | **0.68** | **0.85** | **0.88** | **0.76** | **~3,150** |

Per language, v2 reaches Hit@5 0.95 / Hit@3 0.95 for Arabic and Hit@5 0.75
for English *without* query translation. Translation needs an LLM, so the
offline benchmark leaves it out. To estimate it, the 12 English questions were
re-run with hand-written Arabic renderings (simulating the LLM step):

| English questions | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| English query only | 0.42 | 0.67 | 0.75 | 0.55 |
| English + Arabic fused | 0.67 | 0.92 | 0.92 | 0.79 |
| **Arabic rendering only (what the pipeline does)** | **0.75** | **1.00** | **1.00** | **0.88** |

Neighbour-chunk boosting (scoring a passage higher when the passages next to
it also match) was tried and rejected: Hit@5 fell from 0.88 to 0.71. See `python evaluate_retrieval.py --mode dense|bm25` for ablations.

### What was wrong in v1

1. **English-only embedding model.** `all-MiniLM-L6-v2` was trained on English, so Arabic text is mostly out-of-vocabulary noise to it.
2. **No real chunking.** Chapters 02–09 contain no blank lines, so splitting on `\n\n` made each chapter (up to 15k characters) a single chunk. That gave 17 chunks for the whole book. The model also truncates input at 256 tokens, so it only "saw" the start of each chapter.
3. **Retrieving 12 of 17 chunks** meant most of the book went into every prompt. This hid the retrieval failure, but it made answers slow, expensive and unfocused.
4. **Distance metric mismatch.** ChromaDB defaulted to L2 distance, while the testing UI treated `1 - distance` as a cosine similarity.
5. **Stale index.** The database was rebuilt only when the chunk *count* changed, so edited text or a changed model silently kept old vectors.
6. **Metadata bug.** `", ".join()` was applied to a string, so concepts were stored as `ا, ل, ش, ...`.
7. **Prompt overfitting.** The prompt hard-coded one specific quotation to look for.
8. **Broken provider code.** OpenAI used a removed SDK call (`ChatCompletion.acreate`), Anthropic `await`ed a synchronous client, and the Claude model ID was retired.
9. **Security.** An API key was committed in the docs. The web UIs injected LLM output as raw HTML (XSS) and ran with `debug=True`.

## Quick start

```bash
pip install -r requirements.txt

# retrieval only - no API key needed
python al_ghazali_rag.py "ما رأي الغزالي في الفلسفة؟"
python rag_testing_interface.py          # http://localhost:5001

# full RAG with an LLM
export FIREWORKS_API_KEY=...             # default provider
python web_interface.py                  # http://localhost:5000
python interactive_chat.py               # terminal chat (type 'sources' to see passages)
python demo_chat.py                      # three sample questions
```

The first run downloads the embedding model (~1.1 GB) and builds `chroma_db/`.

### Choosing the LLM

| `LLM_PROVIDER` | key variable | default `LLM_MODEL` |
|---|---|---|
| `fireworks` (default) | `FIREWORKS_API_KEY` | `accounts/fireworks/models/qwen3-235b-a22b-instruct-2507` |
| `anthropic` | `ANTHROPIC_API_KEY` | `claude-sonnet-5-5` |
| `openai` | `OPENAI_API_KEY` | `gpt-4.1` |
| `ollama` (local) | – | `qwen2.5:7b` |

Other settings: `LLM_MODEL`, `LLM_BASE_URL` (any OpenAI-compatible server),
`LLM_TEMPERATURE` (default 0.2), `LLM_MAX_TOKENS`, and
`RAG_TRANSLATE_QUERIES=0` to turn off query translation.

### Choosing the retrieval models

| variable | default | notes |
|---|---|---|
| `RAG_EMBEDDING_MODEL` | `intfloat/multilingual-e5-base` | `BAAI/bge-m3` is stronger (~2.3 GB). `intfloat/multilingual-e5-small` is the lightest option |
| `RAG_RERANKER_MODEL` | *(off)* | e.g. `BAAI/bge-reranker-v2-m3`, a multilingual cross-encoder |
| `RAG_DEVICE` | `cpu` | `cuda` if you have a GPU |

When you change a model, the index rebuilds automatically on the next start.

### Programmatic use

```python
from al_ghazali_rag import AlGhazaliRAG
rag = AlGhazaliRAG(); rag.setup()
for hit in rag.retrieve("كيف شفي الغزالي من الشك؟", top_k=3):
    print(hit["metadata"]["citation"], hit["text"][:80])

from llm_integration import RAGPipeline
result = RAGPipeline(rag=rag).answer("Why did al-Ghazali leave Baghdad?")
print(result["answer"], result["sources"])
```

## Project layout

```
data/                     source text, one file per chapter (NN_title.txt)
al_ghazali_rag.py         loading, chunking, indexing, hybrid retrieval, prompt
arabic_text.py            Arabic normalisation, light stemming, sentence splitting
llm_integration.py        provider-agnostic LLM client + RAGPipeline
web_interface.py          chat web UI (port 5000)
rag_testing_interface.py  retrieval inspection UI (port 5001)
interactive_chat.py       terminal chat
demo_chat.py              scripted demo
evaluate_retrieval.py     retrieval benchmark (Hit@k, MRR, context size)
eval/retrieval_eval.json  34 gold-labelled questions
tests/                    fast unit tests (pytest, no model download)
```

### Adding another book or chapter

Drop a UTF-8 file named `NN_title.txt` into `data/` (`NN` ≥ 11) and use
`[...]` lines for section headings. Files whose name contains `mizan` are
attributed to ميزان العمل. To attribute other files, extend `book_for_file()`
in `al_ghazali_rag.py`. The index rebuilds on the next run.

## Source

Text: "المنقذ من الضلال", [Shamela](https://shamela.ws/book/9246/1), and a
passage from "ميزان العمل". Licensed under the MIT License (see `LICENSE`).
