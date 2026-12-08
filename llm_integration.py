#!/usr/bin/env python3
"""
LLM integration for the Al-Ghazali RAG system.

One small HTTP client covers every supported provider, so the only dependency
is ``requests``:

=============  ======================================  ===================
provider       endpoint                                API key variable
=============  ======================================  ===================
fireworks      api.fireworks.ai (OpenAI-compatible)    FIREWORKS_API_KEY
openai         api.openai.com                          OPENAI_API_KEY
anthropic      api.anthropic.com (Messages API)        ANTHROPIC_API_KEY
ollama         localhost:11434 (OpenAI-compatible)     -
=============  ======================================  ===================

Select with ``LLM_PROVIDER`` and optionally ``LLM_MODEL``, ``LLM_BASE_URL``,
``LLM_TEMPERATURE`` and ``LLM_MAX_TOKENS``.

    from llm_integration import RAGPipeline
    pipeline = RAGPipeline()            # provider from LLM_PROVIDER (default fireworks)
    result = pipeline.answer("ما موقف الغزالي من الصوفية؟")
    print(result["answer"]); print(result["sources"])
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import requests

from al_ghazali_rag import AlGhazaliRAG
from arabic_text import is_arabic

PROVIDERS: Dict[str, Dict[str, Optional[str]]] = {
    "fireworks": {
        "base_url": "https://api.fireworks.ai/inference/v1",
        "model": "accounts/fireworks/models/qwen3-235b-a22b-instruct-2507",
        "key_env": "FIREWORKS_API_KEY",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4.1",
        "key_env": "OPENAI_API_KEY",
    },
    "anthropic": {
        "base_url": "https://api.anthropic.com/v1",
        "model": "claude-sonnet-5-5",
        "key_env": "ANTHROPIC_API_KEY",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "model": "qwen2.5:7b",
        "key_env": None,
    },
}

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)


@dataclass
class LLMConfig:
    provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "fireworks"))
    model: Optional[str] = field(default_factory=lambda: os.getenv("LLM_MODEL"))
    api_key: Optional[str] = None
    base_url: Optional[str] = field(default_factory=lambda: os.getenv("LLM_BASE_URL"))
    # Low temperature: answers must stay close to the quoted sources.
    temperature: float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.2")))
    max_tokens: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "2048")))
    timeout: int = 120

    def __post_init__(self):
        if self.provider not in PROVIDERS:
            raise ValueError(f"Unknown provider '{self.provider}'. Choose one of {list(PROVIDERS)}")
        defaults = PROVIDERS[self.provider]
        self.model = self.model or defaults["model"]
        self.base_url = (self.base_url or defaults["base_url"]).rstrip("/")
        if self.api_key is None and defaults["key_env"]:
            self.api_key = os.getenv(defaults["key_env"])

    @property
    def label(self) -> str:
        return f"{self.provider} ({self.model})"


class LLMError(RuntimeError):
    pass


class LLMClient:
    """Minimal chat client for OpenAI-compatible APIs and Anthropic."""

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        key_env = PROVIDERS[self.config.provider]["key_env"]
        if key_env and not self.config.api_key:
            raise LLMError(f"{key_env} is not set")

    def chat(self, system: str, user: str) -> Dict[str, Any]:
        if self.config.provider == "anthropic":
            return self._anthropic(system, user)
        return self._openai_compatible(system, user)

    def _post(self, url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=self.config.timeout)
        except requests.RequestException as e:
            raise LLMError(f"Request to {self.config.provider} failed: {e}") from e
        if r.status_code >= 400:
            raise LLMError(f"{self.config.provider} returned HTTP {r.status_code}: {r.text[:500]}")
        return r.json()

    def _openai_compatible(self, system: str, user: str) -> Dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        data = self._post(
            f"{self.config.base_url}/chat/completions",
            headers,
            {
                "model": self.config.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
            },
        )
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as e:
            raise LLMError(f"Unexpected response format: {str(data)[:300]}") from e
        return {"text": text, "usage": data.get("usage", {})}

    def _anthropic(self, system: str, user: str) -> Dict[str, Any]:
        data = self._post(
            f"{self.config.base_url}/messages",
            {
                "Content-Type": "application/json",
                "x-api-key": self.config.api_key or "",
                "anthropic-version": "2023-06-01",
            },
            {
                "model": self.config.model,
                "system": system,
                "messages": [{"role": "user", "content": user}],
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
            },
        )
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        return {"text": text, "usage": data.get("usage", {})}


TRANSLATE_SYSTEM = (
    "You turn questions about al-Ghazali's al-Munqidh min al-Dalal into short "
    "Classical Arabic search queries. Use the vocabulary al-Ghazali himself uses "
    "(e.g. الباطنية، أهل التعليم، السفسطة، الذوق، النبوة). "
    "Reply with the Arabic query only."
)


def clean_answer(text: str) -> str:
    """Drop reasoning blocks and Markdown bold that some models still emit."""
    text = _THINK_RE.sub("", text)
    text = _BOLD_RE.sub(r"\1", text)
    return text.strip()


class RAGPipeline:
    """Retrieve passages, then generate a cited answer."""

    def __init__(
        self,
        llm_config: Optional[LLMConfig] = None,
        rag: Optional[AlGhazaliRAG] = None,
        n_results: int = 5,
        translate_queries: Optional[bool] = None,
    ):
        self.llm_config = llm_config or LLMConfig()
        self.llm = LLMClient(self.llm_config)
        self.n_results = n_results
        # The text is Arabic: for questions in other languages, also search with
        # an Arabic rendering of the question (keyword search needs it).
        if translate_queries is None:
            translate_queries = os.getenv("RAG_TRANSLATE_QUERIES", "1") != "0"
        self.translate_queries = translate_queries
        self.rag = rag
        if self.rag is None:
            self.rag = AlGhazaliRAG()
            self.rag.setup()

    @property
    def provider(self) -> str:
        return self.llm_config.label

    def arabic_search_query(self, question: str) -> Optional[str]:
        """Arabic search query for a non-Arabic question (None if not needed or on failure)."""
        if not self.translate_queries or is_arabic(question):
            return None
        try:
            text = clean_answer(self.llm.chat(TRANSLATE_SYSTEM, question)["text"])
        except LLMError:
            return None
        text = text.strip().splitlines()[0] if text.strip() else ""
        return text if is_arabic(text) else None

    def answer(self, question: str, n_results: Optional[int] = None) -> Dict[str, Any]:
        arabic_query = self.arabic_search_query(question)
        # Measured on the English eval questions: searching with the Arabic
        # rendering alone beats fusing it with the English original
        # (Hit@5 1.00 vs 0.92), because the English dense ranking adds noise.
        retrieval = self.rag.query(
            question,
            n_results=n_results or self.n_results,
            search_query=arabic_query,
        )
        reply = self.llm.chat(retrieval["system_prompt"], retrieval["user_message"])
        return {
            "question": retrieval["question"],
            "answer": clean_answer(reply["text"]),
            "sources": retrieval["sources"],
            "passages": [
                {"citation": h["metadata"]["citation"], "text": h["text"], "metadata": h["metadata"]}
                for h in retrieval["hits"]
            ],
            "context": retrieval["context"],
            "prompt": retrieval["prompt"],
            "provider": self.provider,
            "search_query_ar": arabic_query,
            "usage": reply["usage"],
        }

    # ---- compatibility with the v1 interface --------------------------------
    async def complete_rag_query(self, question: str) -> Dict[str, Any]:
        r = self.answer(question)
        return {
            "question": r["question"],
            "retrieved_context": r["context"],
            "full_prompt": r["prompt"],
            "llm_response": r["answer"],
            "sources": r["sources"],
            "provider": r["provider"],
        }


def create_fireworks_tester() -> RAGPipeline:
    """v1 name kept for old scripts."""
    return RAGPipeline(LLMConfig(provider="fireworks"))


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "ما موقف الغزالي من الصوفية؟"
    try:
        pipeline = RAGPipeline()
    except LLMError as e:
        sys.exit(f"❌ {e}")
    result = pipeline.answer(question)
    print(f"\n❓ {result['question']}\n")
    print(result["answer"])
    print("\n📚 المصادر | Sources:")
    for i, s in enumerate(result["sources"], 1):
        print(f"  [{i}] {s}")
    print(f"\n⚙️  {result['provider']}")
