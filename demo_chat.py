#!/usr/bin/env python3
"""
Al-Ghazali RAG - non-interactive demo: answers three sample questions.

    export FIREWORKS_API_KEY=...        # or LLM_PROVIDER=anthropic|openai|ollama
    python demo_chat.py
"""

import sys

from llm_integration import LLMError, RAGPipeline

QUESTIONS = [
    "ما هو موقف الغزالي من الصوفية؟",
    "لماذا ترك الغزالي التدريس في بغداد؟",
    "What is Al-Ghazali's opinion on philosophy?",
]


def main():
    try:
        pipeline = RAGPipeline()
    except LLMError as e:
        sys.exit(f"❌ {e}")

    for i, question in enumerate(QUESTIONS, 1):
        print(f"\n{'=' * 60}\n❓ {i}/{len(QUESTIONS)}  {question}\n{'=' * 60}")
        try:
            result = pipeline.answer(question)
        except LLMError as e:
            print(f"❌ {e}")
            continue
        print(result["answer"])
        print("\n📚 المصادر | Sources:")
        for j, s in enumerate(result["sources"], 1):
            print(f"  [{j}] {s}")
    print(f"\n⚙️  {pipeline.provider}")


if __name__ == "__main__":
    main()
