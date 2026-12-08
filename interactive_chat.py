#!/usr/bin/env python3
"""
Al-Ghazali RAG - interactive command-line chat.

    export FIREWORKS_API_KEY=...        # or LLM_PROVIDER=anthropic|openai|ollama
    python interactive_chat.py

Commands: help, sources (show the passages behind the last answer),
history, clear, quit.
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

from llm_integration import LLMError, RAGPipeline

SESSIONS_DIR = Path(__file__).resolve().parent / "sessions"

HELP = """
Ask any question about "المنقذ من الضلال" in Arabic or English.

Commands:
  sources   show the full passages used for the last answer
  history   list questions asked in this session
  clear     clear the screen
  quit      exit (the session is saved to sessions/)

Examples:
  ما هو موقف الغزالي من الصوفية؟
  لماذا ترك الغزالي التدريس في بغداد؟
  How did Al-Ghazali overcome his skeptical crisis?
"""


def main():
    try:
        pipeline = RAGPipeline()
    except LLMError as e:
        sys.exit(f"❌ {e}")

    history = []
    last = None
    started = datetime.now()
    print("\n🕌 محاور كتاب المنقذ من الضلال | Al-Ghazali RAG chat")
    print(f"⚙️  {pipeline.provider}  —  type 'help' for commands\n")

    while True:
        try:
            question = input("🤔 سؤالك | Your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if not question:
            continue
        cmd = question.lower()
        if cmd in {"quit", "exit", "q"}:
            break
        if cmd == "help":
            print(HELP)
            continue
        if cmd == "clear":
            os.system("cls" if os.name == "nt" else "clear")
            continue
        if cmd == "history":
            for i, item in enumerate(history, 1):
                print(f"  {i}. [{item['time']}] {item['question']}")
            continue
        if cmd == "sources":
            if not last:
                print("No answer yet.")
                continue
            for i, p in enumerate(last["passages"], 1):
                print(f"\n[{i}] {p['citation']}\n{p['text']}")
            continue

        try:
            last = pipeline.answer(question)
        except LLMError as e:
            print(f"❌ {e}")
            continue
        print("\n" + "=" * 60)
        print(last["answer"])
        print("\n📚 المصادر | Sources:")
        for i, s in enumerate(last["sources"], 1):
            print(f"  [{i}] {s}")
        print("=" * 60 + "\n")
        history.append(
            {
                "time": datetime.now().strftime("%H:%M:%S"),
                "question": question,
                "answer": last["answer"],
                "sources": last["sources"],
            }
        )

    if history:
        SESSIONS_DIR.mkdir(exist_ok=True)
        path = SESSIONS_DIR / f"chat_{started:%Y%m%d_%H%M%S}.json"
        path.write_text(
            json.dumps({"provider": pipeline.provider, "conversation": history}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"💾 Session saved to {path}")


if __name__ == "__main__":
    main()
