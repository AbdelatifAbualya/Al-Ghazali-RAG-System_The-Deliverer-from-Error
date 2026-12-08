"""LLM layer tests with a mocked HTTP layer (no API keys, no models)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import llm_integration as li  # noqa: E402
from al_ghazali_rag import SYSTEM_PROMPT  # noqa: E402


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload, self.status_code, self.text = payload, status, str(payload)

    def json(self):
        return self._payload


class FakeRAG:
    """Stands in for AlGhazaliRAG; records the queries it receives."""

    def __init__(self):
        self.calls = []

    def query(self, question, n_results=None, extra_queries=(), search_query=None):
        self.calls.append((question, search_query))
        return {
            "question": question,
            "system_prompt": SYSTEM_PROMPT,
            "user_message": f"[1] ...\nالسؤال: {question}",
            "prompt": "...",
            "context": "[1] ...",
            "sources": ["المنقذ من الضلال - طرق الصوفية (مقطع 3/17)"],
            "hits": [{"text": "نص", "metadata": {"citation": "المنقذ من الضلال - طرق الصوفية (مقطع 3/17)"}}],
        }


def test_clean_answer_strips_think_and_bold():
    assert li.clean_answer("<think>x</think>\nقال **الغزالي** [1]") == "قال الغزالي [1]"


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    with pytest.raises(li.LLMError):
        li.LLMClient(li.LLMConfig(provider="fireworks"))


def test_unknown_provider():
    with pytest.raises(ValueError):
        li.LLMConfig(provider="nope")


def test_openai_compatible_request(monkeypatch):
    seen = {}

    def fake_post(url, headers, json, timeout):
        seen.update(url=url, headers=headers, json=json)
        return FakeResponse({"choices": [{"message": {"content": "جواب [1]"}}], "usage": {"total_tokens": 5}})

    monkeypatch.setattr(li.requests, "post", fake_post)
    client = li.LLMClient(li.LLMConfig(provider="fireworks", api_key="k"))
    out = client.chat("sys", "user")
    assert out["text"] == "جواب [1]"
    assert seen["url"].endswith("/chat/completions")
    assert seen["headers"]["Authorization"] == "Bearer k"
    assert seen["json"]["messages"][0] == {"role": "system", "content": "sys"}


def test_anthropic_request(monkeypatch):
    seen = {}

    def fake_post(url, headers, json, timeout):
        seen.update(url=url, headers=headers, json=json)
        return FakeResponse({"content": [{"type": "text", "text": "answer"}], "usage": {}})

    monkeypatch.setattr(li.requests, "post", fake_post)
    client = li.LLMClient(li.LLMConfig(provider="anthropic", api_key="k"))
    assert client.chat("sys", "user")["text"] == "answer"
    assert seen["url"].endswith("/messages")
    assert seen["headers"]["x-api-key"] == "k"
    assert seen["json"]["system"] == "sys"


def test_http_error_becomes_llm_error(monkeypatch):
    monkeypatch.setattr(li.requests, "post", lambda *a, **k: FakeResponse({"error": "bad"}, 401))
    client = li.LLMClient(li.LLMConfig(provider="openai", api_key="k"))
    with pytest.raises(li.LLMError):
        client.chat("s", "u")


def test_pipeline_translates_english_questions(monkeypatch):
    replies = iter(["ما سبب خروج الغزالي من بغداد", "He left because ... [1]"])
    monkeypatch.setattr(
        li.requests, "post",
        lambda *a, **k: FakeResponse({"choices": [{"message": {"content": next(replies)}}]}),
    )
    rag = FakeRAG()
    pipe = li.RAGPipeline(li.LLMConfig(provider="fireworks", api_key="k"), rag=rag)
    result = pipe.answer("Why did al-Ghazali leave Baghdad?")
    assert rag.calls == [("Why did al-Ghazali leave Baghdad?", "ما سبب خروج الغزالي من بغداد")]
    assert result["answer"] == "He left because ... [1]"
    assert result["sources"]


def test_pipeline_does_not_translate_arabic(monkeypatch):
    monkeypatch.setattr(
        li.requests, "post",
        lambda *a, **k: FakeResponse({"choices": [{"message": {"content": "جواب"}}]}),
    )
    rag = FakeRAG()
    pipe = li.RAGPipeline(li.LLMConfig(provider="fireworks", api_key="k"), rag=rag)
    pipe.answer("لماذا ترك الغزالي بغداد؟")
    assert rag.calls == [("لماذا ترك الغزالي بغداد؟", None)]
