"""Тесты LLM-слоя без сети: транспорт подменяется."""

from __future__ import annotations

import time


def _llm():
    from rsl2 import llm

    return llm


def test_clean_strips_quotes():
    llm = _llm()
    assert llm.clean('  "Я иду в магазин."  ') == "Я иду в магазин."


def test_translate_uses_transport_and_cache():
    llm = _llm()
    calls = []

    def fake(body, url, timeout):
        calls.append(body)
        return "Я иду в магазин."

    tokens = ["я", "идти", "магазин"]
    assert llm.translate(tokens, transport=fake) == "Я иду в магазин."
    assert llm.translate(tokens, transport=fake) == "Я иду в магазин."
    assert len(calls) == 1


def test_translate_returns_none_on_error():
    llm = _llm()
    tokens = ["я", "любить", "ш(щ)ить"]

    def boom(body, url, timeout):
        raise OSError("нет сервера")

    assert llm.translate(tokens, transport=boom) is None


def test_translate_empty_tokens():
    llm = _llm()
    assert llm.translate([]) == ""


def test_worker_returns_text_and_key():
    llm = _llm()

    def fake(body, url, timeout):
        return "Ты хочешь пить."

    w = llm.Worker(transport=fake)
    assert w.submit(["ты", "хотеть", "пить"]) is True
    deadline = time.time() + 5
    got = None
    while time.time() < deadline:
        got = w.poll()
        if got is not None:
            break
        time.sleep(0.01)
    assert got is not None
    key, text = got
    assert key == "ты хотеть пить" and text == "Ты хочешь пить."


def test_prompt_mentions_ambig_and_no_invention():
    llm = _llm()
    body = llm.payload(["ш(щ)ука", "жить", "вода"])
    text = body["messages"][0]["content"]
    assert "ш(щ)" in text
    assert "Не добавляй" in text
    assert body["options"]["temperature"] <= 0.3


def test_typed_items_are_marked_and_cached():
    llm = _llm()
    calls = []

    def fake(body, url, timeout):
        calls.append(body)
        return "Утро доброе."

    items = [("word", "Утро"), ("letter", "Ф"), ("word", "добрый")]
    assert llm.translate_items(items, transport=fake) == "Утро доброе."
    assert llm.translate_items(items, transport=fake) == "Утро доброе."
    assert len(calls) == 1
    user = calls[0]["messages"][-1]["content"]
    assert "СЛОВО: Утро" in user and "БУКВА: Ф" in user


def test_prompt_explains_noise_letters():
    llm = _llm()
    text = llm.payload([])["messages"][0]["content"]
    assert "шум" in text.lower() and "игнорируй" in text.lower()
