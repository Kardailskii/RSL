"""Сборка фразы из распознанных слов (правила, без LLM)."""


def add(tokens, word, max_len=12):
    """Добавить слово, схлопывая повторы подряд."""
    if not word:
        return tokens
    w = word.strip()
    if not w:
        return tokens
    if tokens and tokens[-1].lower() == w.lower():
        return tokens
    tokens = list(tokens) + [w]
    return tokens[-max_len:]


def text(tokens):
    if not tokens:
        return ""
    s = " ".join(tokens)
    return s[0].upper() + s[1:]


def clear():
    return []
