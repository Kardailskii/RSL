"""Сборка фразы из распознанных слов (правила, без LLM)."""

# Частые слова с неоднозначной буквой Ш/Щ: модель отдаёт «ш(щ)», словарь уточняет.
AMBIG_WORDS = {
    "ш(щ)ука": "щука",
    "ш(щ)ить": "шить",
    "ш(щ)кола": "школа",
    "ш(щ)ётка": "щётка",
    "ш(щ)арф": "шарф",
    "ш(щ)апка": "шапка",
    "ш(щ)ум": "шум",
    "ш(щ)каф": "шкаф",
    "ш(щ)ея": "шея",
    "ш(щ)ило": "шило",
    "ш(щ)ель": "щель",
    "ш(щ)едрый": "щедрый",
}


def resolve(text):
    """Правила для ш(щ) и похожих неоднозначностей, когда LLM недоступна."""
    out = text
    for bad, good in AMBIG_WORDS.items():
        out = out.replace(bad, good)
        out = out.replace(bad[0].upper() + bad[1:], good[0].upper() + good[1:])
    return out


def polish(text):
    s = resolve(" ".join(str(text).split()))
    if not s:
        return ""
    s = s[0].upper() + s[1:]
    if s[-1] not in ".!?":
        s += "."
    return s


def clean_stream(items):
    """Поток (вид, текст) → чистые токены: одиночные буквы-шум выбрасываются,
    серия из 2+ букв склеивается в слово, показанное дактилем."""
    items = [(str(k), str(t)) for k, t in items if t or k == "sep"]
    has_words = any(k == "word" for k, _ in items)
    out = []
    run = []
    for kind, text in items:
        if kind == "sep":
            if run:
                out.append(("spelled", "".join(run)))
                run = []
            continue
        if kind == "letter":
            run.append(text)
            continue
        if run:
            if len(run) >= 2:
                out.append(("spelled", "".join(run)))
            elif not has_words:
                out.append(("letter", run[0]))
            run = []
        if not out or out[-1][1].lower() != text.lower():
            out.append(("word", text))
    if run:
        if len(run) >= 2:
            out.append(("spelled", "".join(run)))
        elif not has_words:
            out.append(("letter", run[0]))
    # Дактильное «Я» — это почти всегда слово «я», а не буква.
    out = [("word", t) if k == "spelled" and t.lower() == "я" else (k, t)
           for k, t in out]
    return out


def phrase_text(items):
    """Готовая строка для показа (без LLM)."""
    parts = []
    for kind, text in clean_stream(items):
        if kind == "spelled" and len(text) > 1:
            text = text[0] + text[1:].lower()
        parts.append(text)
    return resolve(" ".join(parts))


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
