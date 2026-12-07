"""LLM-слой: глоссы РЖЯ -> естественная русская фраза.

Локальная Ollama, HTTP /api/chat. Без сервера translate() возвращает None,
и live2 показывает обычные глоссы.
"""

from __future__ import annotations

import json
import os
import threading
import urllib.request

DEFAULT_URL = os.environ.get("RSL_LLM_URL", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("RSL_LLM_MODEL", "qwen2.5:3b-instruct")
DEFAULT_TIMEOUT = 2.5

SYSTEM = (
    "Ты переводишь последовательность жестов русского жестового языка в естественную "
    "русскую фразу. Не добавляй факты, которых нет во входе. Сохраняй порядок и смысл. "
    "Разметка входа: «СЛОВО: x» — жест-слово; «БУКВА: x» — одна дактильная буква; "
    "«БУКВЫ: x» — слово, показанное по буквам, сложи его в обычное слово. "
    "Одиночная БУКВА среди СЛОВ — шум распознавания: игнорируй её, не придумывай из неё "
    "имя, название или новое слово. Токен ш(щ) — буква Ш или Щ: выбери по смыслу слова. "
    "Не опускай приветствия и смысловые слова входа. "
    "Верни только готовую фразу, без кавычек и пояснений."
)

FEWSHOT = (
    ("я идти магазин", "Я иду в магазин."),
    ("ты хотеть пить", "Ты хочешь пить."),
    ("ш(щ)ука жить вода", "Щука живёт в воде."),
    ("я любить ш(щ)ить", "Я люблю шить."),
    ("мы видеть друг", "Мы видим друг друга."),
    ("СЛОВО: утро\nБУКВА: ф\nСЛОВО: добрый", "Утро доброе."),
    ("СЛОВО: я\nБУКВЫ: дом\nСЛОВО: идти", "Я иду домой."),
    ("СЛОВО: добрый\nСЛОВО: вечер\nСЛОВО: я\nСЛОВО: пить\nСЛОВО: вода",
     "Добрый вечер, я пью воду."),
    ("СЛОВО: я\nБУКВЫ: миша", "Я Миша."),
)

_cache: dict[str, str] = {}
_lock = threading.Lock()


TAGS = {"word": "СЛОВО", "letter": "БУКВА", "spelled": "БУКВЫ"}

GREETINGS = {
    ("добрый", "утро"): "Доброе утро",
    ("добрый", "день"): "Добрый день",
    ("добрый", "вечер"): "Добрый вечер",
}


def split_greeting(items):
    """Отделяет приветствие от остальной фразы, чтобы LLM его не теряла."""
    if len(items) >= 2 and items[0][0] == "word" and items[1][0] == "word":
        phrase = GREETINGS.get((items[0][1].lower(), items[1][1].lower()))
        if phrase:
            return phrase, items[2:]
    return "", items



def render(items):
    """Поток (вид, текст) → размеченный вход для LLM."""
    return "\n".join(f"{TAGS.get(kind, 'СЛОВО')}: {text}" for kind, text in items)


def payload_text(user_text, model=DEFAULT_MODEL):
    messages = [{"role": "system", "content": SYSTEM}]
    for gloss, phrase in FEWSHOT:
        messages.append({"role": "user", "content": gloss})
        messages.append({"role": "assistant", "content": phrase})
    messages.append({"role": "user", "content": user_text})
    return {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 64},
    }


def payload(tokens, model=DEFAULT_MODEL):
    return payload_text(" ".join(tokens), model)


def _http(body, url, timeout):
    req = urllib.request.Request(
        url.rstrip("/") + "/api/chat",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return (data.get("message") or {}).get("content", "")


def clean(text):
    text = " ".join(str(text).strip().split())
    return text.strip('"«»\'').strip()


def _translate_text(user_text, key, model, url, timeout, transport):
    with _lock:
        if key in _cache:
            return _cache[key]
    try:
        raw = (transport or _http)(payload_text(user_text, model), url, timeout)
    except Exception:
        return None
    text = clean(raw)
    if not text:
        return None
    with _lock:
        _cache[key] = text
    return text


def translate(tokens, model=DEFAULT_MODEL, url=DEFAULT_URL,
              timeout=DEFAULT_TIMEOUT, transport=None):
    """Возвращает фразу или None, если LLM недоступна/ответила пусто."""
    toks = [str(t).strip() for t in tokens if str(t).strip()]
    if not toks:
        return ""
    user = " ".join(toks)
    return _translate_text(user, user + "|" + model, model, url, timeout, transport)


def translate_items(items, model=DEFAULT_MODEL, url=DEFAULT_URL,
                    timeout=DEFAULT_TIMEOUT, transport=None):
    """Типизированный вход: (word|letter|spelled, текст) — LLM знает, где буква."""
    items = [(str(k), str(t)) for k, t in items if str(t).strip()]
    if not items:
        return ""
    greeting, rest = split_greeting(items)
    if greeting and not rest:
        return greeting + "."
    if not rest:
        return ""
    user = render(rest)
    text = _translate_text(user, user + "|" + model, model, url, timeout, transport)
    if not greeting:
        return text
    if text is None:
        return None
    body = text.rstrip(".").strip()
    if body:
        body = body[0].lower() + body[1:]
        return f"{greeting}, {body}."
    return greeting + "."


def available(url=DEFAULT_URL, timeout=0.4):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/tags", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def warmup(model=DEFAULT_MODEL, url=DEFAULT_URL, timeout=120.0, transport=None):
    """Первый запрос грузит модель в память — иначе live ловит таймаут."""
    try:
        return translate(["я"], model=model, url=url, timeout=timeout, transport=transport)
    except Exception:
        return None


class Worker:
    """Фоновый перевод: UI не ждёт модель."""

    def __init__(self, model=DEFAULT_MODEL, url=DEFAULT_URL, timeout=DEFAULT_TIMEOUT,
                 transport=None):
        self.model = model
        self.url = url
        self.timeout = timeout
        self.transport = transport
        self._result = None
        self._busy = False
        self._lock = threading.Lock()

    def submit(self, items):
        items = list(items)
        with self._lock:
            if self._busy:
                return False
            self._busy = True
        threading.Thread(target=self._run, args=(items,), daemon=True).start()
        return True

    def _run(self, items):
        typed = bool(items) and isinstance(items[0], (tuple, list))
        key = render(items) if typed else " ".join(items)
        try:
            if typed:
                text = translate_items(items, self.model, self.url, self.timeout, self.transport)
            else:
                text = translate(items, self.model, self.url, self.timeout, self.transport)
        except Exception:
            text = None
        with self._lock:
            self._result = (key, text)
            self._busy = False

    @property
    def busy(self):
        with self._lock:
            return self._busy

    def poll(self):
        with self._lock:
            result, self._result = self._result, None
        return result
