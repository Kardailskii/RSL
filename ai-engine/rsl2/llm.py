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
    "Ты переводишь последовательность жестов русского жестового языка (глоссы) "
    "в естественную русскую фразу. Не добавляй факты, которых нет в глоссах. "
    "Сохраняй порядок и смысл. Токен ш(щ) — это буква Ш или Щ: выбери по смыслу слова. "
    "Верни только готовую фразу, без кавычек и пояснений."
)

FEWSHOT = (
    ("я идти магазин", "Я иду в магазин."),
    ("ты хотеть пить", "Ты хочешь пить."),
    ("ш(щ)ука жить вода", "Щука живёт в воде."),
    ("я любить ш(щ)ить", "Я люблю шить."),
    ("мы видеть друг", "Мы видим друг друга."),
)

_cache: dict[str, str] = {}
_lock = threading.Lock()


def payload(tokens, model=DEFAULT_MODEL):
    messages = [{"role": "system", "content": SYSTEM}]
    for gloss, phrase in FEWSHOT:
        messages.append({"role": "user", "content": gloss})
        messages.append({"role": "assistant", "content": phrase})
    messages.append({"role": "user", "content": " ".join(tokens)})
    return {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 64},
    }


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


def translate(tokens, model=DEFAULT_MODEL, url=DEFAULT_URL,
              timeout=DEFAULT_TIMEOUT, transport=None):
    """Возвращает фразу или None, если LLM недоступна/ответила пусто."""
    toks = [str(t).strip() for t in tokens if str(t).strip()]
    if not toks:
        return ""
    key = " ".join(toks) + "|" + model
    with _lock:
        if key in _cache:
            return _cache[key]
    try:
        raw = (transport or _http)(payload(toks, model), url, timeout)
    except Exception:
        return None
    text = clean(raw)
    if not text:
        return None
    with _lock:
        _cache[key] = text
    return text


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

    def submit(self, tokens):
        toks = list(tokens)
        with self._lock:
            if self._busy:
                return False
            self._busy = True
        threading.Thread(target=self._run, args=(toks,), daemon=True).start()
        return True

    def _run(self, tokens):
        key = " ".join(tokens)
        try:
            text = translate(tokens, self.model, self.url, self.timeout, self.transport)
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
