# -*- coding: utf-8 -*-
"""Встроенный корректор имён и известных слов (без внешней LLM).

Задача: если модель собрала `ЯИМА` или `ЛИМА`, а в словаре есть `ДИМА`,
исправить слово на ближайшее имя. Частые слова (`МАМА`, `ОН`, `ДА`, ...)
не исправляются: они проверяются точным совпадением.
При равном расстоянии выбирается имя выше в `names_ru.txt` (порядок = приоритет),
поэтому `МИМА` → `ДИМА`, а не `МИША`.

Словари:
    resources/names_ru.txt
    resources/common_words_ru.txt

Запуск проверки:
    python name_dict.py --demo
"""
from __future__ import annotations

import argparse
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESOURCES = os.path.join(BASE_DIR, "resources")
NAMES_PATH = os.path.join(RESOURCES, "names_ru.txt")
WORDS_PATH = os.path.join(RESOURCES, "common_words_ru.txt")
ENTITIES_PATH = os.path.join(RESOURCES, "entities_ru.txt")


def _load_lines(path):
    """Файл -> список нормализованных слов (UTF-8, # — комментарий)."""
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                out.append(line.upper())
    return out


def _load_unique(path):
    """Как _load_lines, но без дублей и с сохранением порядка (он = приоритет)."""
    seen = set()
    out = []
    for word in _load_lines(path):
        if word not in seen:
            seen.add(word)
            out.append(word)
    return out


def _fold(text):
    """Привести к сравнению: верхний регистр, Ё -> Е."""
    return text.upper().replace("Ё", "Е")


def levenshtein(a, b, max_dist=None):
    """Расстояние Левенштейна; при max_dist можно остановиться раньше."""
    a, b = _fold(a), _fold(b)
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        row_min = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            value = min(previous[j] + 1, current[j - 1] + 1,
                        previous[j - 1] + cost)
            current.append(value)
            row_min = min(row_min, value)
        if max_dist is not None and row_min > max_dist:
            return max_dist + 1
        previous = current
    return previous[-1]


class NameCorrector:
    """Локальный fuzzy-корректор: только имена, с защитой частых слов."""

    def __init__(self, names_path=NAMES_PATH, words_path=WORDS_PATH,
                 entities_path=ENTITIES_PATH):
        # порядок в файле = приоритет при равном расстоянии
        self.names = _load_unique(names_path)
        self.words = set(_load_lines(words_path))
        self.entities = _load_unique(entities_path)
        self.known = set(self.names) | set(self.entities)
        self.candidates = list(self.names)
        seen = set(self.candidates)
        for entity in self.entities:
            if entity not in seen:
                seen.add(entity)
                self.candidates.append(entity)

    @staticmethod
    def _max_dist(token):
        """Для коротких имён — 1 правка, для длинных — 2."""
        return 1 if len(token) <= 6 else 2

    def correct(self, token):
        """Вернуть (исправленное_слово, было_ли_исправление)."""
        token = str(token or "").strip().upper()
        if not token:
            return token, False
        # точное имя или частое слово — не трогаем
        if token in self.known or token in self.words:
            return token, False
        if len(token) < 3:
            return token, False

        folded = _fold(token)
        best_dist = 10 ** 9
        candidates = []
        for name in self.candidates:
            dist = levenshtein(folded, _fold(name), self._max_dist(token))
            if dist < best_dist:
                best_dist = dist
                candidates = [name]
            elif dist == best_dist:
                candidates.append(name)

        if best_dist > self._max_dist(token):
            return token, False
        # при равном расстоянии выбираем первый по приоритету (порядок в файле),
        # а не отказываемся: иначе МИМА не исправляется в ДИМА
        return candidates[0], True


DEFAULT = NameCorrector()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Корректор имён РЖЯ")
    ap.add_argument("--demo", action="store_true", help="показать примеры")
    args = ap.parse_args(argv)
    if args.demo:
        for word in ("ДИМА", "ЯИМА", "ЛИМА", "МИМА", "МАМА", "ОН",
                     "ЮФУ", "ТАГАНРОГ", "ЯНДЕКС", "ЯНДЕК"):
            fixed, changed = DEFAULT.correct(word)
            print(f"{word:12s} -> {fixed:12s} {'(исправлено)' if changed else ''}")
    else:
        print("используй --demo")


if __name__ == "__main__":
    main()
