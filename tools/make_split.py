# -*- coding: utf-8 -*-
"""Signer-disjoint split для Slovo-дактиля.

Почему не берём готовый флаг `train` из annotations.csv:
он НЕ разделяет исполнителей — 92 пользователя встречаются и в train, и в test.
Для проверки на "новых исполнителях" строим split сами: целые люди в test.

Логика:
  1) жадно набираем исполнителей так, чтобы все 33 буквы были представлены в test;
  2) добавляем ещё исполнителей до TARGET_TEST_USERS, чтобы в test было
     достаточно примеров на букву;
  3) остальные исполнители — train.

Выход: data/slovo_dactyl/splits.json
Запуск: python tools/make_split.py
"""
import collections
import csv
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META = os.path.join(ROOT, "data", "slovo_dactyl", "metadata.csv")
TARGET_TEST_USERS = 4
SEED = 0


def main():
    rows = list(csv.DictReader(open(META, encoding="utf-8")))
    letters = sorted({r["label"] for r in rows})
    by_signer = collections.defaultdict(collections.Counter)
    for r in rows:
        by_signer[r["user_id"]][r["label"]] += 1
    users = sorted(by_signer)

    # 1) покрытие всех букв held-out исполнителями
    chosen, uncovered = [], set(letters)
    while uncovered:
        best = max(users, key=lambda u: len(set(by_signer[u]) & uncovered))
        if not set(by_signer[best]) & uncovered:
            break
        chosen.append(best)
        uncovered -= set(by_signer[best])

    # 2) добираем исполнителей до нужного размера test
    random.seed(SEED)
    rest = [u for u in users if u not in chosen]
    random.shuffle(rest)
    for u in rest:
        if len(chosen) >= TARGET_TEST_USERS:
            break
        chosen.append(u)

    split = {"test_users": sorted(chosen),
             "train_users": sorted(u for u in users if u not in chosen),
             "seed": SEED,
             "note": "signer-disjoint: каждый user_id целиком в одном сете"}
    out = os.path.join(ROOT, "data", "slovo_dactyl", "splits.json")
    json.dump(split, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    te = [r for r in rows if r["user_id"] in chosen]
    tr = [r for r in rows if r["user_id"] not in chosen]
    counts = collections.Counter(r["label"] for r in te)
    print(f"test: {len(te)} клипов, {len(chosen)} исполнителей")
    print(f"train: {len(tr)} клипов, {len(split['train_users'])} исполнителей")
    print("букв в test:", len(counts), "| мин/медиана/макс примеров на букву:",
          min(counts.values()),
          sorted(counts.values())[len(counts) // 2],
          max(counts.values()))
    print("буквы без тестовых примеров:", sorted(set(letters) - set(counts)))
    print("записано:", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
