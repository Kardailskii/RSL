# -*- coding: utf-8 -*-
"""Проверка сплитов на утечку между датасетами.

Ищет:
  1. одинаковые attachment_id в train и test (в т.ч. между Slovo и Bukva);
  2. исполнителей, которые есть в train одного датасета и в test другого;
  3. пересечение signer_id между датасетами.

Запуск:
    python tools/check_splits.py
Код возврата 1, если найдена утечка (удобно для CI).
"""
from __future__ import annotations

import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
DATASETS = ("slovo_dactyl", "bukva_dactyl")


def load(name):
    path = os.path.join(DATA, name, "metadata.csv")
    if not os.path.exists(path):
        return []
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    split_path = os.path.join(DATA, name, "splits.json")
    test_users = set()
    if os.path.exists(split_path):
        test_users = set(json.load(open(split_path, encoding="utf-8")).get("test_users", []))
    for r in rows:
        r["_dataset"] = name
        r["_split"] = "test" if r["user_id"] in test_users else "train"
    return rows


def main():
    data = {name: load(name) for name in DATASETS}
    problems = 0

    all_rows = [r for rows in data.values() for r in rows]
    by_id = {}
    for r in all_rows:
        by_id.setdefault(r["attachment_id"], []).append(r)
    dup_cross = []
    for vid, items in by_id.items():
        splits = {(x["_dataset"], x["_split"]) for x in items}
        if any(s[1] == "train" for s in splits) and any(s[1] == "test" for s in splits):
            dup_cross.append((vid, items))
    print(f"1) одинаковый attachment_id в train и test: {len(dup_cross)}")
    for vid, items in dup_cross[:10]:
        print("   ", vid, [(x["_dataset"], x["_split"], x["label"]) for x in items])
    if dup_cross:
        problems += 1

    users = {name: {r["user_id"] for r in rows} for name, rows in data.items()}
    print("\n2) пересечение исполнителей между датасетами:")
    for a in DATASETS:
        for b in DATASETS:
            if a < b:
                common = users[a] & users[b]
                if common:
                    print(f"   {a} & {b}: {len(common)} общих user_id")
    leak = []
    for name, rows in data.items():
        train_other = set()
        for other, orows in data.items():
            if other == name:
                continue
            train_other |= {r["user_id"] for r in orows if r["_split"] == "train"}
        for r in rows:
            if r["_split"] == "test" and r["user_id"] in train_other:
                leak.append(r)
    print(f"\n3) test-клипы, чей исполнитель есть в train другого датасета: {len(leak)}")
    if leak:
        by_ds = {}
        for r in leak:
            by_ds.setdefault(r["_dataset"], []).append(r)
        for name, items in by_ds.items():
            print(f"   {name}: {len(items)} клипов")
        problems += 1

    print("\nИТОГ:", "утечка найдена" if problems else "сплиты чистые")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
