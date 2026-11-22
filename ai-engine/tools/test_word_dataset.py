# -*- coding: utf-8 -*-
"""Проверка датасета 24 слов: metadata, labels, folds, один сэмпл.

Запуск: python tools/test_word_dataset.py
"""
import csv
import json
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_tokens as pt  # noqa: E402

DATA = os.path.join(ROOT, "data", "slovo_words")
checks = []


def check(name, ok):
    checks.append((name, bool(ok)))


meta_path = os.path.join(DATA, "metadata.csv")
labels_path = os.path.join(DATA, "labels_core.json")
check("есть metadata.csv", os.path.exists(meta_path))
if not os.path.exists(meta_path):
    for name, ok in checks:
        print(("  OK  " if ok else "  FAIL") + f" {name}")
    raise SystemExit(1)

rows = list(csv.DictReader(open(meta_path, encoding="utf-8")))
labels = json.load(open(labels_path, encoding="utf-8"))
labels = [labels[str(i)] for i in range(len(labels))]
counts = Counter(r["label"] for r in rows)
check("24 класса", len(labels) == 24)
check("клипов 479", len(rows) == 479)
check("все 24 слова есть", len(counts) == 24)
check("по 19–20 клипов", min(counts.values()) >= 19 and max(counts.values()) <= 20)

folds_path = os.path.join(DATA, "folds.json")
check("есть folds.json", os.path.exists(folds_path))
if os.path.exists(folds_path):
    folds = json.load(open(folds_path, encoding="utf-8"))["folds"]
    check("5 фолдов", len(folds) == 5)
    test_users = [set(f["test_users"]) for f in folds]
    all_users = set().union(*test_users)
    check("исполнители распределены", len(all_users) ==
          len({r["user_id"] for r in rows}))

# split по signers не должен пересекаться
split_path = os.path.join(DATA, "split_signers.json")
if os.path.exists(split_path):
    test_users = set(json.load(open(split_path, encoding="utf-8"))["test_users"])
    tr = {r["user_id"] for r in rows if r["user_id"] not in test_users}
    te = {r["user_id"] for r in rows if r["user_id"] in test_users}
    check("signer train/test без пересечения", not (tr & te))
    check("test-исполнители есть", len(te) > 0)

r = rows[0]
r["path"] = os.path.join(ROOT, r["path"])
ds = pt.PoseWordDataset([r], None, n_frames=96, train=False)
hf, hm, bf, bm, y = ds.get(0)
check("сэмпл hands", hf.shape == (96, 2, pt.HAND_FEAT_DIM))
check("сэмпл body", bf.shape == (96, pt.BODY_FEAT_DIM))
check("сэмпл label", 0 <= y < 24)
check("сэмпл без NaN", np.isfinite(hf).all() and np.isfinite(bf).all())

print()
for name, ok in checks:
    print(("  OK  " if ok else "  FAIL") + f" {name}")
print("\nТЕСТ ПРОЙДЕН" if all(ok for _, ok in checks) else "\nТЕСТ НЕ ПРОЙДЕН")
sys.exit(0 if all(ok for _, ok in checks) else 1)
