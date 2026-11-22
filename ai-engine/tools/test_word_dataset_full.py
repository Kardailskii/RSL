# -*- coding: utf-8 -*-
"""Проверка word-датасета с body/face (Slovo Full Landmarks)."""
import csv
import json
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_tokens as pt  # noqa: E402

DATA = os.path.join(ROOT, "data", "slovo_words_full")
checks = []


def check(name, ok):
    checks.append((name, bool(ok)))


rows = list(csv.DictReader(open(os.path.join(DATA, "metadata.csv"), encoding="utf-8")))
labels = json.load(open(os.path.join(DATA, "labels_core.json"), encoding="utf-8"))
labels = [labels[str(i)] for i in range(len(labels))]
counts = Counter(r["label"] for r in rows)
check("24 класса", len(labels) == 24)
check("480 клипов", len(rows) == 480)
check("по 20 клипов", min(counts.values()) == 20 and max(counts.values()) == 20)
check("body есть", float(np.mean([float(r["body_ratio"]) for r in rows])) > 0.95)
check("face есть", float(np.mean([float(r["face_ratio"]) for r in rows])) > 0.7)

r = rows[0]
r["path"] = os.path.join(ROOT, r["path"])
r["task"] = 0
ds = pt.PoseFullDataset([r], 96, train=False)
hf, hm, bf, bm, ff, fm, y, task = ds.get(0)
check("hands", hf.shape == (96, 2, pt.HAND_FEAT_DIM))
check("body", bf.shape == (96, pt.BODY_FEAT_DIM))
check("face", ff.shape == (96, pt.FACE_FEAT_DIM))
check("masks", bm.shape == (96,) and fm.shape == (96,))
check("label/task", 0 <= y < 24 and task == 0)
check("no nan", all(np.isfinite(a).all() for a in (hf, bf, ff)))

print()
for name, ok in checks:
    print(("  OK  " if ok else "  FAIL") + f" {name}")
print("\nТЕСТ ПРОЙДЕН" if all(ok for _, ok in checks) else "\nТЕСТ НЕ ПРОЙДЕН")
sys.exit(0 if all(ok for _, ok in checks) else 1)
