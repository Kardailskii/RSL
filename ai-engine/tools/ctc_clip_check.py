# -*- coding: utf-8 -*-
"""Офлайн-проверка: те же клипы, признаки из npz, ансамбль как в live."""
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import ctc_live  # noqa: E402
import train as tr  # noqa: E402

WANT = ["Д", "О", "М", "К", "С"]
rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "bukva_dactyl", "metadata.csv"),
                                encoding="utf-8")))
picks = []
for ch in WANT:
    for r in rows:
        if r["label"] == ch and r["train"].lower() in ("false", "0"):
            p = os.path.join(ROOT, "data", "bukva", "trimmed", r["attachment_id"] + ".mp4")
            if os.path.exists(p):
                picks.append((ch, {
                    "id": r["attachment_id"],
                    "path": os.path.join(ROOT, r["path"]),
                    "width": r["width"], "height": r["height"],
                    "label_id": int(r["label_id"]),
                    "user_id": r["user_id"], "dataset": "bukva",
                }, p))
                break

hy = ctc_live.CtcLive()
print(f"ансамбль: {sum(len(g[1]) for g in hy.groups)} сетей, {len(hy.labels)} классов")

samples, _ = tr.build_samples([r for ch, r, p in picks])
print(f"{'буква':>6} | {'ансамбль':>10} | p     | топ-3")
for (raw, lab, *_), (ch, r, p) in zip(samples, picks):
    probs = hy._classify(raw)
    order = np.argsort(-probs)[:3]
    top3 = ", ".join(f"{hy.labels[i]} {probs[i]:.2f}" for i in order)
    print(f"{ch:>6} | {hy.labels[int(order[0])]:>10} | {probs[order[0]]:.3f} | {top3}")

with open(os.path.join(r"C:\Users\Kardailskii\AppData\Local\Temp\opencode",
                       "clip_paths.json"), "w", encoding="utf-8") as f:
    json.dump({ch: p for ch, r, p in picks}, f, ensure_ascii=False, indent=1)
print("пути -> clip_paths.json")
