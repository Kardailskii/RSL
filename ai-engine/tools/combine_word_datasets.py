# -*- coding: utf-8 -*-
"""Склеить старые руки (лучший baseline) с body/face из HF Landmarks.

old: data/slovo_words/<id>.npz  -> hands (T,2,21,3), mask
hf:  data/slovo_words_full/<id>.npz -> body, face
out: data/slovo_words_combo/<id>.npz
     hands/mask из old (если есть), body/face из HF, временно resampled к T old.

Запуск:
    python tools/combine_word_datasets.py
"""
from __future__ import annotations

import csv
import json
import os
import shutil

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD = os.path.join(ROOT, "data", "slovo_words")
HF = os.path.join(ROOT, "data", "slovo_words_full")
OUT = os.path.join(ROOT, "data", "slovo_words_combo")


def resample_idx(a, t):
    if a.shape[0] == t:
        return a
    idx = np.linspace(0, a.shape[0] - 1, t).round().astype(np.int64)
    return a[idx]


def main():
    os.makedirs(OUT, exist_ok=True)
    meta = list(csv.DictReader(open(os.path.join(HF, "metadata.csv"), encoding="utf-8")))
    done = 0
    fallback = 0
    for r in meta:
        vid = r["id"]
        hf_path = os.path.join(HF, vid + ".npz")
        old_path = os.path.join(OLD, vid + ".npz")
        if not os.path.exists(hf_path):
            continue
        z = np.load(hf_path)
        body = np.asarray(z["body"], np.float32)
        bm = np.asarray(z["body_mask"], np.float32)
        face = np.asarray(z["face"], np.float32)
        fm = np.asarray(z["face_mask"], np.float32)
        if os.path.exists(old_path):
            o = np.load(old_path)
            hands = np.asarray(o["hands"], np.float32)
            mask = np.asarray(o["mask"], np.float32)
        else:
            hands = np.asarray(z["hands"], np.float32)
            mask = np.asarray(z["mask"], np.float32)
            fallback += 1
        t = hands.shape[0]
        body = resample_idx(body, t)
        bm = resample_idx(bm, t)
        face = resample_idx(face, t)
        fm = resample_idx(fm, t)
        np.savez_compressed(os.path.join(OUT, vid + ".npz"),
                            hands=hands, mask=mask, body=body, body_mask=bm,
                            face=face, face_mask=fm)
        done += 1
        if done % 100 == 0:
            print(" ", done)
    # metadata/labels/folds
    for name in ("labels_core.json", "labels_all.json", "folds.json", "split_signers.json"):
        src = os.path.join(HF, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(OUT, name))
    for r in meta:
        r["path"] = os.path.relpath(os.path.join(OUT, r["id"] + ".npz"), ROOT)
    fields = list(meta[0].keys())
    with open(os.path.join(OUT, "metadata.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(meta)
    print(f"готово: {done} клипов, HF-hands fallback: {fallback}")


if __name__ == "__main__":
    main()
