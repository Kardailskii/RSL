# -*- coding: utf-8 -*-
"""Soft-targets старого ансамбля букв для distillation в unified letter-head.

Сохраняет 33-классовые вероятности для train/val/test букв в
cache/letter_teacher_probs.npz. Порядок строк совпадает с split_letters().
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import letter_features as lf  # noqa: E402
import pose_clip_dataset as pcd  # noqa: E402
from eval_ensemble import MODEL_FILES, load_group  # noqa: E402
from train_unified import split_letters  # noqa: E402

OUT = os.path.join(ROOT, "cache", "letter_teacher_probs.npz")


def load_groups():
    groups, cfg = [], None
    for name, filename, n_nets, weight in MODEL_FILES:
        models, labels, gcfg = load_group(filename, n_nets)
        if models:
            groups.append((name, models, weight))
            cfg = cfg or gcfg
    return groups, cfg


def teacher_probs(row, groups, n_frames):
    z = np.load(row["path"])
    hands = np.asarray(z["hands"], np.float32)
    mask = np.asarray(z["mask"], np.float32)
    if hands.size and np.nanmax(hands[..., :2]) <= 2.0:
        w, h = float(row.get("width") or 0), float(row.get("height") or 0)
        if w > 2 and h > 2:
            hands = hands.copy()
            hands[..., 0] *= w
            hands[..., 1] *= h
    body = None
    if "body" in z:
        body = np.asarray(z["body"], np.float32)[:hands.shape[0]]
    elif row.get("body_path") and os.path.exists(row["body_path"]):
        body = np.load(row["body_path"])["pose"][:hands.shape[0]]
    feats = lf.clip_features(hands, mask, body=body)
    if feats is None or len(feats) == 0:
        return None
    x = lf.with_velocity(lf.resample(feats, n_frames))
    probs, wsum = None, 0.0
    with torch.inference_mode():
        for name, models, weight in groups:
            xs = lf.to_hand_window(x) if name == "hand" else x
            xb = torch.from_numpy(np.ascontiguousarray(xs))[None]
            p = np.mean([torch.softmax(m(xb), 1)[0].cpu().numpy()
                         for m in models], axis=0)
            probs = p * weight if probs is None else probs + p * weight
            wsum += weight
    return (probs / wsum).astype(np.float32)


def run(rows, groups, cfg, name):
    probs = np.zeros((len(rows), 33), np.float32)
    valid = np.zeros(len(rows), np.float32)
    t0 = time.perf_counter()
    for i, row in enumerate(rows):
        p = teacher_probs(row, groups, cfg["frames"])
        if p is not None:
            probs[i] = p
            valid[i] = 1.0
        if (i + 1) % 200 == 0:
            print(f"  {name} {i + 1}/{len(rows)} | {time.perf_counter() - t0:.0f}s")
    return probs, valid


def main():
    groups, cfg = load_groups()
    print("groups", len(groups), "frames", cfg["frames"])
    rows, labels = pcd.load_letter_rows()
    tr, va, te = split_letters(rows, 0.1, 42)
    print(f"train {len(tr)} val {len(va)} test {len(te)}")
    out = {}
    for name, part in (("tr", tr), ("va", va), ("te", te)):
        p, v = run(part, groups, cfg, name)
        out[f"p_{name}"] = p
        out[f"v_{name}"] = v
        out[f"y_{name}"] = np.asarray([int(r["label"]) for r in part],
                                     np.int64)
        out[f"id_{name}"] = np.asarray([r["id"] for r in part])
        print(name, "valid", int(v.sum()), "/", len(v))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, **out)
    print("saved", OUT)


if __name__ == "__main__":
    main()
