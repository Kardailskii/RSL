# -*- coding: utf-8 -*-
"""Пики CTC на потоке из npz-признаков (без видео): где они относительно букв."""
import csv
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import letter_features as lf  # noqa: E402
import train_ctc as C  # noqa: E402

WANT = ["Д", "О", "М", "К", "С"]
META = os.path.join(ROOT, "data", "bukva_dactyl", "metadata.csv")
CKPT = os.path.join(ROOT, "models", "ctc_continuous.pt")

ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
cfg = ckpt["config"]
model = C.CTCNet(in_dim=cfg["in_dim"], hidden=cfg["hidden"],
                 layers=cfg["layers"], n_classes=cfg["n_classes"])
model.load_state_dict(ckpt["state_dict"])
model.eval()

rows = list(csv.DictReader(open(META, encoding="utf-8")))
by = {}
for r in rows:
    if r["train"] == "False" and r["label"] in WANT:
        by.setdefault(r["label"], []).append(r)

rng = np.random.default_rng(0)
frames, bounds = [], []
for lab in WANT:
    r = by[lab][int(rng.integers(0, len(by[lab])))]
    z = np.load(os.path.join(ROOT, r["path"]))
    hands, mask = z["hands"], z["mask"]
    raw = lf.clip_features(hands, mask)
    a = len(frames)
    frames.extend(list(raw))
    frames.extend([raw[-1]] * 5)          # удержание позы в конце
    bounds.append((lab, a, len(frames)))

x = lf.with_velocity(np.stack(frames)).astype(np.float32)
with torch.inference_mode():
    logits = model(torch.from_numpy(x)[None])[0]
n = logits.shape[0]
peaks = C.peak_times(logits[None], torch.tensor([n]), cfg["blank"],
                     th=0.5, refractory=3)[0]
probs = logits.softmax(-1)
print(f"кадров {len(frames)} -> шагов {n}; пики (в шагах): {peaks}")

print("\nбуква  кадры       шаги       пики внутри   класс пика")
for lab, a, b in bounds:
    lo, hi = a // 2, b // 2
    inside = [p for p in peaks if lo <= p < hi]
    cls = [ckpt["labels"][int(probs[p, :33].argmax())] for p in inside]
    print(f"{lab:>5}  {a:4d}-{b:<4d}  {lo:4d}-{hi:<4d}  {str(inside):<13} {cls}")
