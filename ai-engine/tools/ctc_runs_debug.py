# -*- coding: utf-8 -*-
"""Сколько кадров держится буква в argmax: run-length по 6 клипам."""
import itertools
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import letter_features as lf  # noqa: E402
import train as tr  # noqa: E402
import train_ctc as C  # noqa: E402

ckpt = torch.load(os.path.join(ROOT, "models", "ctc_continuous.pt"),
                  map_location="cpu", weights_only=False)
cfg = ckpt["config"]
vocab, blank = ckpt["vocab"], cfg["blank"]
inv = {v: k for k, v in vocab.items()}
model = C.CTCNet(in_dim=cfg["in_dim"], hidden=cfg["hidden"],
                 layers=cfg["layers"], n_classes=cfg["n_classes"])
model.load_state_dict(ckpt["state_dict"])
model.eval()

rows, lab_ids = tr.load_datasets([tr.DATA_DIR, tr.DATA_DIR_BUKVA])
samples, _ = tr.build_samples([r for r in rows if r["split"] == "test"])
rng = np.random.default_rng(3)

for i in rng.choice(len(samples), 6, replace=False):
    raw, lab, *_ = samples[i]
    x = lf.with_velocity(raw).astype(np.float32)
    with torch.inference_mode():
        logits = model(torch.from_numpy(x)[None])[0]
    probs = logits.softmax(-1)
    pred = logits.argmax(-1).tolist()
    runs = [(inv[k], len(list(g)), round(float(probs[j:j + len(list(g)), k].mean()), 3))
            for k, g in itertools.groupby(pred) for j in [0]]
    # пересчёт с индексами
    runs = []
    t = 0
    for k, g in itertools.groupby(pred):
        n = len(list(g))
        runs.append((inv[k], n, round(float(probs[t:t + n, k].mean()), 3)))
        t += n
    print(f"\n{lab_ids[lab]} (T={len(raw)} -> {len(pred)} шагов):")
    print("  " + "  ".join(f"{c}×{n}@{p}" for c, n, p in runs if c != "blank"))
    print("  blank-доля:", round(sum(n for c, n, _ in runs if c == "blank") / len(pred), 2))
