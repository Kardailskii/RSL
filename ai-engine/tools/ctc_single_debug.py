# -*- coding: utf-8 -*-
"""Почему одиночная буква даёт blank: смотрим логиты и влияние хвоста."""
import collections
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
vocab, blank, space_id = ckpt["vocab"], cfg["blank"], cfg["space"]
inv = {v: k for k, v in vocab.items()}

model = C.CTCNet(in_dim=cfg["in_dim"], hidden=cfg["hidden"],
                 layers=cfg["layers"], n_classes=cfg["n_classes"])
model.load_state_dict(ckpt["state_dict"])
model.eval()

rows, lab_ids = tr.load_datasets([tr.DATA_DIR, tr.DATA_DIR_BUKVA])
samples, _ = tr.build_samples([r for r in rows if r["split"] == "test"])
rng = np.random.default_rng(3)
picks = rng.choice(len(samples), 12, replace=False)


def decode(raw, tail):
    x = raw
    if tail:
        x = np.concatenate([raw, np.repeat(raw[-1:], tail, axis=0)], axis=0)
    x = lf.with_velocity(x).astype(np.float32)
    with torch.inference_mode():
        logits = model(torch.from_numpy(x)[None])[0]
    ids = C.greedy_decode(logits[None], torch.tensor([(len(x) + 1) // 2]), blank)[0]
    probs = torch.softmax(logits, dim=-1)
    per_class = probs.max(dim=0).values
    top = torch.topk(per_class, 3)
    best = [(inv[int(i)], round(float(p), 3))
            for p, i in zip(top.values, top.indices)
            if int(i) not in (blank, space_id)]
    return C.ids_to_text(ids, lab_ids, space_id).strip(), best


print(f"{'буква':>6} | {'без хвоста':>12} | {'хвост 8':>8} | {'хвост 16':>9} | пик не-blank")
for i in picks:
    raw, lab, *_ = samples[i]
    ref = lab_ids[lab]
    a, _ = decode(raw, 0)
    b, _ = decode(raw, 8)
    c, top = decode(raw, 16)
    print(f"{ref:>6} | {a or '∅':>12} | {b or '∅':>8} | {c or '∅':>9} | {top}")
