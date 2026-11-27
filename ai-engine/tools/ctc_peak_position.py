# -*- coding: utf-8 -*-
"""Где CTC ставит пик относительно границ буквы."""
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
blank = cfg["blank"]
model = C.CTCNet(in_dim=cfg["in_dim"], hidden=cfg["hidden"],
                 layers=cfg["layers"], n_classes=cfg["n_classes"])
model.load_state_dict(ckpt["state_dict"])
model.eval()

rows, lab_ids = tr.load_datasets([tr.DATA_DIR, tr.DATA_DIR_BUKVA])
samples, _ = tr.build_samples([r for r in rows if r["split"] == "test"])
pool = {}
for raw, lab, *_ in samples:
    pool.setdefault(lab, []).append(raw)
keys = sorted(pool, key=lambda k: lab_ids[k])

rng = np.random.default_rng(11)
offsets, widths, hit, miss = [], [], 0, 0
for _ in range(120):
    k = int(rng.integers(2, 5))
    picked = [keys[int(rng.integers(0, len(keys)))] for _ in range(k)]
    frames, spans, t0 = [], [], 0
    for j, key in enumerate(picked):
        raw = pool[key][int(rng.integers(0, len(pool[key])))]
        frames.append(raw)
        spans.append((t0, t0 + len(raw), key))
        t0 += len(raw)
        if j < len(picked) - 1:
            g = int(rng.integers(2, 5))
            frames.append(np.repeat(raw[-1:], g, axis=0))
            t0 += g
    raw = np.concatenate(frames)
    x = lf.with_velocity(raw).astype(np.float32)
    with torch.inference_mode():
        logits = model(torch.from_numpy(x)[None])
        T = (len(x) + 1) // 2
        peaks = C.peak_times(logits, torch.tensor([T]), blank)[0]
    for a, b, key in spans:
        inside = [p for p in peaks if a <= 2 * p < b]
        if not inside:
            miss += 1
            continue
        hit += 1
        p = inside[0] * 2
        offsets.append((p - a) / max(1, b - a))
        widths.append(b - a)

offsets = np.array(offsets)
print(f"букв с пиком: {hit} | без пика: {miss}")
print(f"относительная позиция пика в букве (0=начало, 1=конец):")
print(f"  mean {offsets.mean():.2f} | median {np.median(offsets):.2f} | "
      f"p10 {np.percentile(offsets, 10):.2f} | p90 {np.percentile(offsets, 90):.2f}")
print(f"длина буквы: median {np.median(widths):.0f} кадров")
print(f"пик от конца буквы: median {np.median((1 - offsets) * np.array(widths)):.0f} кадров")
