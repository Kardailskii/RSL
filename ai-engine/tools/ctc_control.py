# -*- coding: utf-8 -*-
"""Контроль: тот же декодер на синтетике из train_ctc. Должен дать ~0.27."""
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
model = C.CTCNet(in_dim=cfg["in_dim"], hidden=cfg["hidden"],
                 layers=cfg["layers"], n_classes=cfg["n_classes"])
model.load_state_dict(ckpt["state_dict"])
model.eval()

rows, lab_ids = tr.load_datasets([tr.DATA_DIR, tr.DATA_DIR_BUKVA])
samples, _ = tr.build_samples([r for r in rows if r["split"] == "test"])
pool = collections.defaultdict(list)
for raw, lab, *_ in samples:
    pool[lab].append(raw)

lens = np.array([len(r) for r, *_ in samples])
print(f"реальные клипы: T median {np.median(lens):.0f}, "
      f"p10 {np.percentile(lens, 10):.0f}, p90 {np.percentile(lens, 90):.0f}")
print(f"синтетика в обучении: 16-28 кадров на букву")

rng = np.random.default_rng(7)
cers, exact = [], 0
for _ in range(200):
    s = C.make_sequence(pool, rng, vocab, list(pool.keys()))
    if s is None:
        continue
    x, y = s
    ref = C.ids_to_text([int(v) for v in y], lab_ids, space_id)
    with torch.inference_mode():
        logits = model(torch.from_numpy(x.astype(np.float32))[None])
    ids = C.greedy_decode(logits, torch.tensor([(len(x) + 1) // 2]), blank)[0]
    hyp = C.ids_to_text(ids, lab_ids, space_id)
    cers.append(C.cer(hyp, ref))
    exact += hyp == ref

cers = np.array(cers)
print(f"\nконтроль на синтетике: CER mean {cers.mean():.3f} | "
      f"median {np.median(cers):.3f} | точных {exact / len(cers):.3f}")
print("(в паспорте модели 0.270 / 0.284)")
