# -*- coding: utf-8 -*-
"""Быстрый тест pose-токенов и модели (без датасета/камеры).

Запуск: python tools/test_pose_tokens.py
"""
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_tokens as pt  # noqa: E402
from multi_task_model import PoseClassifier, load_classifier, save_checkpoint  # noqa: E402

checks = []


def check(name, ok):
    checks.append((name, bool(ok)))


rng = np.random.default_rng(0)
t = 50
hands = rng.normal(0.5, 0.1, (t, 2, 21, 3)).astype(np.float32)
mask = np.ones((t, 2), np.float32)
body = rng.normal(0.5, 0.1, (t, 17, 3)).astype(np.float32)

hf, hm, bf, bm = pt.clip_to_parts(hands, mask, body, width=640, height=480)
check("hands shape", hf.shape == (t, 2, pt.HAND_FEAT_DIM))
check("body shape", bf.shape == (t, pt.BODY_FEAT_DIM))
check("masks", hm.shape == (t, 2) and bm.shape == (t,))
check("no nan", np.isfinite(hf).all() and np.isfinite(bf).all())

# одна рука + без тела
mask2 = mask.copy()
mask2[:, 1] = 0.0
hf2, hm2, bf2, bm2 = pt.clip_to_parts(hands, mask2, None, width=640, height=480)
check("one hand mask", hm2[:, 1].sum() == 0)
check("no body mask", bm2.sum() == 0)

hf3, hm3, bf3, bm3 = pt.resample_parts(hf, hm, bf, bm, 96)
check("resample 96", hf3.shape == (96, 2, pt.HAND_FEAT_DIM))
check("resample body", bf3.shape == (96, pt.BODY_FEAT_DIM))

x = torch.from_numpy(hf3[None])
xm = torch.from_numpy(hm3[None])
xb = torch.from_numpy(bf3[None])
xb = torch.zeros_like(xb)
xbm = torch.zeros(1, 96)
model = PoseClassifier(24)
model.eval()
with torch.no_grad():
    logits = model(x, xm, xb, xbm)
check("model forward", tuple(logits.shape) == (1, 24))

with tempfile.TemporaryDirectory() as td:
    path = os.path.join(td, "m.pt")
    save_checkpoint(path, model, [str(i) for i in range(24)],
                    {"d_model": 192, "layers": 4, "heads": 4,
                     "dropout": 0.3, "max_frames": 128})
    m2, labels2, _ = load_classifier(path, "cpu")
    with torch.no_grad():
        logits2 = m2(x, xm, xb, xbm)
    check("save/load", labels2 == [str(i) for i in range(24)]
          and torch.allclose(logits, logits2, atol=1e-5))

print()
for name, ok in checks:
    print(("  OK  " if ok else "  FAIL") + f" {name}")
print("\nТЕСТ ПРОЙДЕН" if all(ok for _, ok in checks) else "\nТЕСТ НЕ ПРОЙДЕН")
sys.exit(0 if all(ok for _, ok in checks) else 1)
