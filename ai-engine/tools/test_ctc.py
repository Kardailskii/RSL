# -*- coding: utf-8 -*-
"""Тест CTC-модели непрерывной речи.

Проверяем:
  1. качество на синтетических непрерывных последовательностях (CER, точные);
  2. blank-токен: на «тишине» (удержание одной позы без движения) декодер
     не выдаёт букв;
  3. декодирование примера (что распозналось vs эталон).

Запуск: python tools/test_ctc.py
"""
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

CKPT = os.path.join(ROOT, "models", "ctc_continuous.pt")
ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
cfg = ckpt["config"]
labels = ckpt["labels"]
vocab = ckpt["vocab"]
blank = cfg["blank"]
space_id = cfg["space"]

model = C.CTCNet(in_dim=cfg["in_dim"], hidden=cfg["hidden"],
                 layers=cfg["layers"], n_classes=cfg["n_classes"])
model.load_state_dict(ckpt["state_dict"])
model.eval()
print(f"CTC: {cfg['n_classes']} логитов (33 буквы + пробел + blank={blank}), "
      f"hidden {cfg['hidden']}, слоёв {cfg['layers']}")

rows, lab_ids = tr.load_datasets([tr.DATA_DIR, tr.DATA_DIR_BUKVA])
test_samples, _ = tr.build_samples([r for r in rows if r["split"] == "test"])
test_pool = {}
for raw, lab, *_ in test_samples:
    test_pool.setdefault(lab, []).append(raw)

rng = np.random.default_rng(7)
seqs, texts = [], []
while len(seqs) < 200:
    s = C.make_sequence(test_pool, rng, vocab, list(test_pool.keys()))
    if s is None:
        continue
    x, y = s
    seqs.append((x, y))
    texts.append(C.ids_to_text([int(v) for v in y], lab_ids, space_id))

cers, exact = [], 0
examples = []
with torch.inference_mode():
    for i in range(0, len(seqs), 16):
        chunk = seqs[i:i + 16]
        x, xl, y, yl = C.collate(chunk)
        logits = model(x)
        preds = C.greedy_decode(logits, (xl + 1) // 2, blank)
        for j, ids in enumerate(preds):
            txt = C.ids_to_text(ids, lab_ids, space_id)
            ref = texts[i + j]
            c = C.cer(txt, ref)
            cers.append(c)
            exact += txt == ref
            if len(examples) < 5:
                examples.append((ref, txt, c))

cers = np.array(cers)
print(f"\nCERT: mean {cers.mean():.3f} | median {np.median(cers):.3f} | "
      f"доля CER<20% {(cers < 0.2).mean():.3f} | точных {exact / len(seqs):.3f}")

# blank: «тишина» — удержание последней позы, декодер должен дать пустую строку
raw = test_pool[list(test_pool.keys())[0]][0]
silence = np.repeat(raw[-1:], 120, axis=0)
x = lf.with_velocity(silence).astype(np.float32)
with torch.inference_mode():
    logits = model(torch.from_numpy(x)[None])
ids = C.greedy_decode(logits, torch.tensor([(len(silence) + 1) // 2]), blank)[0]
silence_text = C.ids_to_text(ids, lab_ids, space_id)
print(f"blank на тишине: {silence_text!r} (ожидалось '')")
checks = [
    ("тишина -> пусто (blank работает)", silence_text.strip() == ""),
    ("CER <= 0.35", cers.mean() <= 0.35),
]

print("\nпримеры (эталон -> распознано):")
for ref, txt, c in examples:
    print(f"  {ref!r} -> {txt!r}  (CER {c:.2f})")

print()
for name, ok in checks:
    print(("  OK  " if ok else "  FAIL") + f" {name}")
print("\nТЕСТ ПРОЙДЕН" if all(ok for _, ok in checks) else "\nТЕСТ НЕ ПРОЙДЕН")
