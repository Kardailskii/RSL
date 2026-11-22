# -*- coding: utf-8 -*-
"""Проверка unified-инференса: live-путь == датасет, событие слова."""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_clip_dataset as pcd  # noqa: E402
from multi_task_model import UnifiedPoseModel  # noqa: E402
from train_unified import split_letters  # noqa: E402
from word_infer import UnifiedWordRecognizer  # noqa: E402

MODEL = os.path.join(ROOT, "models", "unified_pose.pt")
checks = []


def check(name, ok):
    checks.append((name, bool(ok)))


if not os.path.exists(MODEL):
    print("нет models/unified_pose.pt")
    sys.exit(1)

ckpt = torch.load(MODEL, map_location="cpu", weights_only=False)
labels = list(ckpt["word_labels"])
model = UnifiedPoseModel(len(labels), len(ckpt["letter_labels"]),
                         **ckpt["config"])
model.load_state_dict(ckpt["state_dict"])
model.eval()

rows, _ = pcd.load_word_rows()
test_users = set(json.load(open(
    os.path.join(ROOT, "data", "slovo_words_full", "split_signers.json"),
    encoding="utf-8"))["test_users"])
test = [r for r in rows if r["user_id"] in test_users][:8]

# 1. live-препроцессинг (сырые кадры -> _predict) даёт тот же ответ,
#    что и датасет с теми же кадрами.
rec = UnifiedWordRecognizer(MODEL, window=96, stride=1,
                            stable_windows=1, conf_threshold=0.0)
same = 0
word_gates = []
for row in test:
    z = np.load(row["path"])
    hands = np.asarray(z["hands"], np.float32)
    mask = np.asarray(z["mask"], np.float32)
    body = np.asarray(z["body"], np.float32)
    bmask = np.asarray(z["body_mask"], np.float32)
    rec.reset()
    for i in range(len(hands)):
        rec.buffer.append((hands[i], mask[i],
                           body[i] if i < len(body) and i < len(bmask)
                           and bmask[i] > 0.5 else None))
    p_live = rec._predict(int(row["width"]), int(row["height"]))
    if rec.last_gate_prob is not None:
        word_gates.append(rec.last_gate_prob)
    hf, hm, bf, bm, ff, fm, _, _ = pcd.PoseClipDataset(
        [row], 96, train=False).get(0)
    with torch.inference_mode():
        out = model(torch.from_numpy(hf)[None], torch.from_numpy(hm)[None],
                    torch.from_numpy(bf)[None], torch.from_numpy(bm)[None],
                    torch.from_numpy(ff)[None], torch.from_numpy(fm)[None],
                    torch.zeros(1, dtype=torch.long))["word"][0]
    same += int(int(p_live.argmax()) == int(out.argmax()))
check(f"live == dataset ({same}/{len(test)})", same == len(test))

# 1b. Gate отделяет слова от дактиля.
lrows, _ = pcd.load_letter_rows()
_, _, ltest = split_letters(lrows, 0.1, 42)
letter_gates = []
for row in ltest[:8]:
    z = np.load(row["path"])
    hands = np.asarray(z["hands"], np.float32)
    mask = np.asarray(z["mask"], np.float32)
    body = np.asarray(z["body"], np.float32) if "body" in z else None
    bmask = (np.asarray(z["body_mask"], np.float32)
             if "body_mask" in z else None)
    if body is None and row.get("body_path") and os.path.exists(row["body_path"]):
        body = np.load(row["body_path"])["pose"]
        bmask = np.ones(body.shape[0], np.float32)
    rec.reset()
    for i in range(len(hands)):
        b = (body[i] if body is not None and i < len(body)
             and i < len(bmask) and bmask[i] > 0.5 else None)
        rec.buffer.append((hands[i], mask[i], b))
    rec._predict(int(row.get("width") or 1), int(row.get("height") or 1))
    if rec.last_gate_prob is not None:
        letter_gates.append(rec.last_gate_prob)
if word_gates and letter_gates:
    mw = float(np.mean(word_gates))
    ml = float(np.mean(letter_gates))
    check(f"gate word {mw:.2f} > letter {ml:.3f}",
          mw > 0.2 and ml < 0.05)

# 2. Событие выдаётся после стабильных окон и совпадает с top-1.
row = test[0]
z = np.load(row["path"])
hands = np.asarray(z["hands"], np.float32)
mask = np.asarray(z["mask"], np.float32)
body = np.asarray(z["body"], np.float32)
bmask = np.asarray(z["body_mask"], np.float32)
rec = UnifiedWordRecognizer(MODEL, window=96, stride=3,
                            stable_windows=3, conf_threshold=0.5)
rec.reset()
events = []
for rep in range(3):                      # держим позу достаточно долго
    for i in range(len(hands)):
        hh = [{"kpts": hands[i, slot]} for slot in range(2)
              if mask[i, slot] > 0.5]
        ev = rec.update(hh, body=(body[i] if i < len(body)
                                  and i < len(bmask) and bmask[i] > 0.5
                                  else None),
                        width=int(row["width"]), height=int(row["height"]),
                        now=(rep * len(hands) + i) / 30.0)
        if ev:
            events.append(ev)
check("событие слова", bool(events))
if events:
    check("событие = top-1", events[0]["word"] == labels[int(
        np.argmax(rec._predict(int(row["width"]), int(row["height"]))))])

print()
for name, ok in checks:
    print(("  OK  " if ok else "  FAIL") + f" {name}")
print("\nТЕСТ ПРОЙДЕН" if all(ok for _, ok in checks) else "\nТЕСТ НЕ ПРОЙДЕН")
sys.exit(0 if all(ok for _, ok in checks) else 1)
