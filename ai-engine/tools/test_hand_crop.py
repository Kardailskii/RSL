# -*- coding: utf-8 -*-
"""Тест классификатора «рука / не рука» и его защиты от лица.

Проверяем:
  1. качество классификатора на отложенных кропах (accuracy/AUC);
  2. MediaPipe-«рука», найденная на лице, отбрасывается по кропу;
  3. настоящая рука (даже внутри области лица) принимается;
  4. рука вне лица принимается без проверки кропа.

Запуск: python tools/test_hand_crop.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import torch  # noqa: E402
import pose_hands as ph  # noqa: E402

CROPS = os.path.join(ROOT, "data", "hand_crops", "val.npz")
z = np.load(CROPS)
pos, neg = z["pos"], z["neg"]
print(f"val: {len(pos)} рук, {len(neg)} лиц")

checks = []

# --- 1. качество на отпечатках ---
net = ph.get_hand_crop_net()
checks.append(("модель загружена", net is not None))
face_idx = hand_idx = 0
if net is not None:
    def probs(imgs):
        x = torch.from_numpy(imgs[..., ::-1].astype(np.float32) / 255.0)
        x = x.permute(0, 3, 1, 2)
        with torch.inference_mode():
            return torch.sigmoid(net(x)).numpy()
    pp = probs(pos[:200])
    pn = probs(neg[:200])
    acc = ((pp > ph.HAND_CROP_THRESHOLD).mean() + (pn <= ph.HAND_CROP_THRESHOLD).mean()) / 2
    print(f"точность на val: {acc:.3f} | рука {pp.mean():.2f} | лицо {pn.mean():.2f}")
    checks.append(("точность >= 0.9", acc >= 0.9))
    # берём медианные по уверенности кропы: результат не зависит от порядка
    # файлов в val.npz после пересборки датасета
    face_idx = int(np.argsort(pn)[len(pn) // 2])
    hand_idx = int(np.argsort(pp)[len(pp) // 2])

# --- 2. лицо как «рука» MediaPipe ---
frame = np.zeros((540, 960, 3), np.uint8)
bx = (400, 120, 560, 250)
face_crop = cv2.resize(neg[face_idx], (bx[2] - bx[0], bx[3] - bx[1]))
frame[bx[1]:bx[3], bx[0]:bx[2]] = face_crop


def hand(src, box):
    kpts = np.zeros((21, 3), np.float32)
    kpts[:, 0] = box[0] + 5
    kpts[:, 1] = box[1] + 5
    kpts[:, 2] = 1.0
    return {"kpts": kpts, "src": src, "box": np.array(box, np.float32),
            "conf": 0.95, "score": 0.95}


res = ph.pick_letter_hand([hand("MP", bx)], None, faces=[bx], frame=frame)
print("MP-рука на лице ->", res)
checks.append(("MediaPipe-лицо отброшено", res is None))

# --- 3. настоящая рука внутри области лица ---
hand_crop = cv2.resize(pos[hand_idx], (bx[2] - bx[0], bx[3] - bx[1]))
frame2 = np.zeros((540, 960, 3), np.uint8)
frame2[bx[1]:bx[3], bx[0]:bx[2]] = hand_crop
res = ph.pick_letter_hand([hand("MP", bx)], None, faces=[bx], frame=frame2)
print("MP-рука (настоящая) в области лица ->", res)
checks.append(("настоящая рука перед лицом принята", res is not None))

# --- 4. рука вне лица ---
far = (300, 420, 440, 530)
res = ph.pick_letter_hand([hand("MP", far)], None, faces=[bx], frame=frame)
checks.append(("рука вне лица принята", res is not None))

print()
for name, ok in checks:
    print(("  OK  " if ok else "  FAIL") + f" {name}")
print("\nТЕСТ ПРОЙДЕН" if all(ok for _, ok in checks) else "\nТЕСТ НЕ ПРОЙДЕН")
