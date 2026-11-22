# -*- coding: utf-8 -*-
"""Тест защиты от ложной руки на лице.

Проверяем:
  1. YOLO-only «рука» на лице (без подтверждения MediaPipe) — отбрасывается;
  2. YOLO+MP рука на фоне лица — принимается (настоящая рука перед лицом);
  3. MP рука на фоне лица — принимается;
  4. YOLO рука вне лица — принимается.

Запуск: python tools/test_face_veto.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_hands as ph  # noqa: E402


def make_body(nose=(480, 180)):
    body = np.zeros((17, 3), np.float32)
    nx, ny = nose
    body[0] = (nx, ny, 0.95)                 # нос
    body[1] = (nx - 18, ny - 12, 0.9)        # левый глаз
    body[2] = (nx + 18, ny - 12, 0.9)        # правый глаз
    body[3] = (nx - 45, ny + 4, 0.8)         # левое ухо
    body[4] = (nx + 45, ny + 4, 0.8)         # правое ухо
    body[5] = (nx - 80, ny + 180, 0.9)       # плечи (для масштаба)
    body[6] = (nx + 80, ny + 180, 0.9)
    return body


def hand(src, box):
    kpts = np.zeros((21, 3), np.float32)
    kpts[:, 0] = box[0] + (box[2] - box[0]) * 0.5
    kpts[:, 1] = box[1] + (box[3] - box[1]) * 0.5
    kpts[:, 2] = 1.0
    return {"kpts": kpts, "src": src, "box": np.array(box, np.float32),
            "conf": 0.9, "score": 0.9}


body = make_body()
face_box = (400, 120, 560, 250)     # вокруг лица
far_box = (300, 420, 460, 540)      # далеко от лица

checks = []

res = ph.pick_letter_hand([hand("YOLO", face_box)], body)
checks.append(("YOLO на лице отброшен", res is None))

res = ph.pick_letter_hand([hand("YOLO+MP", face_box)], body)
checks.append(("YOLO+MP перед лицом принят", res is not None and res["src"] == "YOLO+MP"))

res = ph.pick_letter_hand([hand("MP", face_box)], body)
checks.append(("MP перед лицом принят", res is not None and res["src"] == "MP"))

res = ph.pick_letter_hand([hand("YOLO", far_box)], body)
checks.append(("YOLO вне лица принят", res is not None and res["src"] == "YOLO"))

# ложная рука на лице не должна перебивать настоящую руку рядом
res = ph.pick_letter_hand([hand("YOLO", face_box), hand("YOLO+MP", far_box)], body)
checks.append(("ложная рука не мешает настоящей", res is not None and res["src"] == "YOLO+MP"))

# второй фильтр: лица от Haar-каскада, даже если поза тела не видна
res = ph.pick_letter_hand([hand("YOLO", face_box)], None, faces=[face_box])
checks.append(("Haar-лицо отбрасывает YOLO-руку", res is None))

res = ph.pick_letter_hand([hand("YOLO+MP", face_box)], None, faces=[face_box])
checks.append(("рука перед лицом (Haar) принимается",
               res is not None and res["src"] == "YOLO+MP"))

print(f"область лица: {tuple(round(v) for v in ph.face_region_from_body(body))}\n")
for name, ok in checks:
    print(("  OK  " if ok else "  FAIL") + f" {name}")
print("\nТЕСТ ПРОЙДЕН" if all(ok for _, ok in checks) else "\nТЕСТ НЕ ПРОЙДЕН")
