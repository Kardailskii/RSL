# -*- coding: utf-8 -*-
"""Проверка live-мимики: FaceLandmarker + face_features + unified buffer."""
import glob
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pose_hands as ph  # noqa: E402
import pose_tokens as pt  # noqa: E402

checks = []


def check(name, ok):
    checks.append((name, bool(ok)))


check("face_landmarker.task", os.path.exists(ph.FACE_LANDMARK_PATH))

video = os.path.join(ROOT, "data", "bukva", "trimmed",
                     "0012d479-de1e-40cb-8450-851fd3bd9b7c.mp4")
if os.path.exists(video):
    videos = [video]
else:
    # Полного архива Bukva может не быть (он недоступен с некоторых сетей).
    # Тесту достаточно любого реального клипа, где лицо попало в кадр,
    # поэтому перебираем доступные видео, пока не найдём кадр с лицом.
    videos = sorted(glob.glob(os.path.join(ROOT, "data", "bukva", "trimmed", "*.mp4")))
    if videos:
        print(f"  (эталонного клипа нет; ищу лицо среди {len(videos)} клипов)")

frame = None
pts = None
for path in videos:
    cap = cv2.VideoCapture(path)
    got = False
    for _ in range(30):
        ok, f = cap.read()
        if not ok:
            break
        got = True
        p = ph.detect_face_landmarks(f)
        if p is not None:
            frame, pts = f, p
            break
    cap.release()
    if got and frame is None:
        # запомним кадр без лица на случай, если лиц нет нигде:
        # тогда проверка «468+ landmarks» честно упадёт
        frame = f
    if pts is not None:
        break

check("video frame", frame is not None)
check("468+ landmarks", pts is not None and pts.shape[0] >= 468)
if pts is not None:
    feat = pt.face_features(pts)
    check("face_features valid", feat.shape == (pt.FACE_FEAT_DIM,)
          and feat[-1] > 0.5 and np.isfinite(feat).all())
else:
    check("face_features valid", False)

print()
for name, ok in checks:
    print(("  OK  " if ok else "  FAIL") + f" {name}")
print("\nТЕСТ ПРОЙДЕН" if all(ok for _, ok in checks) else "\nТЕСТ НЕ ПРОЙДЕН")
sys.exit(0 if all(ok for _, ok in checks) else 1)
