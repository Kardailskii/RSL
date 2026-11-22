# -*- coding: utf-8 -*-
"""Проверка live-мимики: FaceLandmarker + face_features + unified buffer."""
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
cap = cv2.VideoCapture(video)
ok, frame = cap.read()
cap.release()
check("video frame", ok and frame is not None)
pts = ph.detect_face_landmarks(frame) if ok else None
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
