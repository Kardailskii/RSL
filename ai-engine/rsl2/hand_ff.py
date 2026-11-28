"""Полнокадровый детектор одной кисти для букв (без импорта pose_hands)."""

from __future__ import annotations

import os

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision as mp_vision

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAND_TASK = os.path.join(ROOT, "models", "hand_landmarker.task")

_lm = None


def _landmarker():
    global _lm
    if _lm is None:
        _lm = mp_vision.HandLandmarker.create_from_options(
            mp_vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=HAND_TASK),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=0.3,
                min_hand_presence_confidence=0.3,
                min_tracking_confidence=0.3))
    return _lm


def detect(frame, min_score=0.6, min_size=0.05):
    """Кадр BGR -> (21,3) в пикселях или None.

    Отбрасывает слабые детекции и слишком маленькие «руки» — иначе MediaPipe
    находит кисть на лице и одежде, когда рук в кадре нет.
    """
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    res = _landmarker().detect(img)
    if not res.hand_landmarks:
        return None
    if res.handedness and float(res.handedness[0][0].score) < min_score:
        return None
    h, w = frame.shape[:2]
    lm = res.hand_landmarks[0]
    pts = np.array([[p.x * w, p.y * h, p.z * w] for p in lm], np.float32)
    if (pts[:, 0].max() - pts[:, 0].min()) < min_size * w:
        return None
    if (pts[:, 1].max() - pts[:, 1].min()) < min_size * h:
        return None
    from rsl2.hand_check import get_verifier
    if not get_verifier(0.12).ok(frame, pts):
        return None
    return pts
