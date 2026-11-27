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


def detect(frame):
    """Кадр BGR -> (21,3) в пикселях или None."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    res = _landmarker().detect(img)
    if not res.hand_landmarks:
        return None
    h, w = frame.shape[:2]
    lm = res.hand_landmarks[0]
    return np.array([[p.x * w, p.y * h, p.z * w] for p in lm], np.float32)
